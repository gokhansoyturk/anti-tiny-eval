"""Cross-asset real-market purged walk-forward benchmark (7 assets x 3 horizons x 8 models).

Outputs:
  - outputs/cross_asset_benchmark.json
  - outputs/table3_cross_asset_objectives.md / .tex
  - outputs/table4_cross_asset_per_market.md / .tex
  - outputs/table5_sigma_vs_fixed_pct.md / .tex
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
OUT_DIR = ROOT / "outputs"
CACHE_DIR = ROOT / "data_cache"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from anti_tiny_eval import (  # noqa: E402
    ASSET_PANEL,
    FEATURE_COLS,
    MODEL_NAMES,
    build_causal_features,
    download_or_load_asset,
    dv_decomposition_hac_test,
    dv_decomposition_metrics,
    evaluate_four_pillar_protocol,
    evaluate_legacy_protocols,
    multi_offset_strategy_metrics,
    mutant_future_corruption_test,
    non_monotonic_future_corruption_test,
    run_purged_walk_forward,
)
from anti_tiny_eval.proper_scoring import newey_west_variance  # noqa: E402

LEGACY_KEYS = (
    "MSE_DM",
    "MAE_DA",
    "EEDF_DV",
    "DispersionMatched_DM",
    "NaiveCapture_Only",
    "SingleOffset_Sharpe",
)

FIXED_PCT_THRESHOLDS: dict[int, tuple[float, float]] = {
    1: (0.007, 0.015),
    5: (0.015, 0.035),
    20: (0.030, 0.070),
}


def _clean_json(val: Any) -> Any:
    if isinstance(val, dict):
        return {k: _clean_json(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_clean_json(v) for v in val]
    if isinstance(val, np.ndarray):
        return [round(float(x), 6) for x in val.tolist()]
    if isinstance(val, (np.floating, float)):
        f = float(val)
        return None if not np.isfinite(f) else round(f, 6)
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    return val


def _run_real_leakage_audit(ticker: str, df_raw: pd.DataFrame, horizon: int = 5) -> dict[str, Any]:
    """Verify exact zero leakage on real OHLCV for features and walk-forward folds."""
    cut_feat = min(1000, len(df_raw) - 50)
    feat_diffs: dict[str, float] = {}
    nm_feat_diffs: dict[str, float] = {}
    for col in list(FEATURE_COLS) + ["sigma_h"]:
        res = mutant_future_corruption_test(
            lambda d, c=col: build_causal_features(d, horizon=horizon)[c].to_numpy(),
            df_raw,
            cutoff_idx=cut_feat,
            atol=1e-12,
        )
        res_nm = non_monotonic_future_corruption_test(
            lambda d, c=col: build_causal_features(d, horizon=horizon)[c].to_numpy(),
            df_raw,
            cutoff_idx=cut_feat,
            atol=1e-12,
            seed=42,
        )
        feat_diffs[col] = float(res["max_abs_diff"])
        nm_feat_diffs[col] = float(res_nm["max_abs_diff"])
    max_feat_diff = max(max(feat_diffs.values(), default=0.0), max(nm_feat_diffs.values(), default=0.0))

    # Walk-forward fold 0 mutant check: min_train=750, step=125 + ~60 warmup => <= 940
    cut_wf = min(980, len(df_raw) - 50)
    df_mut = df_raw.copy()
    for col in ("Open", "High", "Low", "Close"):
        df_mut.iloc[cut_wf + 1 :, df_mut.columns.get_loc(col)] *= 1.65
    feat_clean = build_causal_features(df_raw, horizon=horizon)
    feat_mut = build_causal_features(df_mut, horizon=horizon)

    audit_models = ("Ridge_MSE", "LGBM_CZAR", "TwoPillar_Conditional")
    b_clean = run_purged_walk_forward(
        feat_clean, FEATURE_COLS, horizon=horizon, model_names=audit_models, min_train=750, step=125, seed=42
    )
    b_mut = run_purged_walk_forward(
        feat_mut, FEATURE_COLS, horizon=horizon, model_names=audit_models, min_train=750, step=125, seed=42
    )
    wf_diffs = {
        m: float(np.max(np.abs(b_clean[m].yhat[:125] - b_mut[m].yhat[:125])))
        for m in audit_models
    }
    max_wf_diff = max(wf_diffs.values())
    passed = bool(max_feat_diff == 0.0 and max_wf_diff <= 1e-10)
    return {
        "ticker": ticker,
        "horizon": horizon,
        "cutoff_feat": cut_feat,
        "cutoff_wf": cut_wf,
        "max_feature_diff": max_feat_diff,
        "wf_model_diffs": wf_diffs,
        "max_wf_diff": max_wf_diff,
        "passed": passed,
    }


def _paired_mae_hac_t(y: np.ndarray, yhat_ref: np.ndarray, yhat_alt: np.ndarray, nlags: int) -> float:
    """Positive t-stat means yhat_alt has higher MAE (worse) than yhat_ref."""
    diff = np.abs(y - yhat_alt) - np.abs(y - yhat_ref)
    n = len(diff)
    if n < 10:
        return 0.0
    lrv = newey_west_variance(diff, nlags=max(1, nlags))
    se = math.sqrt(lrv / n)
    return float(np.mean(diff) / se) if se > 1e-12 else 0.0


def _write_markdown_and_latex(
    runs: list[dict[str, Any]],
    assets_meta: list[dict[str, Any]],
    horizons: list[int],
) -> None:
    # --- Table 3: Aggregate 8-model objective ablation across all asset-horizon pairs ---
    obj_rows: list[dict[str, Any]] = []
    for m in MODEL_NAMES:
        recs = [r["models"][m] for r in runs if m in r["models"]]
        if not recs:
            continue
        p_full = sum(1 for x in recs if x["four_pillar_passed"])
        leg_counts = {k: sum(1 for x in recs if x["legacy"][k]["passed"]) for k in LEGACY_KEYS}
        obj_rows.append(
            {
                "model": m,
                "n_pairs": len(recs),
                "mae_vs_zero": float(np.mean([x["metrics"]["mae_vs_zero"] for x in recs])),
                "da_evt": float(np.mean([x["metrics"]["da_event"] for x in recs])),
                "dv_cap_share": float(np.mean([x["metrics"]["dv_capture_share"] for x in recs])),
                "dv_tiny_share": float(np.mean([x["metrics"]["dv_tiny_illusion_share"] for x in recs])),
                "dv_over_share": float(np.mean([x["metrics"]["dv_overshoot_share"] for x in recs])),
                "auc_cap": float(np.mean([x["metrics"]["auc_cap_event"] for x in recs])),
                "crps_skill": float(np.mean([x["metrics"]["crps_skill"] or 0.0 for x in recs])),
                "mz_beta": float(np.median([x["metrics"]["mz_beta"] for x in recs])),
                "net_sh4": float(np.mean([x["metrics"]["mean_net_sharpe"] for x in recs])),
                "net_sh8": float(np.mean([x["net_sharpe_8bp"] for x in recs])),
                "legacy_pass": leg_counts,
                "full_pass": p_full,
            }
        )

    t3_md = [
        "# Table 3 — Cross-Asset Objective & Model Ablation (All Asset–Horizon Pairs)",
        "",
        f"Aggregated across **{len(runs)}** real-market purged walk-forward pairs ({len(assets_meta)} assets × {len(horizons)} horizons; `τ = 1.0σ`).",
        "",
        "| Model | MAE/0 | CRPS Sk | DA_evt | Cap Sh | Tiny Sh | Over Sh | AUC_cap | Med β | Sh4 | Sh8 | MSE+DM | MAE+DA | EEDF | Disp-DM | 4P Full |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    t3_tex = [
        "% Auto-generated by experiments/run_cross_asset_benchmark.py",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Cross-asset real-market objective ablation averaged across {len(runs)} purged walk-forward asset--horizon pairs ($\\tau = 1.0\\sigma$).}}",
        "\\label{tab:cross_asset_objectives}",
        "\\small",
        "\\begin{tabular}{lrrrrrrrrrrr}",
        "\\toprule",
        "Model & MAE/0 & CRPS & Cap Sh. & Tiny Sh. & Over Sh. & AUC$_{\\text{cap}}$ & Med $\\beta$ & Sh4 & Sh8 & EEDF & 4P Full \\\\",
        "\\midrule",
    ]
    for r in obj_rows:
        n = r["n_pairs"]
        t3_md.append(
            f"| `{r['model']}` | {r['mae_vs_zero']:.3f} | {r['crps_skill']:+.3f} "
            f"| {r['da_evt']:.3f} | {r['dv_cap_share']:.3f} | {r['dv_tiny_share']:.3f} "
            f"| {r['dv_over_share']:.3f} | {r['auc_cap']:.3f} | {r['mz_beta']:.2f} "
            f"| {r['net_sh4']:+.2f} | {r['net_sh8']:+.2f} "
            f"| {r['legacy_pass']['MSE_DM']}/{n} | {r['legacy_pass']['MAE_DA']}/{n} "
            f"| {r['legacy_pass']['EEDF_DV']}/{n} | {r['legacy_pass']['DispersionMatched_DM']}/{n} "
            f"| **{r['full_pass']}/{n}** |"
        )
        m_tex = r["model"].replace("_", "\\_")
        t3_tex.append(
            f"{m_tex} & {r['mae_vs_zero']:.3f} & {r['crps_skill']:+.3f} "
            f"& {r['dv_cap_share']:.3f} & {r['dv_tiny_share']:.3f} & {r['dv_over_share']:.3f} "
            f"& {r['auc_cap']:.3f} & {r['mz_beta']:.2f} & {r['net_sh4']:+.2f} & {r['net_sh8']:+.2f} "
            f"& {r['legacy_pass']['EEDF_DV']}/{n} & {r['full_pass']}/{n} \\\\"
        )
    t3_tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    (OUT_DIR / "table3_cross_asset_objectives.md").write_text("\n".join(t3_md) + "\n", encoding="utf-8")
    (OUT_DIR / "table3_cross_asset_objectives.tex").write_text("\n".join(t3_tex), encoding="utf-8")

    # --- Table 4: Per-Market H=5 comparison (or first available horizon) ---
    target_h = 5 if 5 in horizons else horizons[0]
    h_runs = [r for r in runs if r["horizon"] == target_h]
    h_runs.sort(key=lambda r: r["sigma_h_median_pct"])
    key_models = ("LGBM_MAE", "LGBM_Pinball", "LGBM_CZAR", "Neural_Pinball_CCC_MADL", "TwoPillar_Conditional")

    t4_md = [
        f"# Table 4 — Per-Market Real Benchmark at H={target_h}D (with `LGBM_Pinball`, `N_trials=8`)",
        "",
        "| Asset | Med $\\sigma_H$ | Model | MAE/0 | Cap Sh. | Tiny Sh. | Over Sh. | AUC_cap | Sh4 | EEDF | 4P |",
        "|:---|---:|:---|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    t4_tex = [
        "% Auto-generated by experiments/run_cross_asset_benchmark.py (with LGBM_Pinball included)",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Per-market comparison at $H={target_h}$D across volatility regimes (ordered lowest to highest $\\sigma_H$, $N_{{\\text{{trials}}}}=8$ per asset--horizon).}}",
        "\\label{tab:cross_asset_markets}",
        "\\small",
        "\\begin{tabular}{lrlrrrrrrcc}",
        "\\toprule",
        "Asset & Med $\\sigma_H$ & Model & MAE/0 & Cap Sh. & Tiny Sh. & Over Sh. & AUC$_{\\text{cap}}$ & Sh4 & EEDF & 4P \\\\",
        "\\midrule",
    ]
    for hr in h_runs:
        for m in key_models:
            if m not in hr["models"]:
                continue
            x = hr["models"][m]
            met = x["metrics"]
            t4_md.append(
                f"| `{hr['ticker']}` | {hr['sigma_h_median_pct']:.2f}% | `{m}` "
                f"| {met['mae_vs_zero']:.3f} | {met['dv_capture_share']:.3f} "
                f"| {met['dv_tiny_illusion_share']:.3f} | {met['dv_overshoot_share']:.3f} "
                f"| {met['auc_cap_event']:.3f} | {met['mean_net_sharpe']:+.2f} "
                f"| {'PASS' if x['legacy']['EEDF_DV']['passed'] else 'FAIL'} "
                f"| {'PASS' if x['four_pillar_passed'] else 'FAIL'} |"
            )
            a_tex = hr["ticker"].replace("_", "\\_")
            m_tex = m.replace("_", "\\_")
            t4_tex.append(
                f"{a_tex} & {hr['sigma_h_median_pct']:.2f}\\% & {m_tex} "
                f"& {met['mae_vs_zero']:.3f} & {met['dv_capture_share']:.3f} "
                f"& {met['dv_tiny_illusion_share']:.3f} & {met['dv_overshoot_share']:.3f} "
                f"& {met['auc_cap_event']:.3f} & {met['mean_net_sharpe']:+.2f} "
                f"& {'\\checkmark' if x['legacy']['EEDF_DV']['passed'] else '$\\times$'} "
                f"& {'\\checkmark' if x['four_pillar_passed'] else '$\\times$'} \\\\"
            )
        t4_tex.append("\\midrule")
    if t4_tex[-1] == "\\midrule":
        t4_tex.pop()
    t4_tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    (OUT_DIR / "table4_cross_asset_per_market.md").write_text("\n".join(t4_md) + "\n", encoding="utf-8")
    (OUT_DIR / "table4_cross_asset_per_market.tex").write_text("\n".join(t4_tex), encoding="utf-8")

    # --- Table 5: Fixed-% vs Causal 1.0 sigma Event Universality ---
    t5_md = [
        f"# Table 5 — Dimensionless Causal $\\sigma$-Normalization vs. Fixed-% Thresholds (H={target_h}D)",
        "",
        f"Fixed-% thresholds: `min_pct={FIXED_PCT_THRESHOLDS[target_h][0]*100:.1f}%`, `big_pct={FIXED_PCT_THRESHOLDS[target_h][1]*100:.1f}%`.",
        "",
        "| Asset | Class | Med $\\sigma_H$ | Evt % (Fixed Min) | Evt % (Fixed Big) | Evt % (Causal 1.0σ) | Ratio Max/Min |",
        "|:---|:---|---:|---:|---:|---:|:---|",
    ]
    t5_tex = [
        "% Auto-generated by experiments/run_cross_asset_benchmark.py",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Fixed-\\% vs.\\ causal $1.0\\sigma$ event coverage across volatility regimes ($H={target_h}$D).}}",
        "\\label{tab:sigma_universality}",
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        "Asset & Class & Med $\\sigma_H$ & Fixed Min & Fixed Big & Causal $1.0\\sigma$ \\\\",
        "\\midrule",
    ]
    for hr in h_runs:
        sc = hr["event_coverage"]
        t5_md.append(
            f"| `{hr['ticker']}` | {hr['asset_class']} | {hr['sigma_h_median_pct']:.2f}% "
            f"| {sc['fixed_min_rate']*100:.1f}% | {sc['fixed_big_rate']*100:.1f}% "
            f"| {sc['causal_1sigma_rate']*100:.1f}% | — |"
        )
        t5_tex.append(
            f"{hr['ticker']} & {hr['asset_class']} & {hr['sigma_h_median_pct']:.2f}\\% "
            f"& {sc['fixed_min_rate']*100:.1f}\\% & {sc['fixed_big_rate']*100:.1f}\\% "
            f"& {sc['causal_1sigma_rate']*100:.1f}\\% \\\\"
        )
    if h_runs:
        f_min = [hr["event_coverage"]["fixed_min_rate"] for hr in h_runs]
        f_big = [hr["event_coverage"]["fixed_big_rate"] for hr in h_runs]
        c_1s = [hr["event_coverage"]["causal_1sigma_rate"] for hr in h_runs]
        t5_md.append(
            f"| **Spread (Max / Min)** | — | — "
            f"| {max(f_min)*100:.1f}% / {min(f_min)*100:.1f}% "
            f"| {max(f_big)*100:.1f}% / {min(f_big)*100:.1f}% "
            f"| {max(c_1s)*100:.1f}% / {min(c_1s)*100:.1f}% "
            f"| **{(max(f_min)/max(min(f_min),1e-6)):.1f}× vs {(max(c_1s)/max(min(c_1s),1e-6)):.2f}×** |"
        )
    t5_tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    (OUT_DIR / "table5_sigma_vs_fixed_pct.md").write_text("\n".join(t5_md) + "\n", encoding="utf-8")
    (OUT_DIR / "table5_sigma_vs_fixed_pct.tex").write_text("\n".join(t5_tex), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2 Cross-Asset Real-Market Benchmark")
    parser.add_argument("--assets", default=",".join(ASSET_PANEL.keys()))
    parser.add_argument("--horizons", default="1,5,20")
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--min-train", type=int, default=750)
    parser.add_argument("--step", type=int, default=125)
    args = parser.parse_args()

    tickers = [t.strip() for t in args.assets.split(",") if t.strip()]
    horizons = [int(h.strip()) for h in args.horizons.split(",") if h.strip()]

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load & cache market data
    data_map: dict[str, pd.DataFrame] = {}
    assets_meta: list[dict[str, Any]] = []
    print(f"Loading {len(tickers)} assets (cache={CACHE_DIR})...", flush=True)
    for tk in tickers:
        df = download_or_load_asset(tk, CACHE_DIR, refresh=args.refresh_data)
        data_map[tk] = df
        meta = ASSET_PANEL.get(tk, {"label": tk, "asset_class": "Other", "annual_days": 252.0})
        assets_meta.append(
            {
                "ticker": tk,
                "label": meta["label"],
                "asset_class": meta["asset_class"],
                "annual_days": float(meta["annual_days"]),
                "n_bars": int(len(df)),
                "date_min": df.index.min().strftime("%Y-%m-%d"),
                "date_max": df.index.max().strftime("%Y-%m-%d"),
            }
        )
        print(f"  {tk:10s}: {len(df):5d} bars | {assets_meta[-1]['date_min']} .. {assets_meta[-1]['date_max']}", flush=True)

    # 2. Real-data mutant leakage audit
    audit_ticker = "HG=F" if "HG=F" in data_map else tickers[0]
    audit_h = 5 if 5 in horizons else horizons[0]
    print(f"Running real-data mutant leakage audit on {audit_ticker} (H={audit_h}D)...", flush=True)
    leak_audit = _run_real_leakage_audit(audit_ticker, data_map[audit_ticker], horizon=audit_h)
    print(f"  Leakage audit: passed={leak_audit['passed']} feat_max={leak_audit['max_feature_diff']:.2e} wf_max={leak_audit['max_wf_diff']:.2e}", flush=True)
    if not leak_audit["passed"]:
        raise RuntimeError(f"Real-data leakage audit FAILED: {leak_audit}")

    # 3. Full purged walk-forward across (asset, horizon, model)
    runs: list[dict[str, Any]] = []
    for tk in tickers:
        meta = ASSET_PANEL.get(tk, {"label": tk, "asset_class": "Other", "annual_days": 252.0})
        df_raw = data_map[tk]
        for h in horizons:
            th0 = time.perf_counter()
            df_feat = build_causal_features(df_raw, horizon=h)
            bundles = run_purged_walk_forward(
                df_feat,
                FEATURE_COLS,
                horizon=h,
                model_names=MODEL_NAMES,
                min_train=args.min_train,
                step=args.step,
                cost_bps=4.0,
                annual_days=float(meta["annual_days"]),
                seed=42,
                asset_name=tk,
            )

            ref_b = bundles["LGBM_MAE"]
            abs_y = np.abs(ref_b.y)
            abs_z = abs_y / np.maximum(ref_b.sigma, 1e-6)
            f_min, f_big = FIXED_PCT_THRESHOLDS.get(h, (0.015, 0.035))
            ev_cov = {
                "fixed_min_thr": f_min,
                "fixed_big_thr": f_big,
                "fixed_min_rate": float(np.mean(abs_y >= f_min)),
                "fixed_big_rate": float(np.mean(abs_y >= f_big)),
                "causal_1sigma_rate": float(np.mean(abs_z >= 1.0)),
            }

            models_dict: dict[str, Any] = {}
            for m_name, b in bundles.items():
                fp = evaluate_four_pillar_protocol(b)
                leg = evaluate_legacy_protocols(b)
                mo8 = multi_offset_strategy_metrics(
                    b.y,
                    b.yhat,
                    b.sigma,
                    horizon=h,
                    cost_bps=8.0,
                    annualisation_days=float(meta["annual_days"]),
                )
                models_dict[m_name] = {
                    "target_mode": b.target_mode,
                    "four_pillar_passed": bool(fp.passed),
                    "pillar_passed": fp.pillar_passed,
                    "pillar_reasons": fp.pillar_reasons,
                    "legacy": leg,
                    "metrics": fp.metrics,
                    "net_sharpe_8bp": float(mo8["mean_net_sharpe"]),
                }

            # Paired Newey-West HAC comparisons vs LGBM_MAE
            paired_vs_mae: dict[str, Any] = {}
            for alt in ("LGBM_CZAR", "Neural_Pinball_CCC_MADL", "TwoPillar_Conditional"):
                if alt in bundles:
                    alt_b = bundles[alt]
                    hac = dv_decomposition_hac_test(
                        ref_b.y, ref_b.yhat, alt_b.yhat, sigma=ref_b.sigma, tau=1.0, nlags=max(1, h - 1)
                    )
                    mae_t = _paired_mae_hac_t(ref_b.y, ref_b.yhat, alt_b.yhat, nlags=max(1, h - 1))
                    paired_vs_mae[alt] = {
                        "dv_total_t": hac["dv_total"]["t_stat"],
                        "dv_cap_t": hac["dv_cap"]["t_stat"],
                        "dv_tiny_t": hac["dv_tiny"]["t_stat"],
                        "dv_over_t": hac["dv_over"]["t_stat"],
                        "x_cap_t": hac["x_cap"]["t_stat"],
                        "mae_diff_t": mae_t,
                    }

            runs.append(
                {
                    "ticker": tk,
                    "label": meta["label"],
                    "asset_class": meta["asset_class"],
                    "horizon": int(h),
                    "n_oos": int(len(ref_b.y)),
                    "sigma_h_median_pct": float(np.median(ref_b.sigma) * 100.0),
                    "event_coverage": ev_cov,
                    "models": models_dict,
                    "paired_hac_vs_lgbm_mae": paired_vs_mae,
                    "runtime_sec": round(time.perf_counter() - th0, 2),
                }
            )
            print(
                f"  [{tk:8s} H={h:2d}D] n_oos={len(ref_b.y):4d} sig={np.median(ref_b.sigma)*100:5.2f}% "
                f"| MAE cap={models_dict['LGBM_MAE']['metrics']['dv_capture_share']:.3f} "
                f"CZAR cap={models_dict['LGBM_CZAR']['metrics']['dv_capture_share']:.3f} "
                f"TP cap={models_dict['TwoPillar_Conditional']['metrics']['dv_capture_share']:.3f} "
                f"({time.perf_counter() - th0:.2f}s)",
                flush=True,
            )

    payload = _clean_json(
        {
            "metadata": {
                "n_assets": len(tickers),
                "n_horizons": len(horizons),
                "n_models": len(MODEL_NAMES),
                "n_total_evaluations": len(runs) * len(MODEL_NAMES),
                "tickers": tickers,
                "horizons": horizons,
                "model_names": list(MODEL_NAMES),
                "min_train": args.min_train,
                "step": args.step,
                "cost_bps": 4.0,
                "runtime_sec": round(time.perf_counter() - t0, 2),
            },
            "assets": assets_meta,
            "leakage_audit": leak_audit,
            "runs": runs,
        }
    )
    (OUT_DIR / "cross_asset_benchmark.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    _write_markdown_and_latex(runs, assets_meta, horizons)
    print(f"Completed {len(runs) * len(MODEL_NAMES)} evaluations in {time.perf_counter() - t0:.2f}s -> {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
