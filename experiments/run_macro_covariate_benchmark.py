"""Phase C1: Cross-asset macro-covariate ablation (HG=F, CL=F, SPY, H=5D).

Compares OHLCV-Only vs OHLCV + strictly causal cross-asset exogenous covariates
built exclusively from the 7 cached CSVs in data_cache/ (zero network calls).
Enforces a strict future-corruption mutant test (all 7 assets corrupted after
cut_pos by 1.65x + 0.10) verifying feat_max_diff == 0.0 and wf_max_diff == 0.0.

Outputs:
  - outputs/macro_covariate_benchmark.json
  - outputs/table9_macro_covariate_ablation.md / .tex
"""

from __future__ import annotations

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
    build_causal_features,
    download_or_load_asset,
    evaluate_four_pillar_protocol,
    multi_offset_strategy_metrics,
    non_monotonic_future_corruption_test,
    run_purged_walk_forward,
)

TARGETS: tuple[str, ...] = ("HG=F", "CL=F", "SPY")
EXO_UNIVERSE: tuple[str, ...] = ("EURUSD=X", "TLT", "GC=F", "SPY", "CL=F", "HG=F")
MODELS: tuple[str, ...] = ("LGBM_MAE", "LGBM_Pinball", "LGBM_CZAR", "TwoPillar_Conditional")
HORIZON = 5
MIN_TRAIN = 750
STEP = 125
CAL_FRAC = 0.20


def _safe_key(ticker: str) -> str:
    return ticker.replace("=", "_").replace("-", "_")


def _causal_log_ret(s: pd.Series, lag: int) -> pd.Series:
    lc = np.log(np.maximum(s.astype(np.float64), 1e-12))
    return lc.diff(lag)


def _causal_z20(s: pd.Series) -> pd.Series:
    sma = s.rolling(20, min_periods=10).mean()
    ratio = (s / np.maximum(sma, 1e-12)) - 1.0
    vol = _causal_log_ret(s, 1).rolling(20, min_periods=10).std(ddof=1)
    return ratio / np.maximum(vol * math.sqrt(20.0), 1e-6)


def build_macro_augmented_features(
    target_ticker: str,
    raw_map: dict[str, pd.DataFrame],
    horizon: int = HORIZON,
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Build OHLCV + strictly causal cross-asset macro covariates aligned <= t."""
    base = build_causal_features(raw_map[target_ticker], horizon=horizon).copy()
    idx = base.index
    added_cols: list[str] = []

    def _aligned_close(tk: str) -> pd.Series:
        s = pd.to_numeric(raw_map[tk]["Close"], errors="coerce").astype(np.float64)
        # Reindex to union then ffill strictly forward from <= t, finally select target dates
        union_idx = idx.union(s.index).sort_values()
        return s.reindex(union_idx).ffill().reindex(idx)

    aligned_closes = {tk: _aligned_close(tk) for tk in EXO_UNIVERSE}

    for tk in EXO_UNIVERSE:
        if tk == target_ticker:
            continue
        sk = _safe_key(tk)
        c = aligned_closes[tk]
        r5_name = f"exo_{sk}_ret5"
        r20_name = f"exo_{sk}_ret20"
        z20_name = f"exo_{sk}_z20"
        base[r5_name] = _causal_log_ret(c, 5)
        base[r20_name] = _causal_log_ret(c, 20)
        base[z20_name] = _causal_z20(c)
        added_cols.extend([r5_name, r20_name, z20_name])

    # Cross-market macro regime ratios (causal log-ratio 20d change)
    ratio_specs = (
        ("HG=F", "GC=F", "macro_hg_gc_chg20"),
        ("CL=F", "TLT", "macro_cl_tlt_chg20"),
        ("SPY", "TLT", "macro_spy_tlt_chg20"),
    )
    for num_tk, den_tk, col_name in ratio_specs:
        # Include cross-market ratios strictly between other assets or target vs safe-haven
        log_ratio = np.log(np.maximum(aligned_closes[num_tk], 1e-12) / np.maximum(aligned_closes[den_tk], 1e-12))
        base[col_name] = log_ratio.diff(20)
        added_cols.append(col_name)

    return base, tuple(list(FEATURE_COLS) + added_cols)


def run_all_asset_mutant_audit(
    raw_map: dict[str, pd.DataFrame],
    target_ticker: str = "HG=F",
    cut_pos: int = 950,
) -> dict[str, Any]:
    """Corrupt ALL 7 asset series strictly after target's cut_date and assert 0.0 diff."""
    feat_clean, feat_cols = build_macro_augmented_features(target_ticker, raw_map, horizon=HORIZON)
    cut_date = feat_clean.index[cut_pos]

    raw_mut: dict[str, pd.DataFrame] = {}
    for tk, df in raw_map.items():
        dm = df.copy()
        after = dm.index > cut_date
        for col in ("Open", "High", "Low", "Close"):
            dm.loc[after, col] = dm.loc[after, col].astype(np.float64) * 1.65 + 0.10
        raw_mut[tk] = dm

    feat_mut, _ = build_macro_augmented_features(target_ticker, raw_mut, horizon=HORIZON)

    # Also test non-monotonic log-return inversion + shuffle on ALL 7 assets
    rng = np.random.default_rng(42)
    raw_mut_nm: dict[str, pd.DataFrame] = {}
    for tk, df in raw_map.items():
        dm = df.copy()
        after = dm.index > cut_date
        n_after = int(after.sum())
        if n_after > 0:
            perm = rng.permutation(n_after)
            for col in ("Open", "High", "Low", "Close"):
                vals = dm[col].astype(np.float64).to_numpy(copy=True)
                pos_idx = np.flatnonzero(after)
                base_i = pos_idx[0] - 1
                if base_i >= 0 and vals[base_i] > 0.0 and np.all(vals[pos_idx] > 0.0):
                    path = np.concatenate(([vals[base_i]], vals[pos_idx]))
                    inv_r = (-np.diff(np.log(np.maximum(path, 1e-12))))[perm]
                    vals[pos_idx] = vals[base_i] * np.exp(np.cumsum(inv_r))
                else:
                    vals[pos_idx] = -vals[pos_idx][perm]
                dm[col] = vals
        raw_mut_nm[tk] = dm
    feat_mut_nm, _ = build_macro_augmented_features(target_ticker, raw_mut_nm, horizon=HORIZON)

    max_feat_diff = 0.0
    for mut_df in (feat_mut, feat_mut_nm):
        for col in list(feat_cols) + ["sigma_h"]:
            a = feat_clean.iloc[: cut_pos + 1][col].to_numpy(dtype=np.float64)
            b = mut_df.iloc[: cut_pos + 1][col].to_numpy(dtype=np.float64)
            valid = np.isfinite(a) | np.isfinite(b)
            if np.any(valid):
                d = float(np.max(np.abs(np.nan_to_num(a[valid], nan=-999.0) - np.nan_to_num(b[valid], nan=-999.0))))
                max_feat_diff = max(max_feat_diff, d)

    ann = float(ASSET_PANEL[target_ticker]["annual_days"])
    b_clean = run_purged_walk_forward(
        feat_clean, feat_cols, horizon=HORIZON, model_names=("LGBM_MAE", "TwoPillar_Conditional"),
        min_train=MIN_TRAIN, step=STEP, cal_frac=CAL_FRAC, cost_bps=4.0, annual_days=ann, seed=42, asset_name=target_ticker
    )
    b_mut = run_purged_walk_forward(
        feat_mut, feat_cols, horizon=HORIZON, model_names=("LGBM_MAE", "TwoPillar_Conditional"),
        min_train=MIN_TRAIN, step=STEP, cal_frac=CAL_FRAC, cost_bps=4.0, annual_days=ann, seed=42, asset_name=target_ticker
    )
    clean_idx = feat_clean[list(feat_cols) + ["sigma_h", "y_h"]].replace([np.inf, -np.inf], np.nan).dropna().index[MIN_TRAIN:]
    check_mask = clean_idx <= cut_date

    wf_diffs = {}
    for m in ("LGBM_MAE", "TwoPillar_Conditional"):
        diff = float(np.max(np.abs(b_clean[m].yhat[check_mask] - b_mut[m].yhat[check_mask])))
        wf_diffs[m] = diff

    passed = (max_feat_diff == 0.0) and all(v == 0.0 for v in wf_diffs.values())
    return {
        "target_ticker": target_ticker,
        "cut_date": cut_date.strftime("%Y-%m-%d"),
        "n_checked_oos": int(np.sum(check_mask)),
        "n_features": len(feat_cols),
        "max_feature_diff": max_feat_diff,
        "wf_model_diffs": wf_diffs,
        "passed": passed,
    }


def _brier_skill_for_two_pillar(bundle) -> float | None:
    if bundle.p_pos is None:
        return None
    y_bin = (bundle.y > 0.0).astype(np.float64)
    br, _ = binary_brier_and_logloss(y_bin, bundle.p_pos)
    p_base = float(np.clip(np.mean(y_bin), 1e-6, 1.0 - 1e-6))
    br_ref, _ = binary_brier_and_logloss(y_bin, np.full_like(y_bin, p_base))
    return float(1.0 - br / br_ref) if br_ref > 1e-12 else 0.0


def _write_table9(rows: list[dict[str, Any]], audit: dict[str, Any]) -> None:
    md_lines = [
        "# Table 9 — Cross-Asset Macro-Covariate Ablation (`HG=F`, `CL=F`, `SPY`, `H=5D`)",
        "",
        f"All-7-asset future-corruption mutant audit (`{audit['target_ticker']}`, cut `{audit['cut_date']}`, "
        f"`{audit['n_features']}` features): `max_feature_diff = {audit['max_feature_diff']:.2e}`, "
        f"`wf_diffs = {audit['wf_model_diffs']}`, `passed = {audit['passed']}`.",
        "",
        "| Asset | Model | Features | MAE/0 | CRPS Sk | Brier Sk | Cap Sh | Tiny Sh | Sh4 | Sh8 | P2 | 4P |",
        "|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Cross-Asset Macro-Covariate Ablation (\texttt{HG=F}, \texttt{CL=F}, \texttt{SPY}, $H=5$D, $N_{\text{trials}}=8$ per asset: 4 models $\times$ 2 feature sets). "
        r"Strictly causal exogenous covariates are aligned at $\le t$; affine and non-monotonic mutant diff $= 0.00$.}",
        r"\label{tab:macro_covariate_ablation}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllrrrrrrrrcc}",
        r"\toprule",
        r"Asset & Model & Features & MAE/0 & CRPS Sk & Brier Sk & Cap Sh & Tiny Sh & Sh4 & Sh8 & P2 & 4P \\",
        r"\midrule",
    ]

    for r in rows:
        br_str = f"{r['brier_skill']:+.4f}" if r["brier_skill"] is not None else "—"
        p2_str = "PASS" if r["p2_pass"] else "FAIL"
        fp_str = "PASS" if r["four_pillar_pass"] else "FAIL"
        md_lines.append(
            f"| `{r['ticker']}` | `{r['model']}` | {r['feature_set']} | "
            f"{r['mae_vs_zero']:.4f} | {r['crps_skill']:+.4f} | {br_str} | "
            f"{r['dv_cap_share']:.3f} | {r['dv_tiny_share']:.3f} | "
            f"{r['net_sh4']:+.2f} | {r['net_sh8']:+.2f} | {p2_str} | **{fp_str}** |"
        )
        tk_tex = r["ticker"].replace("_", r"\_")
        md_tex = r["model"].replace("_", r"\_")
        br_tex = f"{r['brier_skill']:+.4f}" if r["brier_skill"] is not None else "--"
        tex_lines.append(
            f"\\texttt{{{tk_tex}}} & \\texttt{{{md_tex}}} & {r['feature_set']} & "
            f"{r['mae_vs_zero']:.4f} & {r['crps_skill']:+.4f} & {br_tex} & "
            f"{r['dv_cap_share']:.3f} & {r['dv_tiny_share']:.3f} & "
            f"{r['net_sh4']:+.2f} & {r['net_sh8']:+.2f} & {p2_str} & \\textbf{{{fp_str}}} \\\\"
        )

    tex_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (OUT_DIR / "table9_macro_covariate_ablation.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (OUT_DIR / "table9_macro_covariate_ablation.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def main() -> int:
    t0 = time.perf_counter()
    raw_map = {tk: download_or_load_asset(tk, CACHE_DIR) for tk in ASSET_PANEL}

    audit = run_all_asset_mutant_audit(raw_map, target_ticker="HG=F", cut_pos=950)
    print(f"Macro mutant audit: {audit}", flush=True)
    if not audit["passed"]:
        raise RuntimeError(f"Macro covariate mutant audit FAILED: {audit}")

    rows: list[dict[str, Any]] = []
    for tk in TARGETS:
        ann = float(ASSET_PANEL[tk]["annual_days"])
        df_macro, macro_cols = build_macro_augmented_features(tk, raw_map, horizon=HORIZON)
        # Align BOTH feature sets on the EXACT SAME valid OOS rows for fair apples-to-apples comparison
        common_clean = df_macro[list(macro_cols) + ["sigma_h", "y_h"]].replace([np.inf, -np.inf], np.nan).dropna()
        print(f"Evaluating {tk}: {len(common_clean)} aligned rows | OHLCV={len(FEATURE_COLS)} vs Macro={len(macro_cols)} cols", flush=True)

        for label, cols in (("OHLCV", FEATURE_COLS), ("OHLCV+Macro", macro_cols)):
            bundles = run_purged_walk_forward(
                common_clean,
                cols,
                horizon=HORIZON,
                model_names=MODELS,
                min_train=MIN_TRAIN,
                step=STEP,
                cal_frac=CAL_FRAC,
                cost_bps=4.0,
                annual_days=ann,
                seed=42,
                asset_name=tk,
            )
            for m in MODELS:
                b = bundles[m]
                # Standardize N_trials=8 (4 models x 2 feature sets per asset, matching Section 6.1)
                b.n_trials = len(MODELS) * 2
                fp = evaluate_four_pillar_protocol(b)
                mo8 = multi_offset_strategy_metrics(
                    b.y, b.yhat, b.sigma, horizon=HORIZON, cost_bps=8.0, annualisation_days=ann
                )
                br_sk = fp.metrics.get("brier_skill") if m == "TwoPillar_Conditional" else None
                rows.append(
                    {
                        "ticker": tk,
                        "model": m,
                        "feature_set": label,
                        "n_features": len(cols),
                        "n_oos": int(len(b.y)),
                        "mae_vs_zero": round(float(fp.metrics["mae_vs_zero"]), 6),
                        "crps_skill": round(float(fp.metrics["crps_skill"]), 6),
                        "brier_skill": round(float(br_sk), 6) if br_sk is not None else None,
                        "dv_cap_share": round(float(fp.metrics["dv_capture_share"]), 6),
                        "dv_tiny_share": round(float(fp.metrics["dv_tiny_illusion_share"]), 6),
                        "dv_over_share": round(float(fp.metrics["dv_overshoot_share"]), 6),
                        "auc_cap": round(float(fp.metrics["auc_cap_event"]), 6),
                        "net_sh4": round(float(fp.metrics["mean_net_sharpe"]), 6),
                        "net_sh8": round(float(mo8["mean_net_sharpe"]), 6),
                        "p2_pass": bool(fp.pillar_passed["P2_proper"]),
                        "four_pillar_pass": bool(fp.passed),
                        "pillar_reasons": fp.pillar_reasons,
                    }
                )

    payload = {
        "metadata": {
            "horizon": HORIZON,
            "targets": list(TARGETS),
            "exogenous_universe": list(EXO_UNIVERSE),
            "models": list(MODELS),
            "n_trials_per_asset": len(MODELS) * 2,
        "min_train": MIN_TRAIN,
            "step": STEP,
            "runtime_sec": round(time.perf_counter() - t0, 2),
        },
        "mutant_audit": audit,
        "rows": rows,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "macro_covariate_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_table9(rows, audit)
    print(f"Completed macro covariate ablation in {time.perf_counter() - t0:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
