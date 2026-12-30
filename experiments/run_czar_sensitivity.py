"""Experiment 3A: Smooth five-axiom CZAR & exact kinked PKSL CZAR sensitivity sweep.

Evaluates smooth C^{1,1} (piecewise-C^2) CZAR-style LGBM across beta in {0, 1, 3, 10, 30} x LightGBM leaf L2 reg_lambda
in {0.1, 5.0} AND exact original kinked C^0 PKSL CZAR (Pfeffer et al., 2026;
arXiv:2609.36061) across alpha in {1.0, 0.3, 0.05, 0.005} (correlated beta*(alpha))
vs. LGBM_MAE, LGBM_Pinball, and TwoPillar_Conditional across all 7 cached real
assets at H=5D using identical double-H purged walk-forward folds and uniform
N_trials=17. Also reports homogeneous-grid CSCV PBO and Bailey et al. (2017)
Eq. 12 probability of OOS loss.

Outputs:
  - outputs/czar_sensitivity.json
  - outputs/table6_czar_sensitivity.md / .tex
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

# Preload anti_tiny_eval first so lightgbm loads before sklearn on Windows
ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
OUT_DIR = ROOT / "outputs"
CACHE_DIR = ROOT / "data_cache"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import lightgbm as lgb  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from anti_tiny_eval import (  # noqa: E402
    ASSET_PANEL,
    FEATURE_COLS,
    ForecastBundle,
    build_causal_features,
    download_or_load_asset,
    dv_decomposition_hac_test,
    evaluate_four_pillar_protocol,
    make_lgbm_czar_objective,
    make_lgbm_pksl_czar_objective,
    multi_offset_strategy_metrics,
    pksl_correlated_beta,
    run_purged_walk_forward,
)
from anti_tiny_eval.benchmark_models import QUANTILES, _apply_point_split_cqr  # noqa: E402
from anti_tiny_eval.proper_scoring import newey_west_variance  # noqa: E402

BETAS: tuple[float, ...] = (0.0, 1.0, 3.0, 10.0, 30.0)
REG_LAMBDAS: tuple[float, ...] = (0.1, 5.0)
# (alpha, reg_lambda) for exact kinked PKSL CZAR (Pfeffer et al., 2026)
PKSL_SPECS: tuple[tuple[float, float], ...] = ((1.0, 5.0), (0.3, 0.1), (0.05, 0.1), (0.005, 0.1))
HORIZON = 5
MIN_TRAIN = 750
STEP = 125
CAL_FRAC = 0.20


def _cscv_pbo_and_loss_prob(returns_matrix: np.ndarray, n_blocks: int = 8) -> dict[str, float]:
    """Compute CSCV PBO and Bailey et al. (2017) Eq. 12 probability of OOS loss."""
    mat_in = np.asarray(returns_matrix, dtype=np.float64)
    t_len, n_models = mat_in.shape
    if n_blocks < 4 or (n_blocks % 2) != 0 or t_len < n_blocks * 4 or n_models < 3:
        return {"pbo": float("nan"), "prob_oos_loss": float("nan")}
    trim = (t_len // n_blocks) * n_blocks
    blocks = np.array_split(mat_in[:trim], n_blocks, axis=0)
    half = n_blocks // 2
    under_med = 0
    oos_loss = 0
    total = 0
    for is_idx in combinations(range(n_blocks), half):
        oos_idx = [i for i in range(n_blocks) if i not in is_idx]
        is_r = np.concatenate([blocks[i] for i in is_idx], axis=0)
        oos_r = np.concatenate([blocks[i] for i in oos_idx], axis=0)
        is_sr = np.mean(is_r, axis=0) / np.maximum(np.std(is_r, axis=0), 1e-8)
        oos_sr = np.mean(oos_r, axis=0) / np.maximum(np.std(oos_r, axis=0), 1e-8)
        best_m = int(np.argmax(is_sr))
        rank = float(np.mean(oos_sr <= oos_sr[best_m]))
        if rank < 0.5:
            under_med += 1
        if float(oos_sr[best_m]) < 0.0:
            oos_loss += 1
        total += 1
    denom = max(total, 1)
    return {
        "pbo": round(float(under_med / denom), 4),
        "prob_oos_loss": round(float(oos_loss / denom), 4),
    }


def _paired_mae_t(y: np.ndarray, yhat_ref: np.ndarray, yhat_alt: np.ndarray, nlags: int = 4) -> float:
    diff = np.abs(y - yhat_alt) - np.abs(y - yhat_ref)
    if len(diff) < 10:
        return 0.0
    se = math.sqrt(newey_west_variance(diff, nlags=nlags) / len(diff))
    return float(np.mean(diff) / se) if se > 1e-12 else 0.0


def _run_czar_variant(
    df_feat,
    ticker: str,
    annual_days: float,
    *,
    obj_kind: str = "smooth",
    beta: float = 3.0,
    alpha: float = 1.0,
    reg_lambda: float = 5.0,
    total_trials: int = 17,
    seed: int = 42,
) -> ForecastBundle:
    cols = list(FEATURE_COLS)
    clean = df_feat[cols + ["sigma_h", "y_h"]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    x_all = clean[cols].to_numpy(dtype=np.float64)
    sigma_all = np.maximum(clean["sigma_h"].to_numpy(dtype=np.float64), 1e-6)
    y_all = clean["y_h"].to_numpy(dtype=np.float64)
    z_all = y_all / sigma_all
    n = len(clean)

    if obj_kind == "smooth":
        custom_obj = make_lgbm_czar_objective(beta=beta, delta=1.5, eps_div=0.05)
        label = f"CZAR_b{beta:g}_l{reg_lambda:g}"
    elif obj_kind == "pksl":
        custom_obj = make_lgbm_pksl_czar_objective(alpha=alpha)
        label = f"PKSL_a{alpha:g}_l{reg_lambda:g}"
    else:
        raise ValueError(f"Unknown obj_kind: {obj_kind}")

    ys, ps, ss, qs, qrs = [], [], [], [], []
    fold_idx = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fold_start in range(MIN_TRAIN, n, STEP):
            fold_end = min(fold_start + STEP, n)
            avail_end = fold_start - HORIZON
            if avail_end < 120:
                continue
            cal_n = max(40, int(avail_end * CAL_FRAC))
            cal_start = avail_end - cal_n
            tr_end = cal_start - HORIZON
            if tr_end < 60 or cal_n < 30:
                continue

            scaler = StandardScaler()
            x_tr = np.clip(scaler.fit_transform(x_all[:tr_end]), -8.0, 8.0)
            x_cal = np.clip(scaler.transform(x_all[cal_start:avail_end]), -8.0, 8.0)
            x_oos = np.clip(scaler.transform(x_all[fold_start:fold_end]), -8.0, 8.0)

            z_tr_fit = np.clip(z_all[:tr_end], -6.0, 6.0)
            y_cal = y_all[cal_start:avail_end]
            sig_cal = sigma_all[cal_start:avail_end]
            y_oos = y_all[fold_start:fold_end]
            sig_oos = sigma_all[fold_start:fold_end]

            q_ref_z = np.quantile(z_all[:avail_end], QUANTILES)
            q_ref_oos = np.sort(sig_oos[:, None] * q_ref_z[None, :], axis=1)

            reg = lgb.LGBMRegressor(
                objective=custom_obj,
                n_estimators=50,
                max_depth=3,
                num_leaves=7,
                learning_rate=0.05,
                min_child_samples=40,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_lambda=float(reg_lambda),
                random_state=int(seed) + fold_idx * 17,
                n_jobs=4,
                verbose=-1,
                force_col_wise=True,
            )
            reg.fit(x_tr, z_tr_fit)
            pred_cal = reg.predict(x_cal) * sig_cal
            pred_oos = reg.predict(x_oos) * sig_oos
            q_mat_oos = _apply_point_split_cqr(pred_cal, y_cal, sig_cal, pred_oos, sig_oos)

            ys.append(y_oos)
            ps.append(pred_oos)
            ss.append(sig_oos)
            qs.append(q_mat_oos)
            qrs.append(q_ref_oos)
            fold_idx += 1

    return ForecastBundle(
        name=f"{ticker}_5D_{label}",
        y=np.concatenate(ys),
        yhat=np.concatenate(ps),
        sigma=np.concatenate(ss),
        horizon=HORIZON,
        q_mat=np.vstack(qs),
        quantiles=QUANTILES,
        q_ref=np.vstack(qrs),
        target_mode="unconditional",
        n_trials=total_trials,
        cost_bps=4.0,
        annualisation_days=annual_days,
    )


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tickers = list(ASSET_PANEL.keys())

    # Map config_name -> list of per-asset summaries
    smooth_configs: list[str] = [f"CZAR_b{b:g}_l{l:g}" for l in REG_LAMBDAS for b in BETAS]
    pksl_configs: list[str] = [f"PKSL_a{a:g}_l{l:g}" for a, l in PKSL_SPECS]
    ref_models = ("LGBM_MAE", "LGBM_Pinball", "TwoPillar_Conditional")
    all_keys = list(ref_models) + smooth_configs + pksl_configs
    total_trials = len(ref_models) + len(smooth_configs) + len(pksl_configs)
    per_cfg: dict[str, list[dict[str, Any]]] = {k: [] for k in all_keys}
    homo_grid_pbo: dict[str, dict[str, dict[str, float]]] = {}

    for tk in tickers:
        meta = ASSET_PANEL[tk]
        df_raw = download_or_load_asset(tk, CACHE_DIR)
        df_feat = build_causal_features(df_raw, horizon=HORIZON)
        ann = float(meta["annual_days"])

        ref_bundles = run_purged_walk_forward(
            df_feat,
            FEATURE_COLS,
            horizon=HORIZON,
            model_names=ref_models,
            min_train=MIN_TRAIN,
            step=STEP,
            cost_bps=4.0,
            annual_days=ann,
            seed=42,
            asset_name=tk,
        )
        mae_b = ref_bundles["LGBM_MAE"]

        # Record baselines with IDENTICAL n_trials=17 as all CZAR & PKSL variants (fair DSR!)
        for m in ref_models:
            b = ref_bundles[m]
            b.n_trials = total_trials
            fp = evaluate_four_pillar_protocol(b)
            mo8 = multi_offset_strategy_metrics(
                b.y, b.yhat, b.sigma, horizon=HORIZON, cost_bps=8.0, annualisation_days=ann
            )
            hac = dv_decomposition_hac_test(mae_b.y, mae_b.yhat, b.yhat, sigma=mae_b.sigma, tau=1.0, nlags=4)
            per_cfg[m].append(
                {
                    "ticker": tk,
                    "passed": bool(fp.passed),
                    "metrics": fp.metrics,
                    "net_sh8": float(mo8["mean_net_sharpe"]),
                    "dv_cap_t": float(hac["dv_cap"]["t_stat"]),
                    "dv_tiny_t": float(hac["dv_tiny"]["t_stat"]),
                    "dv_over_t": float(hac["dv_over"]["t_stat"]),
                    "mae_t": _paired_mae_t(mae_b.y, mae_b.yhat, b.yhat, nlags=4),
                }
            )

        smooth_r0_cols: list[np.ndarray] = []
        pksl_r0_cols: list[np.ndarray] = []

        # Record all 10 smooth CZAR-style variants
        for lam in REG_LAMBDAS:
            for beta in BETAS:
                ck = f"CZAR_b{beta:g}_l{lam:g}"
                b = _run_czar_variant(
                    df_feat, tk, ann, obj_kind="smooth", beta=beta, reg_lambda=lam, total_trials=total_trials, seed=42
                )
                fp = evaluate_four_pillar_protocol(b)
                mo4 = multi_offset_strategy_metrics(
                    b.y, b.yhat, b.sigma, horizon=HORIZON, cost_bps=4.0, annualisation_days=ann
                )
                mo8 = multi_offset_strategy_metrics(
                    b.y, b.yhat, b.sigma, horizon=HORIZON, cost_bps=8.0, annualisation_days=ann
                )
                smooth_r0_cols.append(mo4["offset_returns"][0])
                hac = dv_decomposition_hac_test(mae_b.y, mae_b.yhat, b.yhat, sigma=mae_b.sigma, tau=1.0, nlags=4)
                per_cfg[ck].append(
                    {
                        "ticker": tk,
                        "passed": bool(fp.passed),
                        "metrics": fp.metrics,
                        "net_sh8": float(mo8["mean_net_sharpe"]),
                        "dv_cap_t": float(hac["dv_cap"]["t_stat"]),
                        "dv_tiny_t": float(hac["dv_tiny"]["t_stat"]),
                        "dv_over_t": float(hac["dv_over"]["t_stat"]),
                        "mae_t": _paired_mae_t(mae_b.y, mae_b.yhat, b.yhat, nlags=4),
                    }
                )

        # Record all 4 exact kinked PKSL CZAR variants
        for alpha_v, lam_v in PKSL_SPECS:
            pk = f"PKSL_a{alpha_v:g}_l{lam_v:g}"
            b = _run_czar_variant(
                df_feat, tk, ann, obj_kind="pksl", alpha=alpha_v, reg_lambda=lam_v, total_trials=total_trials, seed=42
            )
            fp = evaluate_four_pillar_protocol(b)
            mo4 = multi_offset_strategy_metrics(
                b.y, b.yhat, b.sigma, horizon=HORIZON, cost_bps=4.0, annualisation_days=ann
            )
            mo8 = multi_offset_strategy_metrics(
                b.y, b.yhat, b.sigma, horizon=HORIZON, cost_bps=8.0, annualisation_days=ann
            )
            pksl_r0_cols.append(mo4["offset_returns"][0])
            hac = dv_decomposition_hac_test(mae_b.y, mae_b.yhat, b.yhat, sigma=mae_b.sigma, tau=1.0, nlags=4)
            per_cfg[pk].append(
                {
                    "ticker": tk,
                    "passed": bool(fp.passed),
                    "metrics": fp.metrics,
                    "net_sh8": float(mo8["mean_net_sharpe"]),
                    "dv_cap_t": float(hac["dv_cap"]["t_stat"]),
                    "dv_tiny_t": float(hac["dv_tiny"]["t_stat"]),
                    "dv_over_t": float(hac["dv_over"]["t_stat"]),
                    "mae_t": _paired_mae_t(mae_b.y, mae_b.yhat, b.yhat, nlags=4),
                }
            )

        mat_sm = np.column_stack(smooth_r0_cols)
        mat_all14 = np.column_stack(smooth_r0_cols + pksl_r0_cols)
        homo_grid_pbo[tk] = {
            "smooth_10": _cscv_pbo_and_loss_prob(mat_sm, n_blocks=8),
            "czar_pksl_14": _cscv_pbo_and_loss_prob(mat_all14, n_blocks=8),
        }
        print(
            f"  Completed CZAR+PKSL sweep for {tk:8s} | "
            f"PBO(10)={homo_grid_pbo[tk]['smooth_10']['pbo']:.3f} "
            f"(PoL={homo_grid_pbo[tk]['smooth_10']['prob_oos_loss']:.3f}) | "
            f"PBO(14)={homo_grid_pbo[tk]['czar_pksl_14']['pbo']:.3f} "
            f"(PoL={homo_grid_pbo[tk]['czar_pksl_14']['prob_oos_loss']:.3f})",
            flush=True,
        )

    summary_rows: list[dict[str, Any]] = []
    for key in all_keys:
        recs = per_cfg[key]
        is_czar = key.startswith("CZAR_")
        is_pksl = key.startswith("PKSL_")
        beta_v = (
            float(key.split("_b")[1].split("_l")[0])
            if is_czar
            else (round(pksl_correlated_beta(float(key.split("_a")[1].split("_l")[0])), 3) if is_pksl else None)
        )
        alpha_v = float(key.split("_a")[1].split("_l")[0]) if is_pksl else None
        lam_v = float(key.split("_l")[1]) if (is_czar or is_pksl) else None
        summary_rows.append(
            {
                "config": key,
                "is_czar": is_czar,
                "is_pksl": is_pksl,
                "alpha": alpha_v,
                "beta": beta_v,
                "reg_lambda": lam_v,
                "mae_vs_zero": round(float(np.mean([r["metrics"]["mae_vs_zero"] for r in recs])), 4),
                "crps_skill": round(float(np.mean([r["metrics"]["crps_skill"] or 0.0 for r in recs])), 4),
                "da_evt": round(float(np.mean([r["metrics"]["da_event"] for r in recs])), 4),
                "dv_cap_share": round(float(np.mean([r["metrics"]["dv_capture_share"] for r in recs])), 4),
                "dv_tiny_share": round(float(np.mean([r["metrics"]["dv_tiny_illusion_share"] for r in recs])), 4),
                "dv_over_share": round(float(np.mean([r["metrics"]["dv_overshoot_share"] for r in recs])), 4),
                "auc_cap": round(float(np.mean([r["metrics"]["auc_cap_event"] for r in recs])), 4),
                "med_mz_beta": round(float(np.median([r["metrics"]["mz_beta"] for r in recs])), 3),
                "med_disp_r": round(float(np.median([r["metrics"]["dispersion_ratio"] for r in recs])), 3),
                "net_sh4": round(float(np.mean([r["metrics"]["mean_net_sharpe"] for r in recs])), 3),
                "net_sh8": round(float(np.mean([r["net_sh8"] for r in recs])), 3),
                "full_pass_count": int(sum(1 for r in recs if r["passed"])),
                "n_assets": len(recs),
                "dv_cap_t_vs_mae": round(float(np.mean([r["dv_cap_t"] for r in recs])), 2),
                "dv_tiny_t_vs_mae": round(float(np.mean([r["dv_tiny_t"] for r in recs])), 2),
                "dv_over_t_vs_mae": round(float(np.mean([r["dv_over_t"] for r in recs])), 2),
                "mae_t_vs_mae": round(float(np.mean([r["mae_t"] for r in recs])), 2),
            }
        )

    pbo_10_mean = round(float(np.mean([v["smooth_10"]["pbo"] for v in homo_grid_pbo.values()])), 4)
    pol_10_mean = round(float(np.mean([v["smooth_10"]["prob_oos_loss"] for v in homo_grid_pbo.values()])), 4)
    pbo_14_mean = round(float(np.mean([v["czar_pksl_14"]["pbo"] for v in homo_grid_pbo.values()])), 4)
    pol_14_mean = round(float(np.mean([v["czar_pksl_14"]["prob_oos_loss"] for v in homo_grid_pbo.values()])), 4)

    payload = {
        "metadata": {
            "horizon": HORIZON,
            "betas": list(BETAS),
            "reg_lambdas": list(REG_LAMBDAS),
            "pksl_specs": [{"alpha": a, "reg_lambda": l, "beta_corr": round(pksl_correlated_beta(a), 3)} for a, l in PKSL_SPECS],
            "tickers": tickers,
            "n_trials_uniform": total_trials,
            "mean_homogeneous_pbo_smooth10": pbo_10_mean,
            "mean_homogeneous_pol_smooth10": pol_10_mean,
            "mean_homogeneous_pbo_all14": pbo_14_mean,
            "mean_homogeneous_pol_all14": pol_14_mean,
            "runtime_sec": round(time.perf_counter() - t0, 2),
        },
        "homogeneous_grid_pbo": homo_grid_pbo,
        "summary": summary_rows,
    }
    (OUT_DIR / "czar_sensitivity.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        f"# Table 6 — Smooth CZAR-Style & Exact Kinked PKSL CZAR Sensitivity Sweep (7 Assets, H=5D, N_trials={total_trials})",
        "",
        "Sweeps smooth `C^{1,1}` (piecewise-`C^2`) surrogate (`beta in {0, 1, 3, 10, 30}` x LightGBM leaf `L_2` `reg_lambda in {0.1, 5.0}`, `delta=1.5, eps_div=0.05`) "
        "and exact original kinked `C^0` PKSL CZAR (`arXiv:2609.36061`, `alpha in {1.0, 0.3, 0.05, 0.005}` with correlated `beta*(alpha)`) "
        "vs. `LGBM_MAE`, `LGBM_Pinball`, and `TwoPillar_Conditional`. "
        f"Homogeneous-grid CSCV PBO (PoL): Smooth-10 mean `{pbo_10_mean:.3f}` (`{pol_10_mean:.3f}`), All-14 mean `{pbo_14_mean:.3f}` (`{pol_14_mean:.3f}`).",
        "",
        "| Config | MAE/0 | CRPS Sk | DA_evt | Cap Sh | Tiny Sh | Over Sh | AUC_cap | Med β | Med disp | Sh4 | Sh8 | 4P (/7) | t(DV_cap) | t(MAE) |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tex = [
        "% Auto-generated by experiments/run_czar_sensitivity.py",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Smooth $C^{{1,1}}$ (piecewise-$C^2$) five-axiom \\texttt{{CZAR}}-style ($\\beta \\in \\{{0,1,3,10,30\\}}$, LightGBM leaf $L_2$ $\\lambda_{{\\text{{reg}}}} \\in \\{{0.1,5.0\\}}$) and exact original kinked \\texttt{{PKSL CZAR}} ($\\alpha \\in \\{{1.0,0.3,0.05,0.005\\}}$, correlated $\\beta^*(\\alpha)$; \\citealt{{pfeffer2026czar}}) sweep at uniform $N_{{\\text{{trials}}}}={total_trials}$ averaged across 7 assets ($H=5$D). Homogeneous-grid mean CSCV PBO (PoL): Smooth-10 $= {pbo_10_mean:.3f}$ ({pol_10_mean:.3f}), All-14 $= {pbo_14_mean:.3f}$ ({pol_14_mean:.3f}).}}",
        "\\label{tab:czar_sensitivity}",
        "\\small",
        "\\begin{tabular}{lrrrrrrrrrrr}",
        "\\toprule",
        "Config & MAE/0 & CRPS Sk & Cap Sh. & Tiny Sh. & Over Sh. & AUC$_{\\text{cap}}$ & Med $\\beta$ & Sh4 & 4P & $t$(Cap) & $t$(MAE) \\\\",
        "\\midrule",
    ]
    inserted_pksl_sep = False
    for r in summary_rows:
        if r["is_pksl"] and not inserted_pksl_sep:
            inserted_pksl_sep = True
            tex.append("\\midrule")
            md.append("| *Original Kinked PKSL CZAR (arXiv:2609.36061)* | | | | | | | | | | | | | | |")
        md.append(
            f"| `{r['config']}` | {r['mae_vs_zero']:.4f} | {r['crps_skill']:+.4f} "
            f"| {r['da_evt']:.3f} | {r['dv_cap_share']:.3f} | {r['dv_tiny_share']:.3f} "
            f"| {r['dv_over_share']:.3f} | {r['auc_cap']:.3f} | {r['med_mz_beta']:.2f} "
            f"| {r['med_disp_r']:.3f} | {r['net_sh4']:+.2f} | {r['net_sh8']:+.2f} "
            f"| {r['full_pass_count']}/{r['n_assets']} | {r['dv_cap_t_vs_mae']:+.2f} | {r['mae_t_vs_mae']:+.2f} |"
        )
        c_tex = r["config"].replace("_", "\\_")
        tex.append(
            f"{c_tex} & {r['mae_vs_zero']:.4f} & {r['crps_skill']:+.4f} "
            f"& {r['dv_cap_share']:.3f} & {r['dv_tiny_share']:.3f} & {r['dv_over_share']:.3f} "
            f"& {r['auc_cap']:.3f} & {r['med_mz_beta']:.2f} & {r['net_sh4']:+.2f} "
            f"& {r['full_pass_count']}/{r['n_assets']} & {r['dv_cap_t_vs_mae']:+.2f} & {r['mae_t_vs_mae']:+.2f} \\\\"
        )
    tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    (OUT_DIR / "table6_czar_sensitivity.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT_DIR / "table6_czar_sensitivity.tex").write_text("\n".join(tex), encoding="utf-8")
    print(f"Done in {time.perf_counter() - t0:.2f}s -> {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
