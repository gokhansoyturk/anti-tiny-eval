"""Offline unified evaluation: Multi-family TSFMs (Chronos-2, Chronos-3, TimesFM 2.5) vs ML.

v2 Major Revision upgrades (addressing Reviewers 1, 2, 3):
  - Native left-tail LightGBM quantiles q in {0.01, 0.025, 0.05} for LGBM_Pinball
  - Dual FZ0 (5%) reporting across ALL models: native/default tail AND common (q10, q50) tail
  - Unified Table 10 including Chronos3_Small_DefaultLeak as a separated reference row (N_trials=10)
  - TwoPillar_Conditional unconditional mu_t-head MAE/0 reported explicitly alongside theta^+-head
  - Strictly post-cutoff 2026-01-01+ slice (addressing pretraining-cutoff overlap)

Outputs:
  - outputs/tsfm2_cross_asset.json
  - outputs/tsfm_raw/aligned_multi_tsfm_ml.npz
  - outputs/table10_multi_tsfm_family.md / .tex
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
OUT_DIR = ROOT / "outputs"
RAW_DIR = OUT_DIR / "tsfm_raw"
CACHE_DIR = ROOT / "data_cache"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import lightgbm as lgb  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from anti_tiny_eval import (  # noqa: E402
    ASSET_PANEL,
    FEATURE_COLS,
    ForecastBundle,
    black_box_batch_hinge_test,
    build_causal_features,
    christoffersen_cc_test,
    crps_skill,
    download_or_load_asset,
    dv_decomposition_metrics,
    evaluate_four_pillar_protocol,
    evaluate_legacy_protocols,
    fz0_loss,
    multi_offset_strategy_metrics,
    run_purged_walk_forward,
)
from anti_tiny_eval.benchmark_models import _lgbm_params  # noqa: E402
from evaluate_tsfm_cross_asset import (  # noqa: E402
    HORIZON,
    QUANTILES,
    _causal_empirical_ref_quantiles,
    _causal_rolling_cqr,
    _ml_var_es_from_q5,
)

CLEAN_MODELS = (
    "Chronos2_Safe",
    "Chronos3_Small_Safe",
    "Chronos3_Small_CQR",
    "Chronos3_Base_Safe",
    "TimesFM25_Safe",
    "TimesFM25_CQR",
    "LGBM_MAE",
    "LGBM_Pinball",
    "LGBM_CZAR",
    "TwoPillar_Conditional",
)
ALL_MODELS = CLEAN_MODELS + ("Chronos3_Small_DefaultLeak",)
ML_MODELS = ("LGBM_MAE", "LGBM_Pinball", "LGBM_CZAR", "TwoPillar_Conditional")
NATIVE_TAIL_QS: tuple[float, ...] = (0.01, 0.025, 0.05)


def _safe_key(ticker: str) -> str:
    return ticker.replace("=", "_").replace("-", "_")


def _fit_native_lgbm_left_tail(
    df_feat,
    ml_sel: np.ndarray,
    *,
    min_train: int = 750,
    step: int = 125,
    cal_frac: float = 0.20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Train native LightGBM left-tail quantiles (0.01, 0.025, 0.05) for purged OOS rows."""
    cols = list(FEATURE_COLS)
    clean = df_feat[cols + ["sigma_h", "y_h"]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    x_all = clean[cols].to_numpy(dtype=np.float64)
    sigma_all = np.maximum(clean["sigma_h"].to_numpy(dtype=np.float64), 1e-6)
    y_all = clean["y_h"].to_numpy(dtype=np.float64)
    z_all = y_all / sigma_all
    n = len(clean)

    var_parts, es_parts = [], []
    fold_idx = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fold_start in range(min_train, n, step):
            fold_end = min(fold_start + step, n)
            avail_end = fold_start - HORIZON
            if avail_end < 120:
                continue
            cal_n = max(40, int(avail_end * cal_frac))
            cal_start = avail_end - cal_n
            tr_end = cal_start - HORIZON
            if tr_end < 60 or cal_n < 30:
                continue

            scaler = StandardScaler()
            x_tr = np.clip(scaler.fit_transform(x_all[:tr_end]), -8.0, 8.0)
            x_oos = np.clip(scaler.transform(x_all[fold_start:fold_end]), -8.0, 8.0)
            z_tr_fit = np.clip(z_all[:tr_end], -6.0, 6.0)
            sig_oos = sigma_all[fold_start:fold_end]

            q_preds = []
            for qv in NATIVE_TAIL_QS:
                reg = lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=float(qv),
                    **_lgbm_params(seed + fold_idx * 17 + int(qv * 1000), 40),
                )
                reg.fit(x_tr, z_tr_fit)
                q_preds.append(reg.predict(x_oos) * sig_oos)
            q_mat_lt = np.sort(np.column_stack(q_preds), axis=1)  # q01 <= q025 <= q05
            q01, q025, q05 = q_mat_lt[:, 0], q_mat_lt[:, 1], q_mat_lt[:, 2]
            # Trapezoidal ES_05 over [0, 0.05] with left tail clamped at q01
            es05 = (q01 * 0.01 + 0.5 * (q01 + q025) * 0.015 + 0.5 * (q025 + q05) * 0.025) / 0.05
            var_parts.append(q05)
            es_parts.append(np.minimum(es05, q05))
            fold_idx += 1

    var_all = np.concatenate(var_parts)[ml_sel]
    es_all = np.concatenate(es_parts)[ml_sel]
    return var_all, es_all


def _safe_fz0(y: np.ndarray, v05: np.ndarray, e05: np.ndarray) -> tuple[float, int]:
    valid = np.isfinite(y) & np.isfinite(v05) & np.isfinite(e05) & (e05 < -1e-3)
    n_inv = int(np.sum(~valid))
    if int(np.sum(valid)) < 10:
        return float("nan"), n_inv
    return float(fz0_loss(y[valid], v05[valid], e05[valid], alpha=0.05)), n_inv


def main() -> int:
    t0 = time.perf_counter()
    audit1 = json.loads((RAW_DIR / "tsfm_leakage_audit.json").read_text(encoding="utf-8"))
    npz1 = np.load(RAW_DIR / "tsfm_predictions.npz", allow_pickle=True)
    audit2 = json.loads((RAW_DIR / "tsfm2_leakage_audit.json").read_text(encoding="utf-8"))
    npz2 = np.load(RAW_DIR / "tsfm2_predictions.npz", allow_pickle=True)

    tickers = list(ASSET_PANEL.keys())
    per_asset: list[dict[str, Any]] = []
    aligned_cache: dict[str, np.ndarray] = {}
    n_trials = len(CLEAN_MODELS)  # 10 clean competitors

    for tk in tickers:
        sk = _safe_key(tk)
        ann = float(ASSET_PANEL[tk]["annual_days"])

        dates1 = np.array([str(x) for x in npz1[f"{sk}__dates"]])
        dates2 = np.array([str(x) for x in npz2[f"{sk}__dates"]])
        assert np.array_equal(dates1, dates2), f"Date misalignment between TSFM1 and TSFM2 on {tk}"

        y_h = np.asarray(npz1[f"{sk}__y_h"], dtype=np.float64)
        sig_h = np.asarray(npz1[f"{sk}__sigma_h"], dtype=np.float64)
        aligned_cache[f"{sk}__dates"] = dates1
        aligned_cache[f"{sk}__y_h"] = y_h
        aligned_cache[f"{sk}__sigma_h"] = sig_h

        df_raw = download_or_load_asset(tk, CACHE_DIR)
        df_feat = build_causal_features(df_raw, horizon=HORIZON)
        date_to_pos = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(df_feat.index)}
        eval_pos = np.array([date_to_pos[d] for d in dates1], dtype=np.int64)
        q_ref = _causal_empirical_ref_quantiles(
            df_feat["y_h"].to_numpy(dtype=np.float64),
            df_feat["sigma_h"].to_numpy(dtype=np.float64),
            eval_pos,
        )
        aligned_cache[f"{sk}__q_ref"] = q_ref

        ml_full = run_purged_walk_forward(
            df_feat,
            FEATURE_COLS,
            horizon=HORIZON,
            model_names=ML_MODELS,
            min_train=750,
            step=125,
            cost_bps=4.0,
            annual_days=ann,
            seed=42,
            asset_name=tk,
        )
        clean_feat = df_feat[list(FEATURE_COLS) + ["sigma_h", "y_h"]].replace([np.inf, -np.inf], np.nan).dropna()
        ml_dates_all = np.array([d.strftime("%Y-%m-%d") for d in clean_feat.index[750:]])
        ml_idx = {d: i for i, d in enumerate(ml_dates_all)}
        ml_sel = np.array([ml_idx[d] for d in dates1], dtype=np.int64)

        # Native left-tail quantiles for LGBM_Pinball (q in {0.01, 0.025, 0.05})
        v05_pb_nat, e05_pb_nat = _fit_native_lgbm_left_tail(df_feat, ml_sel, seed=42)

        l1 = audit1["per_asset_batch_leakage"][tk]
        l2 = audit2["per_asset_audit"][tk]

        bundle_map: dict[str, tuple[ForecastBundle, np.ndarray, np.ndarray]] = {}

        # Chronos-2 & Chronos-3 (including DefaultLeak reference)
        for tm in ("Chronos2_Safe", "Chronos3_Small_Safe", "Chronos3_Base_Safe", "Chronos3_Small_DefaultLeak"):
            q5 = np.asarray(npz1[f"{sk}__{tm}__q5"], dtype=np.float64)
            v05 = np.asarray(npz1[f"{sk}__{tm}__var05"], dtype=np.float64)
            e05 = np.asarray(npz1[f"{sk}__{tm}__es05"], dtype=np.float64)
            if tm == "Chronos2_Safe":
                bd, md = float(l1["c2_safe_log_max_diff"]), float(audit1["mutant_future_corruption"]["c2_safe_hg_max_diff"])
            elif tm == "Chronos3_Small_DefaultLeak":
                bd = float(l1["c3s_default_log_max_diff"])
                md = float(l1["c3s_default_xbatch_mutant_diff"])
            else:
                bd = float(l1.get("c3s_safe_xbatch_mutant_diff", 0.0))
                md = float(audit1["mutant_future_corruption"]["c3s_safe_hg_max_diff"])
            bundle_map[tm] = (
                ForecastBundle(
                    name=f"{tk}_5D_{tm}", y=y_h, yhat=q5[:, 2], sigma=sig_h, horizon=HORIZON,
                    q_mat=q5, quantiles=QUANTILES, q_ref=q_ref, target_mode="unconditional",
                    mutant_max_diff=md, batch_max_diff=bd, n_trials=n_trials,
                    cost_bps=4.0, annualisation_days=ann,
                ),
                v05, e05,
            )

        q5_c3s = np.asarray(npz1[f"{sk}__Chronos3_Small_Safe__q5"], dtype=np.float64)
        q5_c3c, v05_c3c, e05_c3c = _causal_rolling_cqr(y_h, sig_h, q5_c3s, window=250, alpha=0.20)
        bundle_map["Chronos3_Small_CQR"] = (
            ForecastBundle(
                name=f"{tk}_5D_Chronos3_Small_CQR", y=y_h, yhat=q5_c3c[:, 2], sigma=sig_h, horizon=HORIZON,
                q_mat=q5_c3c, quantiles=QUANTILES, q_ref=q_ref, target_mode="unconditional",
                mutant_max_diff=float(audit1["mutant_future_corruption"]["c3s_safe_hg_max_diff"]),
                batch_max_diff=float(l1.get("c3s_safe_xbatch_mutant_diff", 0.0)),
                n_trials=n_trials, cost_bps=4.0, annualisation_days=ann,
            ),
            v05_c3c, e05_c3c,
        )

        # Google TimesFM 2.5 (raw ordered + causal Split-CQR)
        q5_t2 = np.asarray(npz2[f"{sk}__TimesFM25_Safe__q5"], dtype=np.float64)
        v05_t2 = np.asarray(npz2[f"{sk}__TimesFM25_Safe__var05"], dtype=np.float64)
        e05_t2 = np.asarray(npz2[f"{sk}__TimesFM25_Safe__es05"], dtype=np.float64)
        t2_md = float(audit2["mutant_future_corruption"]["timesfm25_hg_max_diff"])
        t2_bd = float(l2["xbatch_mutant_diff"])
        bundle_map["TimesFM25_Safe"] = (
            ForecastBundle(
                name=f"{tk}_5D_TimesFM25_Safe", y=y_h, yhat=q5_t2[:, 2], sigma=sig_h, horizon=HORIZON,
                q_mat=q5_t2, quantiles=QUANTILES, q_ref=q_ref, target_mode="unconditional",
                mutant_max_diff=t2_md, batch_max_diff=t2_bd, n_trials=n_trials,
                cost_bps=4.0, annualisation_days=ann,
            ),
            v05_t2, e05_t2,
        )
        q5_t2c, v05_t2c, e05_t2c = _causal_rolling_cqr(y_h, sig_h, q5_t2, window=250, alpha=0.20)
        bundle_map["TimesFM25_CQR"] = (
            ForecastBundle(
                name=f"{tk}_5D_TimesFM25_CQR", y=y_h, yhat=q5_t2c[:, 2], sigma=sig_h, horizon=HORIZON,
                q_mat=q5_t2c, quantiles=QUANTILES, q_ref=q_ref, target_mode="unconditional",
                mutant_max_diff=t2_md, batch_max_diff=t2_bd, n_trials=n_trials,
                cost_bps=4.0, annualisation_days=ann,
            ),
            v05_t2c, e05_t2c,
        )

        # Aligned ML baselines
        for mm in ML_MODELS:
            bf = ml_full[mm]
            q5_m = bf.q_mat[ml_sel]
            if mm == "LGBM_Pinball":
                v05_m, e05_m = v05_pb_nat, e05_pb_nat
            else:
                v05_m, e05_m = _ml_var_es_from_q5(q5_m)
            bundle_map[mm] = (
                ForecastBundle(
                    name=f"{tk}_5D_{mm}", y=bf.y[ml_sel], yhat=bf.yhat[ml_sel], sigma=bf.sigma[ml_sel],
                    horizon=HORIZON, q_mat=q5_m, quantiles=QUANTILES, q_ref=q_ref,
                    p_pos=bf.p_pos[ml_sel] if bf.p_pos is not None else None,
                    target_mode=bf.target_mode, mutant_max_diff=0.0, batch_max_diff=0.0,
                    n_trials=n_trials, cost_bps=4.0, annualisation_days=ann,
                ),
                v05_m, e05_m,
            )

        mask_26 = dates1 >= "2026-01-01"
        asset_models: dict[str, Any] = {}
        asset_post26: dict[str, Any] = {}

        for mname in ALL_MODELS:
            b, v05_nat, e05_nat = bundle_map[mname]
            v05_com, e05_com = _ml_var_es_from_q5(b.q_mat)

            aligned_cache[f"{sk}__{mname}__yhat"] = b.yhat
            aligned_cache[f"{sk}__{mname}__q5"] = b.q_mat
            aligned_cache[f"{sk}__{mname}__var05"] = v05_nat
            aligned_cache[f"{sk}__{mname}__es05"] = e05_nat
            aligned_cache[f"{sk}__{mname}__var05_com"] = v05_com
            aligned_cache[f"{sk}__{mname}__es05_com"] = e05_com

            fp = evaluate_four_pillar_protocol(b)
            leg = evaluate_legacy_protocols(b)
            mo8 = multi_offset_strategy_metrics(b.y, b.yhat, b.sigma, horizon=HORIZON, cost_bps=8.0, annualisation_days=ann)
            fz0_nat, n_inv_nat = _safe_fz0(b.y, v05_nat, e05_nat)
            fz0_com, n_inv_com = _safe_fz0(b.y, v05_com, e05_com)
            hits80 = ((b.y >= b.q_mat[:, 0]) & (b.y <= b.q_mat[:, -1])).astype(np.int64)
            _, cc_p = christoffersen_cc_test(hits80, alpha=0.20, step=HORIZON)

            mu_mae_ratio = float(np.mean(np.abs(b.y - b.q_mat[:, 2])) / max(float(np.mean(np.abs(b.y))), 1e-12))
            bb_hinge = black_box_batch_hinge_test(
                b.y, b.yhat, b.sigma, horizon=HORIZON, n_perm=500, seed=42
            )

            asset_models[mname] = {
                "four_pillar_passed": bool(fp.passed),
                "pillar_passed": fp.pillar_passed,
                "pillar_reasons": fp.pillar_reasons,
                "legacy_eedf_passed": bool(leg["EEDF_DV"]["passed"]),
                "mae_vs_zero": float(fp.metrics["mae_vs_zero"]),
                "mu_head_mae_vs_zero": mu_mae_ratio,
                "crps_skill": float(fp.metrics["crps_skill"]),
                "fz0_native": float(fz0_nat),
                "fz0_common": float(fz0_com),
                "n_invalid_es_nat": n_inv_nat,
                "n_invalid_es_com": n_inv_com,
                "pi80": float(fp.metrics["pi80_coverage"]),
                "var05_hit_nat": float(np.mean(b.y <= v05_nat)),
                "var05_hit_com": float(np.mean(b.y <= v05_com)),
                "cc_p": float(cc_p),
                "dv_cap_share": float(fp.metrics["dv_capture_share"]),
                "dv_tiny_share": float(fp.metrics["dv_tiny_illusion_share"]),
                "dv_over_share": float(fp.metrics["dv_overshoot_share"]),
                "auc_cap": float(fp.metrics["auc_cap_event"]),
                "net_sh4": float(fp.metrics["mean_net_sharpe"]),
                "net_sh8": float(mo8["mean_net_sharpe"]),
                "dsr": float(fp.metrics["dsr"]),
                "pred_pos_rate": float(fp.metrics["pred_pos_rate"]),
                "actual_pos_rate": float(fp.metrics["actual_pos_rate"]),
                "black_box_hinge": bb_hinge,
            }

            # Post-cutoff 2026-01-01+ evaluation
            if int(np.sum(mask_26)) >= 30:
                y26, yh26, s26 = b.y[mask_26], b.yhat[mask_26], b.sigma[mask_26]
                q26, qr26 = b.q_mat[mask_26], b.q_ref[mask_26]
                f26_nat, _ = _safe_fz0(y26, v05_nat[mask_26], e05_nat[mask_26])
                f26_com, _ = _safe_fz0(y26, v05_com[mask_26], e05_com[mask_26])
                crps26 = crps_skill(y26, q26, qr26, quantiles=QUANTILES)
                dv26 = dv_decomposition_metrics(y26, yh26, s26, tau=1.0)["event"]
                mo26 = multi_offset_strategy_metrics(y26, yh26, s26, horizon=HORIZON, cost_bps=4.0, annualisation_days=ann)
                asset_post26[mname] = {
                    "n_rows": int(np.sum(mask_26)),
                    "mae_vs_zero": float(np.mean(np.abs(y26 - yh26)) / max(float(np.mean(np.abs(y26))), 1e-12)),
                    "crps_skill": float(crps26),
                    "fz0_native": float(f26_nat),
                    "fz0_common": float(f26_com),
                    "pi80": float(np.mean((y26 >= q26[:, 0]) & (y26 <= q26[:, -1]))),
                    "dv_cap_share": float(dv26["dv_capture_share"]),
                    "net_sh4": float(mo26["mean_net_sharpe"]),
                }

        per_asset.append(
            {
                "ticker": tk,
                "date_min": str(dates1[0]),
                "date_max": str(dates1[-1]),
                "n_2026_plus": int(np.sum(mask_26)),
                "timesfm25_audit": l2,
                "models": asset_models,
                "post_2026": asset_post26,
            }
        )
        print(f"  Evaluated {tk} ({dates1[0]} -> {dates1[-1]}, 2026+={int(np.sum(mask_26))})", flush=True)

    agg_rows: list[dict[str, Any]] = []
    post26_rows: list[dict[str, Any]] = []
    for mname in ALL_MODELS:
        ms = [pa["models"][mname] for pa in per_asset]
        agg_rows.append(
            {
                "model": mname,
                "is_leak_ref": mname == "Chronos3_Small_DefaultLeak",
                "mae_vs_zero": round(float(np.mean([m["mae_vs_zero"] for m in ms])), 6),
                "mu_head_mae_vs_zero": round(float(np.mean([m["mu_head_mae_vs_zero"] for m in ms])), 6),
                "crps_skill": round(float(np.mean([m["crps_skill"] for m in ms])), 6),
                "fz0_native": round(float(np.nanmean([m["fz0_native"] for m in ms])), 6),
                "fz0_common": round(float(np.nanmean([m["fz0_common"] for m in ms])), 6),
                "n_invalid_es_nat": int(sum(m["n_invalid_es_nat"] for m in ms)),
                "n_invalid_es_com": int(sum(m["n_invalid_es_com"] for m in ms)),
                "pi80": round(float(np.mean([m["pi80"] for m in ms])), 6),
                "var05_hit_nat": round(float(np.mean([m["var05_hit_nat"] for m in ms])), 6),
                "var05_hit_com": round(float(np.mean([m["var05_hit_com"] for m in ms])), 6),
                "dv_cap_share": round(float(np.mean([m["dv_cap_share"] for m in ms])), 6),
                "dv_tiny_share": round(float(np.mean([m["dv_tiny_share"] for m in ms])), 6),
                "dv_over_share": round(float(np.mean([m["dv_over_share"] for m in ms])), 6),
                "auc_cap": round(float(np.mean([m["auc_cap"] for m in ms])), 6),
                "net_sh4": round(float(np.mean([m["net_sh4"] for m in ms])), 6),
                "net_sh8": round(float(np.mean([m["net_sh8"] for m in ms])), 6),
                "p1_pass": int(sum(1 for m in ms if m["pillar_passed"]["P1_leakage"])),
                "eedf_pass": int(sum(1 for m in ms if m["legacy_eedf_passed"])),
                "full_pass": int(sum(1 for m in ms if m["four_pillar_passed"])),
            }
        )
        p26 = [pa["post_2026"][mname] for pa in per_asset if mname in pa["post_2026"]]
        if p26:
            post26_rows.append(
                {
                    "model": mname,
                    "n_rows_total": int(sum(r["n_rows"] for r in p26)),
                    "mae_vs_zero": round(float(np.mean([r["mae_vs_zero"] for r in p26])), 6),
                    "crps_skill": round(float(np.mean([r["crps_skill"] for r in p26])), 6),
                    "fz0_native": round(float(np.nanmean([r["fz0_native"] for r in p26])), 6),
                    "fz0_common": round(float(np.nanmean([r["fz0_common"] for r in p26])), 6),
                    "pi80": round(float(np.mean([r["pi80"] for r in p26])), 6),
                    "dv_cap_share": round(float(np.mean([r["dv_cap_share"] for r in p26])), 6),
                    "net_sh4": round(float(np.mean([r["net_sh4"] for r in p26])), 6),
                }
            )

    raw_cross_vals = [float(audit2["per_asset_audit"][tk]["raw_quantile_crossing_rate"]) for tk in tickers]
    xmut_vals = [float(audit2["per_asset_audit"][tk]["xbatch_mutant_diff"]) for tk in tickers]
    batch_vals = [float(audit2["per_asset_audit"][tk]["batch_log_max_diff"]) for tk in tickers]

    # Pooled 7-asset within-batch position (b = 0..63, 23 full batches < 1472) cliff profile
    clean_flagged_70 = int(
        sum(
            1
            for pa in per_asset
            for mn in CLEAN_MODELS
            if pa["models"][mn]["black_box_hinge"]["flagged_leak"]
        )
    )
    leak_flagged_7 = int(
        sum(
            1
            for pa in per_asset
            if pa["models"]["Chronos3_Small_DefaultLeak"]["black_box_hinge"]["flagged_leak"]
        )
    )
    leak_t_stats = [
        round(float(pa["models"]["Chronos3_Small_DefaultLeak"]["black_box_hinge"]["max_t_stat"]), 3)
        for pa in per_asset
    ]
    leak_p_vals = [
        round(float(pa["models"]["Chronos3_Small_DefaultLeak"]["black_box_hinge"]["p_value"]), 4)
        for pa in per_asset
    ]
    leak_bs = [
        int(pa["models"]["Chronos3_Small_DefaultLeak"]["black_box_hinge"]["detected_batch_size"])
        for pa in per_asset
    ]
    bpos_corr_leak, bpos_corr_safe = [], []
    bpos_err_leak, bpos_err_safe = [], []
    for bp in range(64):
        yl_l, pl_l, ps_l, el_l, es_l = [], [], [], [], []
        for tk in tickers:
            sk = _safe_key(tk)
            idx = np.arange(bp, 1472, 64)
            y_a = aligned_cache[f"{sk}__y_h"][idx]
            s_a = np.maximum(aligned_cache[f"{sk}__sigma_h"][idx], 1e-6)
            p_l = aligned_cache[f"{sk}__Chronos3_Small_DefaultLeak__yhat"][idx]
            p_s = aligned_cache[f"{sk}__Chronos3_Small_Safe__yhat"][idx]
            yl_l.append(y_a / s_a)
            pl_l.append(p_l / s_a)
            ps_l.append(p_s / s_a)
            el_l.append(np.abs(y_a - p_l) / s_a)
            es_l.append(np.abs(y_a - p_s) / s_a)
        yz = np.concatenate(yl_l)
        bpos_corr_leak.append(round(float(np.corrcoef(yz, np.concatenate(pl_l))[0, 1]), 5))
        bpos_corr_safe.append(round(float(np.corrcoef(yz, np.concatenate(ps_l))[0, 1]), 5))
        bpos_err_leak.append(round(float(np.mean(np.concatenate(el_l))), 5))
        bpos_err_safe.append(round(float(np.mean(np.concatenate(es_l))), 5))

    black_box_summary = {
        "n_clean_pairs": len(CLEAN_MODELS) * len(tickers),
        "clean_flagged_70": clean_flagged_70,
        "default_leak_flagged_7": leak_flagged_7,
        "default_leak_max_t": leak_t_stats,
        "default_leak_p_values": leak_p_vals,
        "default_leak_detected_B": leak_bs,
        "bpos_0_63_corr_leak": bpos_corr_leak,
        "bpos_0_63_corr_safe": bpos_corr_safe,
        "bpos_0_63_err_z_leak": bpos_err_leak,
        "bpos_0_63_err_z_safe": bpos_err_safe,
    }

    payload = {
        "metadata": {
            "timesfm25_model_id": audit2["model_id"],
            "gpu_name": audit2["gpu_name"],
            "transformers_version": audit2["transformers_version"],
            "horizon": HORIZON,
            "n_eval": int(audit2["n_eval"]),
            "n_trials": n_trials,
            "context_len": int(audit2["context_len"]),
            "timesfm25_raw_q_crossing_min": round(min(raw_cross_vals), 4),
            "timesfm25_raw_q_crossing_max": round(max(raw_cross_vals), 4),
            "timesfm25_raw_q_crossing_mean": round(float(np.mean(raw_cross_vals)), 4),
            "timesfm25_xbatch_mutant_max": float(max(xmut_vals)),
            "timesfm25_batch_log_diff_min": float(min(batch_vals)),
            "timesfm25_batch_log_diff_max": float(max(batch_vals)),
            "timesfm25_hg_future_mutant": float(audit2["mutant_future_corruption"]["timesfm25_hg_max_diff"]),
            "truncate_negative_mixed_batch_diff": float(audit2["mutant_future_corruption"]["truncate_negative_mixed_batch_diff"]),
            "post_2026_rows_total": int(sum(pa["n_2026_plus"] for pa in per_asset)),
            "runtime_sec": round(time.perf_counter() - t0, 2),
        },
        "black_box_hinge_audit": black_box_summary,
        "aggregate_table10": agg_rows,
        "post_2026_slice": post26_rows,
        "per_asset": per_asset,
    }

    (OUT_DIR / "tsfm2_cross_asset.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    np.savez_compressed(RAW_DIR / "aligned_multi_tsfm_ml.npz", **aligned_cache)

    # Write unified Table 10 Markdown + LaTeX (clean models + separated DefaultLeak reference)
    md_lines = [
        "# Table 10 — Unified Multi-Family Zero-Leakage TSFM vs. ML Benchmark (`7` Assets, `1,500` OOS Days, `H=5D`, `N_trials=10`)",
        "",
        f"Reports **both** native/default `FZ0 (nat)` and common `(q10, q50)`-derived `FZ0 (com)`. "
        f"`TwoPillar_Conditional` uses decoupled heads (`θ±` for `yhat`, `μ_t` for `q_mat`: `μ_t MAE/0 = "
        f"{next(r['mu_head_mae_vs_zero'] for r in agg_rows if r['model']=='TwoPillar_Conditional'):.3f}`).",
        "",
        "| Model | MAE/0 | CRPS Sk | FZ0 (nat) | FZ0 (com) | PI80 | VaR5 | Cap Sh | Tiny Sh | AUC_cap | Sh4 | Sh8 | P1 | 4P |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Unified Multi-Family Zero-Leakage TSFM Benchmark (\texttt{Chronos-2}, \texttt{Chronos-3}, \texttt{TimesFM-2.5-200m}) vs.\ Aligned ML Baselines across 7 Assets (1,500 OOS Days each, $H=5$D, $N_{\text{trials}}=10$, 7-asset macro means). \texttt{FZ0 (nat)} uses native/CQR left tails (\texttt{LGBM\_Pinball}: native $q\in\{0.01,0.025,0.05\}$); \texttt{FZ0 (com)} applies the identical $(q_{10}, q_{50})$ tail multiplier to all models ($\text{ES}_{0.05} < -10^{-3}$).}",
        r"\label{tab:multi_tsfm_family}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrrrrcc}",
        r"\toprule",
        r"Model & MAE/0 & CRPS Sk & FZ0 (nat) & FZ0 (com) & PI80 & VaR5 & Cap Sh & Tiny Sh & AUC$_{\text{cap}}$ & Sh4 & Sh8 & P1 & 4P \\",
        r"\midrule",
    ]
    for r in agg_rows:
        if r["is_leak_ref"]:
            tex_lines.append(r"\midrule")
            md_lines.append("| *Leakage Ref.* | | | | | | | | | | | | | |")
        md_lines.append(
            f"| `{r['model']}` | {r['mae_vs_zero']:.3f} | {r['crps_skill']:+.3f} | {r['fz0_native']:.3f} | {r['fz0_common']:.3f} | "
            f"{r['pi80']*100:.1f}% | {r['var05_hit_nat']*100:.1f}% | {r['dv_cap_share']:.3f} | {r['dv_tiny_share']:.3f} | "
            f"{r['auc_cap']:.3f} | {r['net_sh4']:+.2f} | {r['net_sh8']:+.2f} | "
            f"{r['p1_pass']}/7 | **{r['full_pass']}/7** |"
        )
        m_tex = r["model"].replace("_", r"\_")
        tex_lines.append(
            f"\\texttt{{{m_tex}}} & {r['mae_vs_zero']:.3f} & {r['crps_skill']:+.3f} & {r['fz0_native']:.3f} & {r['fz0_common']:.3f} & "
            f"{r['pi80']*100:.1f}\\% & {r['var05_hit_nat']*100:.1f}\\% & {r['dv_cap_share']:.3f} & {r['dv_tiny_share']:.3f} & "
            f"{r['auc_cap']:.3f} & {r['net_sh4']:+.2f} & {r['net_sh8']:+.2f} & "
            f"{r['p1_pass']}/7 & \\textbf{{{r['full_pass']}/7}} \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (OUT_DIR / "table10_multi_tsfm_family.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (OUT_DIR / "table10_multi_tsfm_family.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(f"Completed unified multi-family TSFM evaluation in {time.perf_counter() - t0:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
