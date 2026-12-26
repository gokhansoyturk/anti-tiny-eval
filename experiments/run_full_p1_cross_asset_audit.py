"""Full-panel P1 causal mutant audit across all 7 assets x 3 horizons and all 9 admitted runs.

Verifies exact zero leakage under BOTH:
  1. Positive affine future corruption (1.65x + 0.10)
  2. Non-monotonic log-return inversion + shuffle (preserving positive prices)

Audits:
  - Feature-level: all 21 (asset, horizon) pairs x 17 columns (16 features + sigma_h) = 357 checks x 2 mutants.
  - Walk-forward pipeline-level: all 9 admitted (ticker, horizon, model) runs from
    outputs/cross_asset_benchmark.json (SPY & BTC-USD, H in {1, 5}D) plus HG=F (H=5D)
    reference models (Ridge_MSE, LGBM_CZAR, TwoPillar_Conditional).

Outputs:
  - outputs/full_p1_cross_asset_audit.json
  - Updates outputs/cross_asset_benchmark.json["full_p1_audit"]
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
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
    mutant_future_corruption_test,
    non_monotonic_future_corruption_test,
    run_purged_walk_forward,
)
from anti_tiny_eval.leakage_audit import _corrupt_future_non_monotonic  # noqa: E402


def _corrupt_ohlcv_affine(df_raw: pd.DataFrame, cutoff_idx: int, scale_mult: float = 1.65, shift: float = 0.10) -> pd.DataFrame:
    mut = df_raw.copy()
    for col in ("Open", "High", "Low", "Close"):
        if col in mut.columns:
            idx_c = mut.columns.get_loc(col)
            mut.iloc[cutoff_idx + 1 :, idx_c] = mut.iloc[cutoff_idx + 1 :, idx_c] * scale_mult + shift
    return mut


def _corrupt_ohlcv_non_monotonic(df_raw: pd.DataFrame, cutoff_idx: int, seed: int = 42) -> pd.DataFrame:
    cols = [c for c in ("Open", "High", "Low", "Close") if c in df_raw.columns]
    mut_sub = _corrupt_future_non_monotonic(df_raw[cols].copy(), cutoff_idx=cutoff_idx, seed=seed)
    mut = df_raw.copy()
    for c in cols:
        mut[c] = mut_sub[c]
    return mut


def main() -> int:
    t0 = time.perf_counter()
    ca_path = OUT_DIR / "cross_asset_benchmark.json"
    ca = json.loads(ca_path.read_text(encoding="utf-8"))
    tickers = list(ASSET_PANEL.keys())
    horizons = [1, 5, 20]
    audit_cols = list(FEATURE_COLS) + ["sigma_h"]

    # Gather all 9 admitted (ticker, horizon, model) runs + HG=F H=5D reference trio
    wf_targets: dict[tuple[str, int], list[str]] = defaultdict(list)
    admitted_runs: list[dict[str, Any]] = []
    for run in ca["runs"]:
        tk, h = run["ticker"], int(run["horizon"])
        for mn, mv in run["models"].items():
            if mv["four_pillar_passed"]:
                wf_targets[(tk, h)].append(mn)
                admitted_runs.append({"ticker": tk, "horizon": h, "model": mn})
    for m_ref in ("Ridge_MSE", "LGBM_CZAR", "TwoPillar_Conditional"):
        if m_ref not in wf_targets[("HG=F", 5)]:
            wf_targets[("HG=F", 5)].append(m_ref)

    print(f"Admitted runs found: {len(admitted_runs)} -> {[(r['ticker'], r['horizon'], r['model']) for r in admitted_runs]}", flush=True)

    # Load all cached assets once
    data_map = {tk: download_or_load_asset(tk, CACHE_DIR, refresh=False) for tk in tickers}

    # 1. Feature-level audit across all 21 (asset, horizon) pairs x 2 mutants
    feat_results: list[dict[str, Any]] = []
    global_feat_aff_max = 0.0
    global_feat_nm_max = 0.0
    for tk in tickers:
        df_raw = data_map[tk]
        cut_feat = min(1500, len(df_raw) - 50)
        for h in horizons:
            df_clean = build_causal_features(df_raw, horizon=h)
            df_aff = build_causal_features(_corrupt_ohlcv_affine(df_raw, cut_feat), horizon=h)
            df_nm = build_causal_features(_corrupt_ohlcv_non_monotonic(df_raw, cut_feat, seed=42), horizon=h)
            aff_max = 0.0
            nm_max = 0.0
            for col in audit_cols:
                a_clean = df_clean[col].to_numpy(dtype=np.float64)[: cut_feat + 1]
                a_aff = df_aff[col].to_numpy(dtype=np.float64)[: cut_feat + 1]
                a_nm = df_nm[col].to_numpy(dtype=np.float64)[: cut_feat + 1]
                d_aff = float(np.nanmax(np.abs(np.nan_to_num(a_clean - a_aff, nan=0.0))))
                d_nm = float(np.nanmax(np.abs(np.nan_to_num(a_clean - a_nm, nan=0.0))))
                # Check NaN-pattern parity as well
                assert np.array_equal(np.isnan(a_clean), np.isnan(a_aff)), f"NaN mismatch affine {tk} H={h} {col}"
                assert np.array_equal(np.isnan(a_clean), np.isnan(a_nm)), f"NaN mismatch non-mono {tk} H={h} {col}"
                aff_max = max(aff_max, d_aff)
                nm_max = max(nm_max, d_nm)
            global_feat_aff_max = max(global_feat_aff_max, aff_max)
            global_feat_nm_max = max(global_feat_nm_max, nm_max)
            feat_results.append(
                {
                    "ticker": tk,
                    "horizon": h,
                    "cutoff_idx": cut_feat,
                    "cutoff_date": df_raw.index[cut_feat].strftime("%Y-%m-%d"),
                    "n_cols": len(audit_cols),
                    "affine_max_diff": aff_max,
                    "non_monotonic_max_diff": nm_max,
                    "passed": bool(aff_max == 0.0 and nm_max == 0.0),
                }
            )
    print(
        f"Feature P1 audit ({len(feat_results)} pairs x {len(audit_cols)} cols): "
        f"affine_max={global_feat_aff_max:.2e}, non_mono_max={global_feat_nm_max:.2e}",
        flush=True,
    )

    # 2. Walk-forward pipeline-level audit across all 9 admitted runs + HG=F H=5D
    wf_results: list[dict[str, Any]] = []
    global_wf_aff_max = 0.0
    global_wf_nm_max = 0.0
    for (tk, h), models in sorted(wf_targets.items()):
        df_raw = data_map[tk]
        cut_wf = min(1800, len(df_raw) - 50)
        cut_date = df_raw.index[cut_wf]
        meta = ASSET_PANEL[tk]
        feat_clean = build_causal_features(df_raw, horizon=h)
        feat_aff = build_causal_features(_corrupt_ohlcv_affine(df_raw, cut_wf), horizon=h)
        feat_nm = build_causal_features(_corrupt_ohlcv_non_monotonic(df_raw, cut_wf, seed=42), horizon=h)

        need_cols = list(FEATURE_COLS) + ["sigma_h", "y_h"]
        clean_oos_idx = feat_clean[need_cols].replace([np.inf, -np.inf], np.nan).dropna().index[750:]
        pre_mask = clean_oos_idx <= cut_date
        n_pre = int(np.sum(pre_mask))
        assert n_pre > 0, f"No OOS dates <= {cut_date} for {tk} H={h}"

        b_clean = run_purged_walk_forward(
            feat_clean, FEATURE_COLS, horizon=h, model_names=models, min_train=750, step=125,
            cost_bps=4.0, annual_days=float(meta["annual_days"]), seed=42, asset_name=tk,
        )
        b_aff = run_purged_walk_forward(
            feat_aff, FEATURE_COLS, horizon=h, model_names=models, min_train=750, step=125,
            cost_bps=4.0, annual_days=float(meta["annual_days"]), seed=42, asset_name=tk,
        )
        b_nm = run_purged_walk_forward(
            feat_nm, FEATURE_COLS, horizon=h, model_names=models, min_train=750, step=125,
            cost_bps=4.0, annual_days=float(meta["annual_days"]), seed=42, asset_name=tk,
        )
        for m in models:
            da = float(np.max(np.abs(b_clean[m].yhat[:n_pre] - b_aff[m].yhat[:n_pre])))
            dn = float(np.max(np.abs(b_clean[m].yhat[:n_pre] - b_nm[m].yhat[:n_pre])))
            # Also check quantile cones
            qa = float(np.max(np.abs(b_clean[m].q_mat[:n_pre] - b_aff[m].q_mat[:n_pre])))
            qn = float(np.max(np.abs(b_clean[m].q_mat[:n_pre] - b_nm[m].q_mat[:n_pre])))
            global_wf_aff_max = max(global_wf_aff_max, da, qa)
            global_wf_nm_max = max(global_wf_nm_max, dn, qn)
            wf_results.append(
                {
                    "ticker": tk,
                    "horizon": h,
                    "model": m,
                    "is_admitted_run": {"ticker": tk, "horizon": h, "model": m} in admitted_runs,
                    "cutoff_idx": cut_wf,
                    "cutoff_date": cut_date.strftime("%Y-%m-%d"),
                    "n_oos_checked": n_pre,
                    "yhat_affine_max_diff": da,
                    "yhat_non_mono_max_diff": dn,
                    "qmat_affine_max_diff": qa,
                    "qmat_non_mono_max_diff": qn,
                    "passed": bool(max(da, dn, qa, qn) == 0.0),
                }
            )
            print(
                f"  WF [{tk:8s} H={h}D {m:21s}] n_pre={n_pre:4d} "
                f"| aff={da:.2e} (q={qa:.2e}) | nm={dn:.2e} (q={qn:.2e})",
                flush=True,
            )

    all_passed = bool(
        all(r["passed"] for r in feat_results) and all(r["passed"] for r in wf_results)
    )
    report = {
        "metadata": {
            "n_feature_pairs": len(feat_results),
            "n_feature_cols_per_pair": len(audit_cols),
            "n_total_feature_checks": len(feat_results) * len(audit_cols),
            "n_admitted_runs_audited": len(admitted_runs),
            "n_total_wf_pipelines_audited": len(wf_results),
            "global_feat_affine_max_diff": global_feat_aff_max,
            "global_feat_non_mono_max_diff": global_feat_nm_max,
            "global_wf_affine_max_diff": global_wf_aff_max,
            "global_wf_non_mono_max_diff": global_wf_nm_max,
            "all_passed": all_passed,
            "runtime_sec": round(time.perf_counter() - t0, 2),
        },
        "feature_audit": feat_results,
        "walk_forward_audit": wf_results,
    }
    (OUT_DIR / "full_p1_cross_asset_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Embed compact summary in cross_asset_benchmark.json
    ca["full_p1_audit"] = report["metadata"]
    ca_path.write_text(json.dumps(ca, indent=2), encoding="utf-8")

    print(
        f"FULL P1 AUDIT DONE in {time.perf_counter() - t0:.2f}s | all_passed={all_passed} | "
        f"wf_aff_max={global_wf_aff_max:.2e} | wf_nm_max={global_wf_nm_max:.2e}",
        flush=True,
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
