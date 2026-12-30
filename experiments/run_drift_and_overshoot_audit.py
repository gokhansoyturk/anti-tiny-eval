"""Reproducible audit of overshoot-cap invariance, pillar isolation, and expanding-drift baselines.

Reads outputs/cross_asset_benchmark.json to verify:
  - Maximum observed dv_overshoot_share across all 168 real-market runs (0.0226)
  - Number of decisions altered by tightening 0.45 -> 0.30 (0/168)
  - Total and solo-pillar failure counts across the 147 non-zero evaluations
And runs strictly causal ExpandingDrift_raw_mean and ExpandingDrift_z_scaled
baselines across all 21 (asset, horizon) pairs through the exact Four-Pillar
Admissibility Protocol (N_trials=8, double-H purged walk-forward, Split-CQR).

Outputs:
  - outputs/drift_and_overshoot_audit.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
OUT_DIR = ROOT / "outputs"
CACHE_DIR = ROOT / "data_cache"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from anti_tiny_eval import (  # noqa: E402
    ASSET_PANEL,
    ForecastBundle,
    build_causal_features,
    download_or_load_asset,
    evaluate_four_pillar_protocol,
)
from anti_tiny_eval.benchmark_models import QUANTILES, _apply_point_split_cqr  # noqa: E402

HORIZONS: tuple[int, ...] = (1, 5, 20)
MIN_TRAIN = 750
STEP = 125
CAL_FRAC = 0.20
N_TRIALS = 8


def _audit_cross_asset_json() -> dict[str, Any]:
    ca = json.loads((OUT_DIR / "cross_asset_benchmark.json").read_text(encoding="utf-8"))
    all_overs: list[tuple[float, str, int, str]] = []
    p_fail: dict[str, int] = {}
    p_solo: dict[str, int] = {}
    p3_solo_runs: list[dict[str, Any]] = []
    n_total = 0
    n_nonzero = 0

    for pair in ca["runs"]:
        tk = str(pair["ticker"])
        h = int(pair["horizon"])
        for mn, md in pair["models"].items():
            n_total += 1
            ov = float(md["metrics"].get("dv_overshoot_share", 0.0))
            all_overs.append((ov, tk, h, mn))
            if mn == "Zero_Baseline":
                continue
            n_nonzero += 1
            pp = md["pillar_passed"]
            if not p_fail:
                p_fail = {k: 0 for k in pp}
                p_solo = {k: 0 for k in pp}
            failed = [k for k, v in pp.items() if not v]
            for k in failed:
                p_fail[k] += 1
            if len(failed) == 1:
                p_solo[failed[0]] += 1
                if failed[0] == "P3_capture":
                    p3_solo_runs.append(
                        {
                            "ticker": tk,
                            "horizon": h,
                            "model": mn,
                            "reasons": md.get("pillar_reasons", {}).get("P3_capture", []),
                        }
                    )

    all_overs.sort(reverse=True)
    top = all_overs[0]
    n_altered = sum(1 for x in all_overs if 0.30 < x[0] <= 0.45)
    return {
        "n_total_runs": n_total,
        "n_nonzero_runs": n_nonzero,
        "max_dv_overshoot_share": round(top[0], 6),
        "max_overshoot_run": {"ticker": top[1], "horizon": top[2], "model": top[3]},
        "n_altered_045_to_030": n_altered,
        "nonzero_total_failures_per_pillar": p_fail,
        "nonzero_solo_failures_per_pillar": p_solo,
        "p3_solo_failed_runs": p3_solo_runs,
    }


def _run_expanding_drift_baseline(mode_name: str) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    admitted: list[dict[str, Any]] = []
    for tk, meta in ASSET_PANEL.items():
        df_raw = download_or_load_asset(tk, CACHE_DIR)
        ann = float(meta["annual_days"])
        for h in HORIZONS:
            df_feat = build_causal_features(df_raw, horizon=h)
            clean = df_feat[["sigma_h", "y_h"]].replace([np.inf, -np.inf], np.nan).dropna()
            y_all = clean["y_h"].to_numpy(dtype=np.float64)
            s_all = np.maximum(clean["sigma_h"].to_numpy(dtype=np.float64), 1e-6)
            z_all = y_all / s_all
            n = len(clean)

            ys, ps, ss, qs, qrs = [], [], [], [], []
            for fold_start in range(MIN_TRAIN, n, STEP):
                fold_end = min(fold_start + STEP, n)
                avail_end = fold_start - h
                if avail_end < 120:
                    continue
                cal_n = max(40, int(avail_end * CAL_FRAC))
                cal_start = avail_end - cal_n
                tr_end = cal_start - h
                if tr_end < 60 or cal_n < 30:
                    continue
                y_cal = y_all[cal_start:avail_end]
                sig_cal = s_all[cal_start:avail_end]
                y_oos = y_all[fold_start:fold_end]
                sig_oos = s_all[fold_start:fold_end]
                if mode_name == "ExpandingDrift_z_scaled":
                    mu_z = float(np.mean(z_all[:tr_end]))
                    pred_cal = np.full_like(y_cal, mu_z) * sig_cal
                    pred_oos = np.full_like(y_oos, mu_z) * sig_oos
                else:
                    mu_y = float(np.mean(y_all[:tr_end]))
                    pred_cal = np.full_like(y_cal, mu_y)
                    pred_oos = np.full_like(y_oos, mu_y)
                q_mat_oos = _apply_point_split_cqr(pred_cal, y_cal, sig_cal, pred_oos, sig_oos)
                q_ref_z = np.quantile(z_all[:avail_end], QUANTILES)
                q_ref_oos = np.sort(sig_oos[:, None] * q_ref_z[None, :], axis=1)
                ys.append(y_oos)
                ps.append(pred_oos)
                ss.append(sig_oos)
                qs.append(q_mat_oos)
                qrs.append(q_ref_oos)

            bundle = ForecastBundle(
                name=f"{tk}_{h}D_{mode_name}",
                y=np.concatenate(ys),
                yhat=np.concatenate(ps),
                sigma=np.concatenate(ss),
                horizon=h,
                q_mat=np.vstack(qs),
                quantiles=QUANTILES,
                q_ref=np.vstack(qrs),
                target_mode="unconditional",
                n_trials=N_TRIALS,
                cost_bps=4.0,
                annualisation_days=ann,
            )
            res = evaluate_four_pillar_protocol(bundle)
            m = res.metrics
            row = {
                "ticker": tk,
                "horizon": h,
                "passed": bool(res.passed),
                "pillar_passed": {k: bool(v) for k, v in res.pillar_passed.items()},
                "failed_reasons": {
                    k: list(v) for k, v in res.pillar_reasons.items() if not res.pillar_passed[k]
                },
                "mean_net_sharpe": round(float(m["mean_net_sharpe"]), 4),
                "dsr": round(float(m["dsr"]), 4),
                "pred_pos_rate": round(float(m["pred_pos_rate"]), 4),
                "balanced_da": round(float(m["balanced_da"]), 4),
                "mz_beta": round(float(m["mz_beta"]), 4),
                "corr": round(float(m["corr"]), 4),
            }
            rows.append(row)
            if res.passed:
                admitted.append({"ticker": tk, "horizon": h})

    return {
        "n_pairs": len(rows),
        "n_admitted": len(admitted),
        "admitted": admitted,
        "rows": rows,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ca_audit = _audit_cross_asset_json()
    drift_raw = _run_expanding_drift_baseline("ExpandingDrift_raw_mean")
    drift_z = _run_expanding_drift_baseline("ExpandingDrift_z_scaled")

    payload = {
        "cross_asset_overshoot_and_pillars": ca_audit,
        "expanding_drift_raw_mean": drift_raw,
        "expanding_drift_z_scaled": drift_z,
    }
    out_path = OUT_DIR / "drift_and_overshoot_audit.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        f"Overshoot audit ({ca_audit['n_total_runs']} runs): "
        f"max={ca_audit['max_dv_overshoot_share']:.6f} ({ca_audit['max_overshoot_run']}), "
        f"altered_0.45_to_0.30={ca_audit['n_altered_045_to_030']}"
    )
    print(f"Non-zero ({ca_audit['n_nonzero_runs']}) total failures: {ca_audit['nonzero_total_failures_per_pillar']}")
    print(f"Non-zero ({ca_audit['n_nonzero_runs']}) solo failures:  {ca_audit['nonzero_solo_failures_per_pillar']}")
    print(f"P3 solo kills: {ca_audit['p3_solo_failed_runs']}")
    for label, obj in (("ExpandingDrift_raw_mean", drift_raw), ("ExpandingDrift_z_scaled", drift_z)):
        print(f"{label}: {obj['n_admitted']}/{obj['n_pairs']} admitted")
        for r in obj["rows"]:
            if r["ticker"] in ("SPY", "BTC-USD") and r["horizon"] in (1, 5):
                print(
                    f"  {r['ticker']:8s} H={r['horizon']} Sh4={r['mean_net_sharpe']:+.2f} "
                    f"DSR={r['dsr']:.2f} p_pos={r['pred_pos_rate']:.3f} "
                    f"fail={list(r['failed_reasons'].keys())}"
                )
    print(f"Saved -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
