"""Colab T4 GPU worker: 7-asset Google TimesFM 2.5 (200M) zero-shot audit & inference.

Runs inside Colab using native transformers.TimesFm2_5ModelForPrediction in float32.
Reads cached OHLCV CSVs from /content/data_cache/ and writes:
  - /content/tsfm_results/tsfm2_leakage_audit.json
  - /content/tsfm_results/tsfm2_predictions.npz

Also measures raw quantile-crossing rates across full_predictions[:, :, 1:10]
and records both batch=1 vs batch=64 diffs and causal cross-window perturbation
mutant diffs (window[63]*10 -> window[0]) across all 7 assets.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import TimesFm2_5ModelForPrediction

DATA_DIR = Path("/content/data_cache")
OUT_DIR = Path("/content/tsfm_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "google/timesfm-2.5-200m-transformers"
ASSETS: tuple[tuple[str, str, bool], ...] = (
    ("HG=F", "HG_F.csv", True),
    ("CL=F", "CL_F.csv", True),
    ("GC=F", "GC_F.csv", True),
    ("SPY", "SPY.csv", True),
    ("EURUSD=X", "EURUSD_X.csv", True),
    ("BTC-USD", "BTC_USD.csv", False),
    ("TLT", "TLT.csv", True),
)

HORIZON = 5
CONTEXT_LEN = 252
N_EVAL = 1500
BATCH_SIZE = 64
# TimesFM-2.5 full_predictions indices 1..9 correspond to quantiles 0.1..0.9
# (index 0 is the separate mean head; decode_index=5 is q50).


def _load_closes(csv_path: Path, drop_weekends: bool) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    df.index = idx.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    close = pd.to_numeric(df["Close"], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(close) & (close > 0.0)
    if drop_weekends:
        valid &= (df.index.dayofweek < 5)
    dates = df.index[valid].strftime("%Y-%m-%d").to_numpy()
    return dates, close[valid]


def _causal_ewma_h_vol(closes: np.ndarray, horizon: int = 5, decay: float = 0.94, min_init: int = 20) -> np.ndarray:
    log_c = np.log(np.maximum(closes, 1e-12))
    r = np.zeros_like(log_c)
    r[1:] = np.diff(log_c)
    n = len(r)
    out = np.empty(n, dtype=np.float64)
    h_sc = math.sqrt(horizon)
    var_t = float(np.var(r[:min_init], ddof=1)) if n >= min_init else 1e-4
    for t in range(n):
        if t < min_init:
            cur_v = float(np.var(r[: t + 1], ddof=1)) if t >= 2 else float(r[t] ** 2)
            out[t] = max(math.sqrt(max(cur_v, 0.0)) * h_sc, 1e-4)
            if t == min_init - 1:
                var_t = max(cur_v, 0.0)
        else:
            var_t = decay * var_t + (1.0 - decay) * float(r[t] * r[t])
            out[t] = max(math.sqrt(max(var_t, 0.0)) * h_sc, 1e-4)
    return out


def _predict_q9_prices(
    model: TimesFm2_5ModelForPrediction,
    batch_tensors: list[torch.Tensor],
) -> np.ndarray:
    """Return raw (unordered) 9-quantile prices (B, 9) at horizon step HORIZON-1."""
    # TimesFM-2.5 patch_length=32 requires forecast_context_len divisible by 32;
    # input tensors remain strictly 252 bars (left-padded by model._preprocess to 256).
    pad_ctx = int(math.ceil(CONTEXT_LEN / 32) * 32)
    with torch.no_grad():
        out = model(
            past_values=batch_tensors,
            forecast_context_len=pad_ctx,
            truncate_negative=False,
        )
    full = out["full_predictions"][:, HORIZON - 1, 1:10].detach().float().cpu().numpy()
    return np.asarray(full, dtype=np.float64)


def _to_log_q5_and_tail(
    q9_raw_prices: np.ndarray,
    anchors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute raw quantile crossing rate, ordered q5 log returns, and normal-tail (VaR05, ES05)."""
    q9_log_raw = np.log(np.maximum(q9_raw_prices, 1e-8) / np.maximum(anchors[:, None], 1e-8))
    raw_cross_rate = float(np.mean(np.any(np.diff(q9_log_raw, axis=1) < -1e-9, axis=1)))
    q9_ord = np.sort(q9_log_raw, axis=1)

    q10 = q9_ord[:, 0]
    q25 = 0.5 * (q9_ord[:, 1] + q9_ord[:, 2])
    q50 = q9_ord[:, 4]
    q75 = 0.5 * (q9_ord[:, 6] + q9_ord[:, 7])
    q90 = q9_ord[:, 8]
    q5 = np.sort(np.column_stack([q10, q25, q50, q75, q90]), axis=1)

    # Consistent normal tail extrapolation from lower half-width (matching ML baselines)
    low_hw = np.maximum(q5[:, 2] - q5[:, 0], 1e-5)
    var_05 = q5[:, 2] - 1.2835 * low_hw
    es_05 = np.minimum(q5[:, 2] - 1.6095 * low_hw, var_05)
    return q5, var_05, es_05, raw_cross_rate


def main() -> int:
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Loading {MODEL_ID} on {gpu_name} | transformers {transformers.__version__}", flush=True)
    model = TimesFm2_5ModelForPrediction.from_pretrained(
        MODEL_ID, dtype=torch.float32, device_map="cuda"
    )
    model.eval()

    audit: dict[str, Any] = {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "context_len": CONTEXT_LEN,
        "horizon": HORIZON,
        "n_eval": N_EVAL,
        "batch_size": BATCH_SIZE,
        "truncate_negative_flag": False,
        "note_batch_input_min": (
            "Transformers forward() computes batch-wide input_min when truncate_negative=True; "
            "we pass truncate_negative=False explicitly and audit cross-window perturbations."
        ),
        "per_asset_audit": {},
        "mutant_future_corruption": {},
        "runtimes_sec": {},
    }
    npz_payload: dict[str, np.ndarray] = {}

    for tk, fname, drop_wknd in ASSETS:
        t0 = time.perf_counter()
        dates, closes = _load_closes(DATA_DIR / fname, drop_weekends=drop_wknd)
        sig_all = _causal_ewma_h_vol(closes, horizon=HORIZON)
        end_idx = len(closes) - HORIZON
        origins = np.arange(end_idx - N_EVAL, end_idx, dtype=np.int64)
        y_h = np.log(closes[origins + HORIZON] / closes[origins])
        safe_k = tk.replace("=", "_").replace("-", "_")
        npz_payload[f"{safe_k}__dates"] = dates[origins]
        npz_payload[f"{safe_k}__y_h"] = y_h
        npz_payload[f"{safe_k}__sigma_h"] = sig_all[origins]

        contexts = [
            torch.tensor(closes[int(p) + 1 - CONTEXT_LEN : int(p) + 1], dtype=torch.float32, device="cuda")
            for p in origins
        ]
        anchors = closes[origins]

        # Batch independence + cross-window mutant on last 64 windows
        tail_ctx = contexts[-64:]
        tail_anc = anchors[-64:]
        b64 = _predict_q9_prices(model, tail_ctx)
        b1 = np.vstack([_predict_q9_prices(model, [c]) for c in tail_ctx])
        l64, _, _, _ = _to_log_q5_and_tail(b64, tail_anc)
        l1, _, _, _ = _to_log_q5_and_tail(b1, tail_anc)
        batch_log_diff = float(np.max(np.abs(l64 - l1)))

        ctx_xmut = list(tail_ctx)
        ctx_xmut[-1] = ctx_xmut[-1] * 10.0
        b64_xm = _predict_q9_prices(model, ctx_xmut)
        xmut_diff = float(np.max(np.abs(b64_xm[0] - b64[0])))

        # Full 1,500-day zero-shot inference
        all_q5 = np.empty((N_EVAL, 5), dtype=np.float64)
        all_var = np.empty(N_EVAL, dtype=np.float64)
        all_es = np.empty(N_EVAL, dtype=np.float64)
        all_raw_q9 = np.empty((N_EVAL, 9), dtype=np.float64)
        raw_cross_hits = 0
        for b in range(0, N_EVAL, BATCH_SIZE):
            b_end = min(b + BATCH_SIZE, N_EVAL)
            qp = _predict_q9_prices(model, contexts[b:b_end])
            q5, v05, e05, rc = _to_log_q5_and_tail(qp, anchors[b:b_end])
            all_q5[b:b_end] = q5
            all_var[b:b_end] = v05
            all_es[b:b_end] = e05
            all_raw_q9[b:b_end] = qp
            raw_cross_hits += int(round(rc * (b_end - b)))

        raw_cross_rate = float(raw_cross_hits / N_EVAL)
        # Store raw crossing rate AND monotonic q5
        npz_payload[f"{safe_k}__TimesFM25_Safe__q5"] = all_q5
        npz_payload[f"{safe_k}__TimesFM25_Safe__var05"] = all_var
        npz_payload[f"{safe_k}__TimesFM25_Safe__es05"] = all_es
        dt = float(time.perf_counter() - t0)
        audit["runtimes_sec"][f"{tk}__TimesFM25_Safe"] = round(dt, 2)
        audit["per_asset_audit"][tk] = {
            "batch_log_max_diff": batch_log_diff,
            "xbatch_mutant_diff": xmut_diff,
            "raw_quantile_crossing_rate": raw_cross_rate,
        }
        print(
            f"  TimesFM25 {tk:10s}: {dt:.2f}s | batch_diff={batch_log_diff:.2e} | "
            f"xmut={xmut_diff:.2e} | raw_q_cross={raw_cross_rate:.4f}",
            flush=True,
        )

    # Future-corruption mutant on HG=F
    _, hg_c = _load_closes(DATA_DIR / "HG_F.csv", drop_weekends=True)
    hg_cut = len(hg_c) - HORIZON - 1
    hg_mut = hg_c.copy()
    hg_mut[hg_cut + 1 :] *= 1.65
    w_cl = torch.tensor(hg_c[hg_cut + 1 - CONTEXT_LEN : hg_cut + 1], dtype=torch.float32, device="cuda")
    w_mu = torch.tensor(hg_mut[hg_cut + 1 - CONTEXT_LEN : hg_cut + 1], dtype=torch.float32, device="cuda")
    p_cl = _predict_q9_prices(model, [w_cl])
    p_mu = _predict_q9_prices(model, [w_mu])
    audit["mutant_future_corruption"]["timesfm25_hg_max_diff"] = float(np.max(np.abs(p_cl - p_mu)))

    # Also test truncate_negative=True cross-window coupling with a negative series
    pad_ctx = int(math.ceil(CONTEXT_LEN / 32) * 32)
    pos_s = torch.linspace(10.0, 0.05, CONTEXT_LEN, dtype=torch.float32, device="cuda")
    neg_s = -torch.linspace(1.0, 2.0, CONTEXT_LEN, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        o_pos_only = model(past_values=[pos_s, pos_s * 1.1], forecast_context_len=pad_ctx, truncate_negative=True)
        o_mixed = model(past_values=[pos_s, neg_s], forecast_context_len=pad_ctx, truncate_negative=True)
    audit["mutant_future_corruption"]["truncate_negative_mixed_batch_diff"] = float(
        torch.max(torch.abs(o_pos_only["full_predictions"][0] - o_mixed["full_predictions"][0])).item()
    )

    (OUT_DIR / "tsfm2_leakage_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    np.savez_compressed(OUT_DIR / "tsfm2_predictions.npz", **npz_payload)
    print("\nSaved /content/tsfm_results/tsfm2_leakage_audit.json and tsfm2_predictions.npz", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
