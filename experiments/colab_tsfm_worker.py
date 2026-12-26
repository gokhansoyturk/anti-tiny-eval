"""Colab T4 GPU worker: 7-asset Amazon Chronos-2 & Chronos-3 audit and zero-shot inference.

Runs strictly inside Colab with chronos-forecasting==3.0.0 in float32 precision.
Reads cached OHLCV CSVs from /content/data_cache/ and writes:
  - /content/tsfm_results/tsfm_leakage_audit.json
  - /content/tsfm_results/tsfm_predictions.npz
"""

from __future__ import annotations

import inspect
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

DATA_DIR = Path("/content/data_cache")
OUT_DIR = Path("/content/tsfm_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
TARGET_Q5 = (0.10, 0.25, 0.50, 0.75, 0.90)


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


def _load_pipeline(cls: Any, model_id: str) -> Any:
    """Load Chronos pipeline strictly in fp32 on CUDA with transformers 4/5 compat."""
    sig = inspect.signature(cls.from_pretrained)
    kwargs: dict[str, Any] = {"device_map": "cuda"}
    if "dtype" in sig.parameters:
        kwargs["dtype"] = torch.float32
    elif "torch_dtype" in sig.parameters:
        kwargs["torch_dtype"] = torch.float32
    try:
        return cls.from_pretrained(model_id, **kwargs)
    except TypeError:
        alt = {"device_map": "cuda", "torch_dtype": torch.float32}
        return cls.from_pretrained(model_id, **alt)


def _select_req_quantiles(pipe: Any) -> tuple[list[float], list[int], list[int]]:
    """Select requested quantiles including all available left-tail levels <= 0.05."""
    avail = sorted(set(round(float(q), 6) for q in getattr(pipe, "quantiles", list(np.linspace(0.1, 0.9, 9)))))
    tail_levels = [q for q in avail if q <= 0.0501]
    if 0.05 not in [round(x, 3) for x in tail_levels] and 0.05 in [round(x, 3) for x in avail]:
        tail_levels.append(0.05)
    if not tail_levels:
        tail_levels = [avail[0]]
    req = sorted(set(tail_levels + list(TARGET_Q5)))
    # Ensure exact match with available levels (or fall back directly to TARGET_Q5 + min tail)
    q5_idx = [int(np.argmin(np.abs(np.array(req) - q))) for q in TARGET_Q5]
    tail_idx = [i for i, q in enumerate(req) if q <= 0.0501]
    return req, q5_idx, tail_idx


def _predict_batch_prices(
    pipe: Any,
    batch_tensors: list[torch.Tensor],
    req_quantiles: list[float],
    *,
    cross_learning: bool,
    clean_flags: bool,
    is_c3: bool,
) -> np.ndarray:
    """Return price quantiles of shape (B, len(req_quantiles)) at step HORIZON-1."""
    sig_pq = inspect.signature(pipe.predict_quantiles)
    sig_p = inspect.signature(pipe.predict) if hasattr(pipe, "predict") else sig_pq
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_pq.parameters.values())

    def _accepts(name: str) -> bool:
        return (name in sig_pq.parameters) or (has_var_kw and name in sig_p.parameters)

    kw: dict[str, Any] = {
        "inputs": batch_tensors,
        "prediction_length": HORIZON,
        "quantile_levels": req_quantiles,
    }
    if _accepts("cross_learning"):
        kw["cross_learning"] = bool(cross_learning)
    if is_c3 and clean_flags:
        if _accepts("context_upsampling"):
            kw["context_upsampling"] = False
        if _accepts("symmetric_averaging"):
            kw["symmetric_averaging"] = False
    if _accepts("batch_size"):
        kw["batch_size"] = len(batch_tensors)

    with torch.no_grad():
        q_out, _ = pipe.predict_quantiles(**kw)

    if isinstance(q_out, list):
        arr = np.stack(
            [
                (item.squeeze(0)[-1] if getattr(item, "ndim", 0) == 3 else item[-1])
                .detach()
                .float()
                .cpu()
                .numpy()
                for item in q_out
            ],
            axis=0,
        )
    elif hasattr(q_out, "detach"):
        arr_all = q_out.detach().float().cpu().numpy()
        arr = arr_all[:, -1, :] if arr_all.ndim == 3 else arr_all
    else:
        arr_all = np.asarray(q_out, dtype=np.float64)
        arr = arr_all[:, -1, :] if arr_all.ndim == 3 else arr_all
    return np.asarray(arr, dtype=np.float64)


def _to_log_q5_and_tail(
    q_prices: np.ndarray,
    anchors: np.ndarray,
    req_quantiles: list[float],
    q5_idx: list[int],
    tail_idx: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_log = np.log(np.maximum(q_prices, 1e-8) / np.maximum(anchors[:, None], 1e-8))
    q_log = np.maximum.accumulate(q_log, axis=1)
    q5 = np.maximum.accumulate(q_log[:, q5_idx], axis=1)

    t_levels = np.array([req_quantiles[i] for i in tail_idx], dtype=np.float64)
    t_vals = q_log[:, tail_idx]
    var_05 = t_vals[:, -1]
    if len(t_levels) == 1:
        es_05 = t_vals[:, 0]
    else:
        # Left-tail integral over [0, alpha_max] divided by alpha_max
        # Left edge [0, t_levels[0]] held constant at t_vals[:, 0]
        area = t_levels[0] * t_vals[:, 0]
        for k in range(len(t_levels) - 1):
            dw = t_levels[k + 1] - t_levels[k]
            area = area + 0.5 * dw * (t_vals[:, k] + t_vals[:, k + 1])
        es_05 = area / max(float(t_levels[-1]), 1e-6)
    es_05 = np.minimum(es_05, var_05)
    return q5, var_05, es_05


def _run_model_on_asset(
    pipe: Any,
    closes: np.ndarray,
    origins: np.ndarray,
    *,
    cross_learning: bool,
    clean_flags: bool,
    is_c3: bool,
    batch_size: int = BATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    t0 = time.perf_counter()
    req_q, q5_idx, tail_idx = _select_req_quantiles(pipe)
    n = len(origins)
    all_q5 = np.empty((n, 5), dtype=np.float64)
    all_var = np.empty(n, dtype=np.float64)
    all_es = np.empty(n, dtype=np.float64)
    anchors = closes[origins]

    contexts = [
        torch.tensor(closes[int(pos) + 1 - CONTEXT_LEN : int(pos) + 1], dtype=torch.float32)
        for pos in origins
    ]
    for b in range(0, n, batch_size):
        b_end = min(b + batch_size, n)
        qp = _predict_batch_prices(
            pipe,
            contexts[b:b_end],
            req_q,
            cross_learning=cross_learning,
            clean_flags=clean_flags,
            is_c3=is_c3,
        )
        q5, v05, e05 = _to_log_q5_and_tail(qp, anchors[b:b_end], req_q, q5_idx, tail_idx)
        all_q5[b:b_end] = q5
        all_var[b:b_end] = v05
        all_es[b:b_end] = e05

    return all_q5, all_var, all_es, float(time.perf_counter() - t0)


def main() -> int:
    import chronos
    from chronos import Chronos2Pipeline, Chronos3Pipeline

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Chronos version: {getattr(chronos, '__version__', 'unknown')} | GPU: {gpu_name}", flush=True)

    # Load all 7 asset close series
    asset_data: dict[str, dict[str, Any]] = {}
    npz_payload: dict[str, np.ndarray] = {}
    for tk, fname, drop_wknd in ASSETS:
        dates, closes = _load_closes(DATA_DIR / fname, drop_weekends=drop_wknd)
        sig_all = _causal_ewma_h_vol(closes, horizon=HORIZON)
        end_idx = len(closes) - HORIZON
        origins = np.arange(end_idx - N_EVAL, end_idx, dtype=np.int64)
        y_h = np.log(closes[origins + HORIZON] / closes[origins])
        asset_data[tk] = {"dates": dates, "closes": closes, "origins": origins, "y_h": y_h, "sigma_h": sig_all[origins]}
        safe_k = tk.replace("=", "_").replace("-", "_")
        npz_payload[f"{safe_k}__dates"] = dates[origins]
        npz_payload[f"{safe_k}__y_h"] = y_h
        npz_payload[f"{safe_k}__sigma_h"] = sig_all[origins]
        print(f"  Asset {tk:10s}: {len(closes)} closes | eval={dates[origins[0]]}..{dates[origins[-1]]}", flush=True)

    audit: dict[str, Any] = {
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "chronos_version": getattr(chronos, "__version__", "unknown"),
        "context_len": CONTEXT_LEN,
        "horizon": HORIZON,
        "n_eval": N_EVAL,
        "batch_size": BATCH_SIZE,
        "c3_predict_quantiles_signature": str(inspect.signature(Chronos3Pipeline.predict_quantiles)),
        "c2_predict_quantiles_signature": str(inspect.signature(Chronos2Pipeline.predict_quantiles)),
        "per_asset_batch_leakage": {},
        "mutant_future_corruption": {},
        "runtimes_sec": {},
    }

    # --- Model 1: amazon/chronos-2 ---
    print("\n[1/3] Loading amazon/chronos-2 (fp32)...", flush=True)
    pipe_c2 = _load_pipeline(Chronos2Pipeline, "amazon/chronos-2")
    audit["c2_n_quantiles"] = len(getattr(pipe_c2, "quantiles", []))
    req_c2, q5_i2, t_i2 = _select_req_quantiles(pipe_c2)
    audit["c2_req_quantiles"] = req_c2

    for tk, _, _ in ASSETS:
        ad = asset_data[tk]
        safe_k = tk.replace("=", "_").replace("-", "_")
        closes, origins = ad["closes"], ad["origins"]
        # Batch independence audit on last 64 windows
        tail_o = origins[-64:]
        ctxs = [torch.tensor(closes[int(p) + 1 - CONTEXT_LEN : int(p) + 1], dtype=torch.float32) for p in tail_o]
        anc = closes[tail_o]
        b64 = _predict_batch_prices(pipe_c2, ctxs, req_c2, cross_learning=False, clean_flags=False, is_c3=False)
        b1 = np.vstack([
            _predict_batch_prices(pipe_c2, [c], req_c2, cross_learning=False, clean_flags=False, is_c3=False)
            for c in ctxs
        ])
        l64, _, _ = _to_log_q5_and_tail(b64, anc, req_c2, q5_i2, t_i2)
        l1, _, _ = _to_log_q5_and_tail(b1, anc, req_c2, q5_i2, t_i2)
        audit["per_asset_batch_leakage"].setdefault(tk, {})["c2_safe_log_max_diff"] = float(np.max(np.abs(l64 - l1)))

        q5, v05, e05, dt = _run_model_on_asset(
            pipe_c2, closes, origins, cross_learning=False, clean_flags=False, is_c3=False
        )
        npz_payload[f"{safe_k}__Chronos2_Safe__q5"] = q5
        npz_payload[f"{safe_k}__Chronos2_Safe__var05"] = v05
        npz_payload[f"{safe_k}__Chronos2_Safe__es05"] = e05
        audit["runtimes_sec"][f"{tk}__Chronos2_Safe"] = round(dt, 2)
        print(f"  Chronos2_Safe {tk:10s}: {dt:.2f}s | batch_diff={np.max(np.abs(l64-l1)):.2e}", flush=True)

    # Mutant test on HG=F for Chronos-2
    hg_c = asset_data["HG=F"]["closes"]
    hg_cut = int(asset_data["HG=F"]["origins"][-1])
    hg_mut = hg_c.copy()
    hg_mut[hg_cut + 1 :] *= 1.65
    w_cl = torch.tensor(hg_c[hg_cut + 1 - CONTEXT_LEN : hg_cut + 1], dtype=torch.float32)
    w_mu = torch.tensor(hg_mut[hg_cut + 1 - CONTEXT_LEN : hg_cut + 1], dtype=torch.float32)
    p_cl = _predict_batch_prices(pipe_c2, [w_cl], req_c2, cross_learning=False, clean_flags=False, is_c3=False)
    p_mu = _predict_batch_prices(pipe_c2, [w_mu], req_c2, cross_learning=False, clean_flags=False, is_c3=False)
    audit["mutant_future_corruption"]["c2_safe_hg_max_diff"] = float(np.max(np.abs(p_cl - p_mu)))
    del pipe_c2
    torch.cuda.empty_cache()

    # --- Model 2: amazon/chronos-3-small (BOTH DefaultLeak cross_learning=True AND Safe False!) ---
    print("\n[2/3] Loading amazon/chronos-3-small (fp32)...", flush=True)
    pipe_c3s = _load_pipeline(Chronos3Pipeline, "amazon/chronos-3-small")
    audit["c3_n_quantiles"] = len(getattr(pipe_c3s, "quantiles", []))
    req_c3, q5_i3, t_i3 = _select_req_quantiles(pipe_c3s)
    audit["c3_req_quantiles"] = req_c3

    for tk, _, _ in ASSETS:
        ad = asset_data[tk]
        safe_k = tk.replace("=", "_").replace("-", "_")
        closes, origins = ad["closes"], ad["origins"]
        tail_o = origins[-64:]
        ctxs = [torch.tensor(closes[int(p) + 1 - CONTEXT_LEN : int(p) + 1], dtype=torch.float32) for p in tail_o]
        anc = closes[tail_o]

        # Batch independence: DEFAULT cross_learning=True vs SAFE cross_learning=False
        b64_def = _predict_batch_prices(pipe_c3s, ctxs, req_c3, cross_learning=True, clean_flags=True, is_c3=True)
        b64_safe = _predict_batch_prices(pipe_c3s, ctxs, req_c3, cross_learning=False, clean_flags=True, is_c3=True)
        b1_safe = np.vstack([
            _predict_batch_prices(pipe_c3s, [c], req_c3, cross_learning=False, clean_flags=True, is_c3=True)
            for c in ctxs
        ])
        l64_d, _, _ = _to_log_q5_and_tail(b64_def, anc, req_c3, q5_i3, t_i3)
        l64_s, _, _ = _to_log_q5_and_tail(b64_safe, anc, req_c3, q5_i3, t_i3)
        l1_s, _, _ = _to_log_q5_and_tail(b1_safe, anc, req_c3, q5_i3, t_i3)

        # Direct causal cross-window mutant test: multiply future window[63] by 10x -> check window[0]
        ctxs_xmut = list(ctxs)
        ctxs_xmut[-1] = ctxs_xmut[-1] * 10.0
        b64_safe_xm = _predict_batch_prices(pipe_c3s, ctxs_xmut, req_c3, cross_learning=False, clean_flags=True, is_c3=True)
        b64_def_xm = _predict_batch_prices(pipe_c3s, ctxs_xmut, req_c3, cross_learning=True, clean_flags=True, is_c3=True)
        xmut_safe_diff = float(np.max(np.abs(b64_safe_xm[0] - b64_safe[0])))
        xmut_def_diff = float(np.max(np.abs(b64_def_xm[0] - b64_def[0])))

        def_max_log = float(np.max(np.abs(l64_d - l1_s)))
        def_mean_log = float(np.mean(np.abs(l64_d - l1_s)))
        def_max_price = float(np.max(np.abs(b64_def - b1_safe)))
        safe_max_log = float(np.max(np.abs(l64_s - l1_s)))

        audit["per_asset_batch_leakage"][tk].update(
            {
                "c3s_default_log_max_diff": def_max_log,
                "c3s_default_log_mean_diff": def_mean_log,
                "c3s_default_price_max_diff": def_max_price,
                "c3s_safe_log_max_diff": safe_max_log,
                "c3s_safe_xbatch_mutant_diff": xmut_safe_diff,
                "c3s_default_xbatch_mutant_diff": xmut_def_diff,
            }
        )

        # Full 1,500-day SAFE inference
        q5_s, v05_s, e05_s, dt_s = _run_model_on_asset(
            pipe_c3s, closes, origins, cross_learning=False, clean_flags=True, is_c3=True
        )
        npz_payload[f"{safe_k}__Chronos3_Small_Safe__q5"] = q5_s
        npz_payload[f"{safe_k}__Chronos3_Small_Safe__var05"] = v05_s
        npz_payload[f"{safe_k}__Chronos3_Small_Safe__es05"] = e05_s
        audit["runtimes_sec"][f"{tk}__Chronos3_Small_Safe"] = round(dt_s, 2)

        # Full 1,500-day DEFAULT LEAK (cross_learning=True) inference
        q5_d, v05_d, e05_d, dt_d = _run_model_on_asset(
            pipe_c3s, closes, origins, cross_learning=True, clean_flags=True, is_c3=True
        )
        npz_payload[f"{safe_k}__Chronos3_Small_DefaultLeak__q5"] = q5_d
        npz_payload[f"{safe_k}__Chronos3_Small_DefaultLeak__var05"] = v05_d
        npz_payload[f"{safe_k}__Chronos3_Small_DefaultLeak__es05"] = e05_d
        audit["runtimes_sec"][f"{tk}__Chronos3_Small_DefaultLeak"] = round(dt_d, 2)

        print(
            f"  Chronos3_Small {tk:10s}: safe={dt_s:.2f}s leak={dt_d:.2f}s | "
            f"leak_log={def_max_log:.4f} safe_q5={safe_max_log:.2e} "
            f"xmut_safe={xmut_safe_diff:.2e} xmut_def={xmut_def_diff:.4f}",
            flush=True,
        )
        assert xmut_safe_diff == 0.0, f"Cross-window leak in safe Chronos3 on {tk}: {xmut_safe_diff}"

    p3_cl = _predict_batch_prices(pipe_c3s, [w_cl], req_c3, cross_learning=False, clean_flags=True, is_c3=True)
    p3_mu = _predict_batch_prices(pipe_c3s, [w_mu], req_c3, cross_learning=False, clean_flags=True, is_c3=True)
    audit["mutant_future_corruption"]["c3s_safe_hg_max_diff"] = float(np.max(np.abs(p3_cl - p3_mu)))
    del pipe_c3s
    torch.cuda.empty_cache()

    # --- Model 3: amazon/chronos-3-base (SAFE cross_learning=False) ---
    print("\n[3/3] Loading amazon/chronos-3-base (fp32)...", flush=True)
    pipe_c3b = _load_pipeline(Chronos3Pipeline, "amazon/chronos-3-base")
    req_c3b, q5_i3b, t_i3b = _select_req_quantiles(pipe_c3b)

    for tk, _, _ in ASSETS:
        ad = asset_data[tk]
        safe_k = tk.replace("=", "_").replace("-", "_")
        closes, origins = ad["closes"], ad["origins"]
        q5_b, v05_b, e05_b, dt_b = _run_model_on_asset(
            pipe_c3b, closes, origins, cross_learning=False, clean_flags=True, is_c3=True
        )
        npz_payload[f"{safe_k}__Chronos3_Base_Safe__q5"] = q5_b
        npz_payload[f"{safe_k}__Chronos3_Base_Safe__var05"] = v05_b
        npz_payload[f"{safe_k}__Chronos3_Base_Safe__es05"] = e05_b
        audit["runtimes_sec"][f"{tk}__Chronos3_Base_Safe"] = round(dt_b, 2)
        print(f"  Chronos3_Base_Safe {tk:10s}: {dt_b:.2f}s", flush=True)

    del pipe_c3b
    torch.cuda.empty_cache()

    (OUT_DIR / "tsfm_leakage_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    np.savez_compressed(OUT_DIR / "tsfm_predictions.npz", **npz_payload)
    print("\nSaved /content/tsfm_results/tsfm_leakage_audit.json and tsfm_predictions.npz", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
