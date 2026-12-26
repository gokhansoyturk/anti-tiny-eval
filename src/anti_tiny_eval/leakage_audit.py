"""Automated causal invariance checks: mutant future-corruption and batch independence."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np


def _corrupt_future(
    series_or_df: Any,
    cutoff_idx: int,
    scale_mult: float = 1.65,
    shift: float = 0.10,
) -> Any:
    """Create a deep copy with strictly ``index > cutoff_idx`` perturbed."""
    cut = int(cutoff_idx)
    if isinstance(series_or_df, np.ndarray):
        mut = series_or_df.copy().astype(np.float64, copy=False)
        if mut.ndim == 1:
            if cut + 1 < len(mut):
                mut[cut + 1 :] = mut[cut + 1 :] * scale_mult + shift
        else:
            if cut + 1 < mut.shape[0]:
                mut[cut + 1 :, ...] = mut[cut + 1 :, ...] * scale_mult + shift
        return mut

    # Support pandas DataFrame / Series without making pandas a hard dependency
    if hasattr(series_or_df, "copy") and hasattr(series_or_df, "iloc"):
        mut = series_or_df.copy()
        n = len(mut)
        if cut + 1 < n:
            if hasattr(mut, "select_dtypes"):
                num_cols = mut.select_dtypes(include=[np.number]).columns
                for col in num_cols:
                    idx_col = mut.columns.get_loc(col)
                    mut.iloc[cut + 1 :, idx_col] = mut.iloc[cut + 1 :, idx_col] * scale_mult + shift
            else:
                mut.iloc[cut + 1 :] = mut.iloc[cut + 1 :] * scale_mult + shift
        return mut

    raise TypeError(f"Unsupported input type for mutant corruption: {type(series_or_df)}")


def mutant_future_corruption_test(
    predict_fn: Callable[[Any], np.ndarray],
    series_or_df: Any,
    cutoff_idx: int,
    atol: float = 1e-6,
    scale_mult: float = 1.65,
    shift: float = 0.10,
) -> dict[str, Any]:
    """Verify predictions at indices ``<= cutoff_idx`` are invariant to future edits.

    Perturbs strictly observations ``> cutoff_idx`` and measures max/mean absolute
    prediction discrepancy over ``0..cutoff_idx``.
    """
    cut = int(cutoff_idx)
    clean_pred = np.asarray(predict_fn(series_or_df), dtype=np.float64).reshape(-1)
    mutated = _corrupt_future(series_or_df, cut, scale_mult=scale_mult, shift=shift)
    mut_pred = np.asarray(predict_fn(mutated), dtype=np.float64).reshape(-1)

    end = min(cut + 1, len(clean_pred), len(mut_pred))
    if end <= 0:
        return {
            "passed": True,
            "max_abs_diff": 0.0,
            "mean_abs_diff": 0.0,
            "cutoff_idx": cut,
            "atol": float(atol),
        }

    diff = np.abs(clean_pred[:end] - mut_pred[:end])
    max_diff = float(np.nanmax(diff))
    mean_diff = float(np.nanmean(diff))
    return {
        "passed": bool(np.isfinite(max_diff) and max_diff <= float(atol)),
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "cutoff_idx": cut,
        "atol": float(atol),
    }


def batch_independence_test(
    batch_predict_fn: Callable[[list[Any]], np.ndarray],
    windows: Sequence[Any],
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Verify batched inference equals ``batch_size=1`` inference per window.

    Detects cross-sample batch leakage (e.g., ``cross_learning=True`` in foundation
    time-series models or batch-level normalization across evaluation dates).
    """
    win_list = list(windows)
    if len(win_list) == 0:
        return {
            "passed": True,
            "max_abs_diff": 0.0,
            "mean_abs_diff": 0.0,
            "n_windows": 0,
            "atol": float(atol),
        }

    batched_out = np.asarray(batch_predict_fn(win_list), dtype=np.float64)
    singles = [np.asarray(batch_predict_fn([w]), dtype=np.float64) for w in win_list]
    single_out = np.concatenate(singles, axis=0)

    if batched_out.shape != single_out.shape:
        batched_out = batched_out.reshape(-1)
        single_out = single_out.reshape(-1)

    diff = np.abs(batched_out - single_out)
    max_diff = float(np.nanmax(diff))
    mean_diff = float(np.nanmean(diff))
    return {
        "passed": bool(np.isfinite(max_diff) and max_diff <= float(atol)),
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "n_windows": len(win_list),
        "atol": float(atol),
    }


def _corrupt_future_non_monotonic(
    series_or_df: Any,
    cutoff_idx: int,
    seed: int = 42,
) -> Any:
    """Apply a non-monotonic future perturbation strictly at ``index > cutoff_idx``.

    For strictly positive price-like columns/arrays, inverts and shuffles future
    log-returns while reconstructing strictly positive prices anchored at
    ``cutoff_idx``. For signed numeric series/arrays (e.g., returns), negates
    and permutes future entries. Rows ``<= cutoff_idx`` remain bit-for-bit exact.
    """
    cut = int(cutoff_idx)
    rng = np.random.default_rng(seed)

    def _mutate_1d(arr: np.ndarray, perm: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
        out = arr.copy().astype(np.float64, copy=False)
        n = len(out)
        if cut + 1 >= n:
            return out, perm
        fut = out[cut + 1 :]
        finite = np.isfinite(fut)
        if not np.any(finite):
            return out, perm
        if perm is None:
            perm = rng.permutation(len(fut))
        # Treat strictly positive series with small-to-large variation as price levels
        base_ok = (0 <= cut < n) and np.isfinite(out[cut]) and (out[cut] > 0.0)
        if base_ok and bool(np.all(fut[finite] > 0.0)):
            path = np.concatenate(([out[cut]], fut))
            with np.errstate(divide="ignore", invalid="ignore"):
                log_r = np.diff(np.log(np.maximum(path, 1e-12)))
            inv_r = -log_r
            if len(inv_r) == len(perm):
                inv_r = inv_r[perm]
            inv_r = np.where(np.isfinite(inv_r), inv_r, 0.0)
            out[cut + 1 :] = out[cut] * np.exp(np.cumsum(inv_r))
        else:
            out[cut + 1 :] = -fut[perm]
        return out, perm

    if isinstance(series_or_df, np.ndarray):
        mut = series_or_df.copy().astype(np.float64, copy=False)
        if mut.ndim == 1:
            mut, _ = _mutate_1d(mut, None)
        else:
            perm = None
            for col in range(mut.shape[1]):
                mut[:, col], perm = _mutate_1d(mut[:, col], perm)
        return mut

    if hasattr(series_or_df, "copy") and hasattr(series_or_df, "iloc"):
        mut = series_or_df.copy()
        n = len(mut)
        if cut + 1 < n:
            perm = rng.permutation(n - (cut + 1))
            if hasattr(mut, "select_dtypes"):
                num_cols = mut.select_dtypes(include=[np.number]).columns
                for col in num_cols:
                    idx_col = mut.columns.get_loc(col)
                    vals = mut.iloc[:, idx_col].to_numpy(dtype=np.float64, copy=True)
                    mut_vals, _ = _mutate_1d(vals, perm)
                    mut.iloc[:, idx_col] = mut_vals
            else:
                vals = mut.to_numpy(dtype=np.float64, copy=True)
                mut_vals, _ = _mutate_1d(vals, perm)
                mut.iloc[:] = mut_vals
        return mut

    raise TypeError(f"Unsupported input type for non-monotonic mutant: {type(series_or_df)}")


def non_monotonic_future_corruption_test(
    predict_fn: Callable[[Any], np.ndarray],
    series_or_df: Any,
    cutoff_idx: int,
    atol: float = 1e-6,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify predictions at ``<= cutoff_idx`` are invariant to sign/rank-breaking future edits.

    Unlike strictly monotonic positive affine shifts, inverting and shuffling
    future log-returns breaks rank-only and sign-only lookahead channels.
    """
    cut = int(cutoff_idx)
    clean_pred = np.asarray(predict_fn(series_or_df), dtype=np.float64).reshape(-1)
    mutated = _corrupt_future_non_monotonic(series_or_df, cut, seed=seed)
    mut_pred = np.asarray(predict_fn(mutated), dtype=np.float64).reshape(-1)

    end = min(cut + 1, len(clean_pred), len(mut_pred))
    if end <= 0:
        return {
            "passed": True,
            "max_abs_diff": 0.0,
            "mean_abs_diff": 0.0,
            "cutoff_idx": cut,
            "atol": float(atol),
        }

    diff = np.abs(clean_pred[:end] - mut_pred[:end])
    max_diff = float(np.nanmax(diff))
    mean_diff = float(np.nanmean(diff))
    return {
        "passed": bool(np.isfinite(max_diff) and max_diff <= float(atol)),
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "cutoff_idx": cut,
        "atol": float(atol),
    }


def cross_window_perturbation_test(
    batch_predict_fn: Callable[[list[Any]], np.ndarray],
    windows: Sequence[Any],
    perturb_indices: Sequence[int] = (1, -1),
    target_index: int = 0,
    scale_mult: float = 10.0,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Detect local and global cross-window batch coupling via targeted perturbations.

    Perturbs each index in ``perturb_indices`` (by default both adjacent ``W_1``
    and distant ``W_{B-1}``) inside a fixed-shape batch and measures the induced
    change on ``target_index`` (default ``W_0``). Unlike naive ``batch=1 vs N``,
    this isolates true cross-window coupling from cuDNN fp32 reduction noise.
    """
    win_list = list(windows)
    n_win = len(win_list)
    if n_win < 2:
        return {
            "passed": True,
            "max_abs_diff": 0.0,
            "per_index_diffs": {},
            "n_windows": n_win,
            "target_index": int(target_index),
            "atol": float(atol),
        }

    tgt = int(target_index) % n_win
    clean_batch = np.asarray(batch_predict_fn(win_list), dtype=np.float64)
    clean_tgt = clean_batch[tgt]

    per_idx_diffs: dict[int, float] = {}
    seen: set[int] = set()
    for raw_idx in perturb_indices:
        idx = int(raw_idx) % n_win
        if idx == tgt or idx in seen:
            continue
        seen.add(idx)
        mut_list = list(win_list)
        w = win_list[idx]
        if isinstance(w, np.ndarray):
            mut_list[idx] = w.astype(np.float64, copy=True) * float(scale_mult)
        elif hasattr(w, "copy") and hasattr(w, "select_dtypes"):
            wm = w.copy()
            num_cols = wm.select_dtypes(include=[np.number]).columns
            for col in num_cols:
                wm[col] = wm[col] * float(scale_mult)
            mut_list[idx] = wm
        else:
            mut_list[idx] = w * float(scale_mult)
        mut_batch = np.asarray(batch_predict_fn(mut_list), dtype=np.float64)
        diff_val = float(np.nanmax(np.abs(clean_tgt - mut_batch[tgt])))
        per_idx_diffs[idx] = diff_val

    max_diff = max(per_idx_diffs.values(), default=0.0)
    return {
        "passed": bool(np.isfinite(max_diff) and max_diff <= float(atol)),
        "max_abs_diff": float(max_diff),
        "per_index_diffs": per_idx_diffs,
        "n_windows": n_win,
        "target_index": tgt,
        "atol": float(atol),
    }
