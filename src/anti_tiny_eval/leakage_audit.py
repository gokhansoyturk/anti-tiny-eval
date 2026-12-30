"""Automated causal invariance checks: mutant future-corruption and batch independence."""

from __future__ import annotations

import math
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

    Perturbs strictly observations ``> cutoff_idx`` using a positive affine
    transformation and measures max/mean absolute prediction discrepancy over
    ``0..cutoff_idx``.

    Parameters
    ----------
    predict_fn:
        Callable mapping an input array or DataFrame/Series to a 1D prediction array.
    series_or_df:
        Chronologically ordered ``np.ndarray``, pandas ``DataFrame``, or ``Series``.
    cutoff_idx:
        Last index whose prediction must remain invariant to edits strictly after it.
    atol:
        Maximum allowed absolute discrepancy for passing.
    scale_mult:
        Multiplicative perturbation factor applied to future values.
    shift:
        Additive shift applied to future values.

    Returns
    -------
    dict[str, Any]
        Dictionary with keys ``passed``, ``max_abs_diff``, ``mean_abs_diff``,
        ``cutoff_idx``, and ``atol``.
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

    Parameters
    ----------
    batch_predict_fn:
        Callable accepting a list of input windows and returning stacked predictions.
    windows:
        Sequence of evaluation windows to test together vs. individually.
    atol:
        Maximum allowed absolute discrepancy for passing.

    Returns
    -------
    dict[str, Any]
        Dictionary with keys ``passed``, ``max_abs_diff``, ``mean_abs_diff``,
        ``n_windows``, and ``atol``.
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

    Parameters
    ----------
    predict_fn:
        Callable mapping an input array or DataFrame/Series to a 1D prediction array.
    series_or_df:
        Chronologically ordered ``np.ndarray``, pandas ``DataFrame``, or ``Series``.
    cutoff_idx:
        Last index whose prediction must remain invariant to edits strictly after it.
    atol:
        Maximum allowed absolute discrepancy for passing.
    seed:
        Random seed governing the permutation of future returns/entries.

    Returns
    -------
    dict[str, Any]
        Dictionary with keys ``passed``, ``max_abs_diff``, ``mean_abs_diff``,
        ``cutoff_idx``, and ``atol``.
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

    Parameters
    ----------
    batch_predict_fn:
        Callable accepting a list of windows and returning per-window predictions
        indexed along axis 0.
    windows:
        Sequence of evaluation windows forming a fixed-size batch.
    perturb_indices:
        Indices (negative indices allowed) to scale by ``scale_mult`` one at a time.
    target_index:
        Index whose prediction is monitored for cross-window contamination.
    scale_mult:
        Multiplicative perturbation factor applied to each perturbed window.
    atol:
        Maximum allowed absolute discrepancy on ``target_index`` for passing.

    Returns
    -------
    dict[str, Any]
        Dictionary with keys ``passed``, ``max_abs_diff``, ``per_index_diffs``,
        ``n_windows``, ``target_index``, and ``atol``.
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


def black_box_batch_hinge_test(
    y: np.ndarray,
    yhat: np.ndarray,
    sigma: np.ndarray,
    horizon: int = 5,
    candidate_batches: Sequence[int] = (16, 32, 64, 128, 256),
    n_perm: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    r"""Tier-0 prediction-only forensic screen for contiguous cross-window batch leakage.

    Operates strictly on ``(y, yhat, sigma)`` without model access. Projects the
    zero-benchmark-centered normalized error
    $d_t = (|y_t - \hat{y}_t| - |y_t|) / \sigma_t$ inside each candidate
    batch block of length $B$ onto:

    - $g_1(j) = j / (B - 1)$ (nuisance linear staleness / drift), and
    - $g_2(j) = \max(0, j - (B - 1 - H)) / H$ (local final-$H$ boundary cliff).

    Orthogonality to $g_1$ suppresses false positives from periodic causal
    walk-forward retraining staleness. Significance across candidate $B$
    values is calibrated by a fold-wise cyclic-shift permutation max-$T$
    test. This is a sufficient forensic screen for contiguous chronological
    batching, **not** a necessary proof of causality (shuffled or stride-1
    sliding batches erase periodicity and require white-box P1).

    Parameters
    ----------
    y:
        1D array of realized returns.
    yhat:
        1D array of predicted returns aligned with ``y``.
    sigma:
        1D array of strictly positive volatility estimates aligned with ``y``.
    horizon:
        Forecast horizon ``H`` defining the boundary-cliff width.
    candidate_batches:
        Candidate contiguous batch sizes ``B`` to scan (entries requiring
        ``B < 2*H + 2`` or fewer than 4 complete folds are skipped).
    n_perm:
        Number of cyclic-shift permutations for max-$T$ calibration.
    alpha:
        Significance level for flagging leakage.
    seed:
        Random seed for permutation sampling.

    Returns
    -------
    dict[str, Any]
        Dictionary with keys ``flagged_leak``, ``detected_batch_size``,
        ``max_t_stat``, ``p_value``, ``hinge_cliff_z``, ``per_batch_t``,
        ``alpha``, and ``n_perm``.
    """
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    yh_arr = np.asarray(yhat, dtype=np.float64).reshape(-1)
    sc_arr = np.asarray(sigma, dtype=np.float64).reshape(-1)
    mask = np.isfinite(y_arr) & np.isfinite(yh_arr) & np.isfinite(sc_arr) & (sc_arr > 0.0)
    yf = y_arr[mask]
    pf = yh_arr[mask]
    sf = np.maximum(sc_arr[mask], 1e-6)
    d = (np.abs(yf - pf) - np.abs(yf)) / sf

    h = max(int(horizon), 1)
    n = len(d)
    valid_bs = [
        int(b)
        for b in candidate_batches
        if int(b) >= 2 * h + 2 and (n // int(b)) >= 4
    ]
    if not valid_bs:
        return {
            "flagged_leak": False,
            "detected_batch_size": 0,
            "max_t_stat": 0.0,
            "p_value": 1.0,
            "hinge_cliff_z": 0.0,
            "per_batch_t": {},
            "alpha": float(alpha),
            "n_perm": int(n_perm),
        }

    t_obs: dict[int, float] = {}
    hinge_slopes: dict[int, float] = {}
    shifted_gammas_map: dict[int, np.ndarray] = {}

    for b in valid_bs:
        n_folds = n // b
        blocks = d[: n_folds * b].reshape(n_folds, b)
        j = np.arange(b, dtype=np.float64)
        g1 = j / float(b - 1)
        g2 = np.maximum(0.0, j - float(b - 1 - h)) / float(h)
        x_mat = np.column_stack((np.ones(b, dtype=np.float64), g1, g2))
        proj = np.linalg.pinv(x_mat)
        c2 = proj[2]  # shape (B,)

        gamma2 = blocks @ c2
        mean_g2 = float(np.mean(gamma2))
        sd_g2 = float(np.std(gamma2, ddof=1)) if n_folds > 1 else 0.0
        t_val = (mean_g2 / (sd_g2 / math.sqrt(n_folds))) if sd_g2 > 1e-12 else 0.0
        t_obs[b] = float(t_val)
        hinge_slopes[b] = mean_g2

        # Precompute cyclic-shifted hinge estimates for fast exact max-T permutation
        c_shifts = np.vstack([np.roll(c2, s) for s in range(b)])  # (B, B)
        shifted_gammas_map[b] = blocks @ c_shifts.T  # (F_B, B)

    best_b = max(valid_bs, key=lambda bb: t_obs[bb])
    t_max_obs = float(t_obs[best_b])
    best_hinge = float(hinge_slopes[best_b])

    perms = max(int(n_perm), 1)
    rng = np.random.default_rng(seed)
    t_max_perm = np.full(perms, -np.inf, dtype=np.float64)
    for b in valid_bs:
        all_g = shifted_gammas_map[b]
        n_folds = all_g.shape[0]
        shifts = rng.integers(0, b, size=(perms, n_folds))
        g_perm = all_g[np.arange(n_folds)[None, :], shifts]  # (perms, F_B)
        mu_p = np.mean(g_perm, axis=1)
        sd_p = np.std(g_perm, axis=1, ddof=1) if n_folds > 1 else np.zeros(perms)
        se_p = sd_p / math.sqrt(n_folds)
        t_p = np.where(se_p > 1e-12, mu_p / np.maximum(se_p, 1e-12), 0.0)
        t_max_perm = np.maximum(t_max_perm, t_p)

    p_val = float((1 + int(np.sum(t_max_perm >= t_max_obs))) / (perms + 1))
    flagged = bool(p_val <= float(alpha) and t_max_obs > 0.0 and best_hinge > 0.0)
    return {
        "flagged_leak": flagged,
        "detected_batch_size": int(best_b),
        "max_t_stat": t_max_obs,
        "p_value": p_val,
        "hinge_cliff_z": best_hinge,
        "per_batch_t": {int(b): float(t_obs[b]) for b in valid_bs},
        "alpha": float(alpha),
        "n_perm": perms,
    }
