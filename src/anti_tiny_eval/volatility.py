"""Causal volatility estimators and dimensionless return standardization."""

from __future__ import annotations

import math

import numpy as np


def causal_ewma_horizon_vol(
    daily_returns: np.ndarray,
    horizon: int = 5,
    decay: float = 0.94,
    min_init: int = 20,
    floor: float = 1e-4,
) -> np.ndarray:
    """Estimate strictly causal EWMA horizon volatility using only returns ``<= t``.

    Parameters
    ----------
    daily_returns:
        1D array of daily (1-step) returns ordered chronologically.
    horizon:
        Forecast horizon ``H`` in steps; daily volatility is scaled by ``sqrt(H)``.
    decay:
        EWMA decay factor ``lambda in (0, 1)``.
    min_init:
        Minimum number of initial observations used to seed the EWMA variance.
    floor:
        Lower bound applied to returned volatility values.

    Returns
    -------
    np.ndarray
        1D array of strictly positive causal horizon volatility estimates with
        the same length as ``daily_returns``.
    """
    r = np.asarray(daily_returns, dtype=np.float64).reshape(-1)
    n = len(r)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    h_scale = math.sqrt(max(int(horizon), 1))
    lam = float(np.clip(decay, 1e-6, 1.0 - 1e-6))
    init_n = max(2, min(int(min_init), n))
    fl = max(float(floor), 1e-12)

    out = np.empty(n, dtype=np.float64)
    seen_vals: list[float] = []
    var_t: float | None = None

    for t in range(n):
        val = r[t]
        is_fin = bool(np.isfinite(val))
        if t < init_n:
            if is_fin:
                seen_vals.append(float(val))
            if len(seen_vals) >= 2:
                arr = np.asarray(seen_vals, dtype=np.float64)
                cur_var = float(np.var(arr, ddof=1))
            elif len(seen_vals) == 1:
                cur_var = float(seen_vals[0] ** 2)
            else:
                cur_var = 0.0
            out[t] = max(math.sqrt(max(cur_var, 0.0)) * h_scale, fl)
            if t == init_n - 1:
                var_t = max(cur_var, 0.0)
        else:
            assert var_t is not None
            if is_fin:
                var_t = lam * var_t + (1.0 - lam) * float(val * val)
            out[t] = max(math.sqrt(max(var_t, 0.0)) * h_scale, fl)

    return out


def causal_settled_horizon_vol(
    horizon_returns: np.ndarray,
    horizon: int = 5,
    decay: float = 0.94,
    min_init: int = 20,
    floor: float = 1e-4,
) -> np.ndarray:
    """Estimate causal EWMA volatility from settled horizon returns ``s <= t - horizon``.

    Guarantees that at origin ``t`` no overlapping or unsettled return ``s > t - H``
    enters the volatility denominator.

    Parameters
    ----------
    horizon_returns:
        1D array of ``H``-step returns ordered chronologically.
    horizon:
        Forecast horizon ``H`` used as the causal settlement lag.
    decay:
        EWMA decay factor ``lambda in (0, 1)``.
    min_init:
        Minimum number of initial observations used to seed the EWMA variance.
    floor:
        Lower bound applied to returned volatility values (also used for the
        first ``horizon`` entries before any return has settled).

    Returns
    -------
    np.ndarray
        1D array of lagged causal volatility estimates with the same length as
        ``horizon_returns``.
    """
    rh = np.asarray(horizon_returns, dtype=np.float64).reshape(-1)
    n = len(rh)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    h = max(int(horizon), 1)
    fl = max(float(floor), 1e-12)
    base_vol = causal_ewma_horizon_vol(
        rh,
        horizon=1,
        decay=decay,
        min_init=min_init,
        floor=fl,
    )
    out = np.full(n, fl, dtype=np.float64)
    if h < n:
        out[h:] = base_vol[: n - h]
    return out


def standardize_by_vol(
    y: np.ndarray,
    yhat: np.ndarray,
    sigma: np.ndarray,
    floor: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw realized and predicted returns into dimensionless ``sigma`` units.

    Parameters
    ----------
    y:
        Realized return array.
    yhat:
        Predicted return array broadcast-compatible with ``y``.
    sigma:
        Positive volatility scale array broadcast-compatible with ``y``.
    floor:
        Lower bound applied to ``sigma`` to avoid division by zero.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Tuple ``(z_y, z_yhat)`` equal to ``(y / max(sigma, floor), yhat / max(sigma, floor))``.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    yh_arr = np.asarray(yhat, dtype=np.float64)
    sc = np.maximum(np.asarray(sigma, dtype=np.float64), max(float(floor), 1e-12))
    return y_arr / sc, yh_arr / sc
