"""Multi-offset post-cost utility, DSR, CSCV PBO, and regime stability metrics."""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np
from scipy import stats


def certainty_equivalent_return_bps(
    port_returns: np.ndarray,
    annualisation: float,
    gamma: float = 3.0,
) -> float:
    r"""Annualized Certainty Equivalent Return in bps ($E[r] - \tfrac{1}{2}\gamma\,\mathrm{Var}(r)$).

    Parameters
    ----------
    port_returns:
        1D array of periodic strategy returns (non-finite entries are ignored).
    annualisation:
        Number of return periods per year (e.g., ``252 / horizon``).
    gamma:
        Risk-aversion coefficient (default ``3.0``).

    Returns
    -------
    float
        Annualized certainty equivalent return in basis points. Returns ``0.0``
        when fewer than 2 finite returns are available.
    """
    pr = np.asarray(port_returns, dtype=np.float64).reshape(-1)
    pr = pr[np.isfinite(pr)]
    if len(pr) < 2:
        return 0.0
    ann = float(annualisation)
    period_var = max(float(np.var(pr, ddof=1)), 0.0)
    ann_mean = float(np.mean(pr) * ann)
    ann_var = float(period_var * ann)
    return float((ann_mean - 0.5 * float(gamma) * ann_var) * 10000.0)


def _offset_stats(port_ret: np.ndarray, ann_blocks: float) -> dict[str, float]:
    n = len(port_ret)
    if n < 2:
        return {
            "n_trades": float(n),
            "sharpe": 0.0,
            "profit_factor": 1.0,
            "max_drawdown": 0.0,
            "cum_return": 0.0,
            "cer_bps": 0.0,
        }
    mu = float(np.mean(port_ret))
    sd = float(np.std(port_ret, ddof=1))
    sharpe = (mu / sd) * math.sqrt(ann_blocks) if sd > 1e-12 else 0.0

    wins = float(np.sum(port_ret[port_ret > 0.0]))
    losses = float(np.abs(np.sum(port_ret[port_ret < 0.0])))
    if losses > 1e-12:
        pf = wins / losses
    elif wins > 1e-12:
        pf = 10.0
    else:
        pf = 1.0

    eq = np.cumprod(np.maximum(1.0 + port_ret, 1e-6))
    peaks = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
    dd = eq / np.maximum(peaks, 1e-12) - 1.0
    mdd = float(np.min(dd))
    cum_ret = float(eq[-1] - 1.0)
    cer = certainty_equivalent_return_bps(port_ret, annualisation=ann_blocks, gamma=3.0)
    return {
        "n_trades": float(n),
        "sharpe": float(sharpe),
        "profit_factor": float(pf),
        "max_drawdown": float(mdd),
        "cum_return": float(cum_ret),
        "cer_bps": float(cer),
    }


def multi_offset_strategy_metrics(
    y: np.ndarray,
    yhat: np.ndarray,
    sigma: np.ndarray,
    horizon: int = 5,
    cost_bps: float = 4.0,
    annualisation_days: float = 252.0,
    sizing: str = "vol_clipped",
) -> dict[str, Any]:
    """Evaluate all ``H`` non-overlapping phase-shifted schedules ``offset = 0..H-1``.

    Returns per-offset diagnostics plus ``mean``, ``min``, ``max``, and ``std``
    across offsets using horizon-matched annualization ``sqrt(252 / H)``.

    Parameters
    ----------
    y:
        1D array of realized ``H``-step returns.
    yhat:
        1D array of predicted returns aligned with ``y``.
    sigma:
        1D array of positive causal volatility estimates (floored at ``1e-4``).
    horizon:
        Forecast horizon ``H`` determining the ``H`` non-overlapping schedules.
    cost_bps:
        One-way transaction cost in basis points per unit turnover ``|dw_t|``.
    annualisation_days:
        Trading days per year (e.g., ``252.0`` for equities/commodities, ``365.0``
        for crypto).
    sizing:
        Position sizing rule: ``"vol_clipped"`` (``clip(yhat / sigma, -1, 1)``)
        or ``"sign"`` (``sign(yhat)``).

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``horizon``, ``cost_bps``, ``annualisation_blocks``,
        ``mean_net_sharpe``, ``min_offset_net_sharpe``, ``max_offset_net_sharpe``,
        ``std_offset_net_sharpe``, ``offset0_net_sharpe``, ``mean_profit_factor``,
        ``mean_max_drawdown``, ``mean_cum_return``, ``mean_cer_bps``,
        ``per_offset`` (list of per-offset stat dicts), and ``offset_returns``
        (list of per-offset return arrays).

    Raises
    ------
    ValueError
        If ``sizing`` is not ``"vol_clipped"`` or ``"sign"``.
    """
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    yh_arr = np.asarray(yhat, dtype=np.float64).reshape(-1)
    sc_arr = np.maximum(np.asarray(sigma, dtype=np.float64).reshape(-1), 1e-4)
    h = max(int(horizon), 1)
    ann_blocks = float(annualisation_days) / float(h)
    cost_rate = float(cost_bps) / 10000.0

    per_offset: list[dict[str, float]] = []
    offset_returns: list[np.ndarray] = []

    for offset in range(h):
        ys = y_arr[offset::h]
        ps = yh_arr[offset::h]
        ss = sc_arr[offset::h]
        mask = np.isfinite(ys) & np.isfinite(ps) & np.isfinite(ss)
        ys = ys[mask]
        ps = ps[mask]
        ss = ss[mask]
        if len(ys) == 0:
            per_offset.append(_offset_stats(np.empty(0), ann_blocks))
            offset_returns.append(np.empty(0))
            continue

        if sizing == "sign":
            w = np.sign(ps)
        elif sizing == "vol_clipped":
            w = np.clip(ps / ss, -1.0, 1.0)
        else:
            raise ValueError(f"Unsupported sizing mode: {sizing}")

        dw = np.abs(np.diff(w, prepend=0.0))
        port_ret = w * ys - cost_rate * dw
        offset_returns.append(port_ret)
        st = _offset_stats(port_ret, ann_blocks)
        st["offset"] = float(offset)
        per_offset.append(st)

    sharpes = np.array([d["sharpe"] for d in per_offset], dtype=np.float64)
    pfs = np.array([d["profit_factor"] for d in per_offset], dtype=np.float64)
    mdds = np.array([d["max_drawdown"] for d in per_offset], dtype=np.float64)
    cers = np.array([d["cer_bps"] for d in per_offset], dtype=np.float64)
    cums = np.array([d["cum_return"] for d in per_offset], dtype=np.float64)

    return {
        "horizon": h,
        "cost_bps": float(cost_bps),
        "annualisation_blocks": ann_blocks,
        "mean_net_sharpe": float(np.mean(sharpes)),
        "min_offset_net_sharpe": float(np.min(sharpes)),
        "max_offset_net_sharpe": float(np.max(sharpes)),
        "std_offset_net_sharpe": float(np.std(sharpes)),
        "offset0_net_sharpe": float(sharpes[0]),
        "mean_profit_factor": float(np.mean(pfs)),
        "mean_max_drawdown": float(np.mean(mdds)),
        "mean_cum_return": float(np.mean(cums)),
        "mean_cer_bps": float(np.mean(cers)),
        "per_offset": per_offset,
        "offset_returns": offset_returns,
    }


def deflated_sharpe_ratio(
    sr_obs: float,
    returns: np.ndarray,
    n_trials: int,
    annualisation: float,
    effective_n: int,
) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio.

    Uses Pearson (non-excess) kurtosis and null expected maximum Sharpe variance
    ``1 / effective_n``.

    Parameters
    ----------
    sr_obs:
        Observed annualized Sharpe ratio of the selected strategy.
    returns:
        1D array of periodic strategy returns (used for skewness and kurtosis).
    n_trials:
        Total number of independent trials/configurations searched.
    annualisation:
        Number of return periods per year used to convert ``sr_obs`` to a
        per-period Sharpe ratio.
    effective_n:
        Effective sample size (clamped at ``>= 4``).

    Returns
    -------
    float
        Deflated Sharpe Ratio probability in ``[0, 1]``. Returns ``0.5`` when
        ``n_trials <= 1``, fewer than 4 finite returns exist, or return std is
        near zero.
    """
    r = np.asarray(returns, dtype=np.float64).reshape(-1)
    r = r[np.isfinite(r)]
    n_eff = max(int(effective_n), 4)
    if n_trials <= 1 or len(r) < 4 or float(np.std(r)) < 1e-12:
        return 0.5
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))
    sr_per = float(sr_obs) / math.sqrt(max(float(annualisation), 1.0))
    euler_gamma = 0.5772156649
    sr_zero = math.sqrt(1.0 / max(n_eff, 2)) * (
        (1.0 - euler_gamma) * stats.norm.ppf(1.0 - 1.0 / n_trials)
        + euler_gamma * stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    )
    denom_sq = max(1.0 - skew * sr_per + ((kurt - 1.0) / 4.0) * (sr_per ** 2), 1e-6)
    z = (sr_per - sr_zero) * math.sqrt(n_eff - 1.0) / math.sqrt(denom_sq)
    return float(stats.norm.cdf(z))


def cscv_pbo(returns_matrix: np.ndarray, n_blocks: int = 8) -> float:
    """Bailey et al. (2017) CSCV Probability of Backtest Overfitting.

    Parameters
    ----------
    returns_matrix:
        2D array of shape ``(n_periods, n_models)`` containing periodic net
        returns on a homogeneous model/configuration grid.
    n_blocks:
        Even number of chronological blocks (minimum ``4``) used for
        combinatorially symmetric cross-validation.

    Returns
    -------
    float
        Fraction of splits in which the in-sample best configuration ranks
        strictly below the out-of-sample median (``[0, 1]``). Returns ``nan``
        if input dimensions or ``n_blocks`` are insufficient.
    """
    mat_in = np.asarray(returns_matrix, dtype=np.float64)
    if mat_in.ndim != 2:
        return float("nan")
    t_len, n_models = mat_in.shape
    if n_blocks < 4 or (n_blocks % 2) != 0 or t_len < n_blocks * 4 or n_models < 3:
        return float("nan")
    trim = (t_len // n_blocks) * n_blocks
    mat = mat_in[:trim]
    blocks = np.array_split(mat, n_blocks, axis=0)
    half = n_blocks // 2
    under_median = 0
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
            under_median += 1
        total += 1
    return float(under_median / max(total, 1))


def two_half_ic_consistency(y: np.ndarray, yhat: np.ndarray) -> dict[str, float | bool]:
    """Split sample chronologically into two halves and verify positive Spearman IC in both.

    Parameters
    ----------
    y:
        1D array of realized returns.
    yhat:
        1D array of predicted returns aligned with ``y``.

    Returns
    -------
    dict[str, float | bool]
        Dictionary with keys ``h1_ic``, ``h2_ic``, ``both_positive``, and
        ``min_half_ic``.
    """
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    yh_arr = np.asarray(yhat, dtype=np.float64).reshape(-1)
    mask = np.isfinite(y_arr) & np.isfinite(yh_arr)
    yf = y_arr[mask]
    pf = yh_arr[mask]
    n = len(yf)
    if n < 10:
        return {"h1_ic": 0.0, "h2_ic": 0.0, "both_positive": False, "min_half_ic": 0.0}
    mid = n // 2

    def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
        if float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
            return 0.0
        res = stats.spearmanr(a, b)
        val = float(res.statistic)
        return val if math.isfinite(val) else 0.0

    h1 = _safe_spearman(pf[:mid], yf[:mid])
    h2 = _safe_spearman(pf[mid:], yf[mid:])
    return {
        "h1_ic": h1,
        "h2_ic": h2,
        "both_positive": bool(h1 > 0.0 and h2 > 0.0),
        "min_half_ic": float(min(h1, h2)),
    }
