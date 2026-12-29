"""Proper probabilistic scoring, HAC econometric tests, and dispersion-matched DM."""

from __future__ import annotations

import math
from typing import Iterable, Literal

import numpy as np
from scipy import stats


def newey_west_variance(x: np.ndarray, nlags: int = 1) -> float:
    """Bartlett-kernel HAC long-run variance estimator floored at ``1e-12``."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        return 1e-12
    xc = arr - float(np.mean(arr))
    lrv = float(np.dot(xc, xc) / n)
    if n >= 3 and nlags > 0:
        for lag in range(1, min(int(nlags), n - 1) + 1):
            w = 1.0 - lag / (nlags + 1.0)
            cov = float(np.dot(xc[lag:], xc[:-lag]) / n)
            lrv += 2.0 * w * cov
    return max(float(lrv), 1e-12)


def crps_from_quantiles(
    y: np.ndarray,
    q_mat: np.ndarray,
    quantiles: Iterable[float] = (0.10, 0.25, 0.50, 0.75, 0.90),
    *,
    quadrature: Literal["equal", "trapezoidal"] = "equal",
) -> float:
    """Proper CRPS approximation via ``2 * weighted mean`` pinball loss across quantile levels.

    Supports ``quadrature="equal"`` (default, strictly proper for discrete quantiles)
    and ``quadrature="trapezoidal"`` (Laio-Tamea / Gneiting-Ranjan probability-domain
    quadrature weights summing to ``1.0`` for non-uniform quantile grids).
    """
    y_arr = np.asarray(y, dtype=np.float64)
    qm = np.asarray(q_mat, dtype=np.float64)
    qs = tuple(float(q) for q in quantiles)
    if len(y_arr) == 0 or qm.ndim != 2 or qm.shape[0] != len(y_arr) or qm.shape[1] != len(qs):
        return 0.0
    order = np.argsort(np.asarray(qs, dtype=np.float64))
    qs_s = np.asarray(qs, dtype=np.float64)[order]
    losses = np.empty(len(qs_s), dtype=np.float64)
    for k, orig_idx in enumerate(order):
        qv = float(qs_s[k])
        err = y_arr - qm[:, int(orig_idx)]
        losses[k] = float(np.mean(np.maximum(qv * err, (qv - 1.0) * err)))

    if quadrature == "equal":
        return float(2.0 * np.mean(losses))
    if quadrature == "trapezoidal":
        k_n = len(qs_s)
        if k_n == 1:
            weights = np.array([1.0], dtype=np.float64)
        else:
            weights = np.empty(k_n, dtype=np.float64)
            weights[0] = 0.5 * (qs_s[0] + qs_s[1])
            for k in range(1, k_n - 1):
                weights[k] = 0.5 * (qs_s[k + 1] - qs_s[k - 1])
            weights[-1] = 0.5 * ((1.0 - qs_s[-1]) + (1.0 - qs_s[-2]))
        return float(2.0 * np.dot(weights, losses))
    raise ValueError(f"Unsupported quadrature='{quadrature}'; expected 'equal' or 'trapezoidal'")


def crps_skill(
    y: np.ndarray,
    q_mat: np.ndarray,
    q_ref: np.ndarray,
    quantiles: Iterable[float] = (0.10, 0.25, 0.50, 0.75, 0.90),
    *,
    quadrature: Literal["equal", "trapezoidal"] = "equal",
) -> float:
    """CRPS skill score vs. reference density (``1 - CRPS / CRPS_ref``)."""
    qs = tuple(float(q) for q in quantiles)
    c_mod = crps_from_quantiles(y, q_mat, qs, quadrature=quadrature)
    c_ref = crps_from_quantiles(y, q_ref, qs, quadrature=quadrature)
    if c_ref <= 1e-12:
        return 0.0
    return float(1.0 - (c_mod / c_ref))


def winkler_interval_score(
    y: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.20,
) -> float:
    """Proper central ``(1 - alpha)`` Winkler interval score (lower is better)."""
    y_arr = np.asarray(y, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if len(y_arr) == 0 or alpha <= 0.0 or alpha >= 1.0:
        return 0.0
    width = np.maximum(0.0, hi - lo)
    penalty = (2.0 / alpha) * (np.maximum(0.0, lo - y_arr) + np.maximum(0.0, y_arr - hi))
    return float(np.mean(width + penalty))


def winkler_skill(
    y: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    ref_lower: np.ndarray,
    ref_upper: np.ndarray,
    alpha: float = 0.20,
) -> float:
    """Winkler interval skill score vs. reference envelope."""
    w_mod = winkler_interval_score(y, lower, upper, alpha=alpha)
    w_ref = winkler_interval_score(y, ref_lower, ref_upper, alpha=alpha)
    if w_ref <= 1e-12:
        return 0.0
    return float(1.0 - (w_mod / w_ref))


def fz0_loss(
    y: np.ndarray,
    var_alpha: np.ndarray,
    es_alpha: np.ndarray,
    alpha: float = 0.05,
) -> float:
    """Patton-Ziegel-Chen (2019) strictly consistent joint ``(VaR, ES)`` FZ0 loss.

    Defined in return space for the left tail (``var_alpha`` and ``es_alpha`` negative,
    with ``es_alpha`` floored away from zero at ``-1e-6``). Lower is better.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    v = np.asarray(var_alpha, dtype=np.float64)
    e = np.minimum(np.asarray(es_alpha, dtype=np.float64), -1e-6)
    a = float(np.clip(alpha, 1e-4, 0.5))
    hit = (y_arr <= v).astype(np.float64)
    s_t = -(1.0 / (a * e)) * hit * (v - y_arr) + (v / e) + np.log(-e) - 1.0
    return float(np.mean(s_t))


def _christoffersen_lr_cc(chain: np.ndarray, alpha: float = 0.20) -> float | None:
    h = np.asarray(chain, dtype=np.int64).reshape(-1)
    n = len(h)
    if n < 15:
        return None
    p_target = max(min(1.0 - float(alpha), 1.0 - 1e-6), 1e-6)
    n1 = int(np.sum(h))
    n0 = n - n1
    p_hat = max(min(n1 / n, 1.0 - 1e-6), 1e-6)

    ll_0 = n1 * math.log(p_target) + n0 * math.log(1.0 - p_target)
    ll_1 = (n1 * math.log(p_hat) if n1 > 0 else 0.0) + (
        n0 * math.log(1.0 - p_hat) if n0 > 0 else 0.0
    )
    lr_uc = max(0.0, -2.0 * (ll_0 - ll_1))

    n00 = int(np.sum((h[:-1] == 0) & (h[1:] == 0)))
    n01 = int(np.sum((h[:-1] == 0) & (h[1:] == 1)))
    n10 = int(np.sum((h[:-1] == 1) & (h[1:] == 0)))
    n11 = int(np.sum((h[:-1] == 1) & (h[1:] == 1)))
    pi0 = max(min(n01 / max(n00 + n01, 1), 1.0 - 1e-6), 1e-6) if (n00 + n01) > 0 else p_hat
    pi1 = max(min(n11 / max(n10 + n11, 1), 1.0 - 1e-6), 1e-6) if (n10 + n11) > 0 else p_hat

    ll_ind0 = ((n00 + n10) * math.log(1.0 - p_hat)) + ((n01 + n11) * math.log(p_hat))
    ll_ind1 = (
        (n00 * math.log(1.0 - pi0) if n00 > 0 else 0.0)
        + (n01 * math.log(pi0) if n01 > 0 else 0.0)
        + (n10 * math.log(1.0 - pi1) if n10 > 0 else 0.0)
        + (n11 * math.log(pi1) if n11 > 0 else 0.0)
    )
    lr_ind = max(0.0, -2.0 * (ll_ind0 - ll_ind1))
    return float(lr_uc + lr_ind)


def christoffersen_cc_test(
    hits: np.ndarray,
    alpha: float = 0.20,
    *,
    step: int = 1,
    combination: Literal["cct", "bonferroni", "mean_lr"] = "cct",
) -> tuple[float, float]:
    """Christoffersen (1998) joint coverage & independence LR_cc test.

    When ``step > 1``, evaluates phase-shifted non-overlapping sub-chains
    ``hits[offset::step]`` and combines per-offset p-values using either
    the Cauchy Combination Test (``"cct"``, Liu & Xie 2020; default, valid
    under arbitrary sub-chain dependence), ``"bonferroni"``, or ``"mean_lr"``.
    """
    h = np.asarray(hits, dtype=np.int64).reshape(-1)
    step_i = max(1, int(step))
    if step_i <= 1:
        lr_cc = _christoffersen_lr_cc(h, alpha=alpha)
        if lr_cc is None:
            return 0.0, 1.0
        return lr_cc, float(1.0 - stats.chi2.cdf(lr_cc, df=2))

    lr_vals = [
        lr
        for offset in range(step_i)
        if (lr := _christoffersen_lr_cc(h[offset::step_i], alpha=alpha)) is not None
    ]
    if not lr_vals:
        return 0.0, 1.0
    mean_lr = float(np.mean(lr_vals))
    if combination == "mean_lr":
        return mean_lr, float(1.0 - stats.chi2.cdf(mean_lr, df=2))
    p_vals = [float(1.0 - stats.chi2.cdf(lr, df=2)) for lr in lr_vals]
    if combination == "bonferroni":
        return mean_lr, float(min(1.0, len(p_vals) * min(p_vals)))
    if combination == "cct":
        p_clamped = [min(max(p, 1e-15), 1.0 - 1e-15) for p in p_vals]
        t_cct = float(np.mean([math.tan((0.5 - p) * math.pi) for p in p_clamped]))
        p_comb = float(np.clip(0.5 - math.atan(t_cct) / math.pi, 0.0, 1.0))
        return mean_lr, p_comb
    raise ValueError(f"Unsupported combination='{combination}'; expected 'cct', 'bonferroni', or 'mean_lr'")


def diebold_mariano_hac_test(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    nlags: int = 1,
) -> tuple[float, float]:
    """HAC Diebold-Mariano test on ``d_t = loss_a - loss_b``.

    Positive statistic indicates Model B achieves strictly lower loss than Model A.
    Returns ``(dm_stat, two_sided_p)``.
    """
    la = np.asarray(loss_a, dtype=np.float64).reshape(-1)
    lb = np.asarray(loss_b, dtype=np.float64).reshape(-1)
    mask = np.isfinite(la) & np.isfinite(lb)
    n = int(np.sum(mask))
    if n < 5:
        return 0.0, 1.0
    d = la[mask] - lb[mask]
    mean_d = float(np.mean(d))
    lrv = newey_west_variance(d, nlags=max(0, int(nlags)))
    se = math.sqrt(lrv / n)
    if se <= 1e-12 or abs(mean_d) <= 1e-15:
        return 0.0, 1.0
    dm = mean_d / se
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(dm))))
    return float(dm), p_val


def dispersion_matched_dm_test(
    y: np.ndarray,
    yhat_a: np.ndarray,
    yhat_b: np.ndarray,
    nlags: int = 1,
) -> dict[str, float | bool]:
    """Khuntia et al. (2026) Dispersion-Matched DM test removing shrinkage bias.

    Rescales each non-degenerate forecast to match ``(mean(y), std(y))`` so
    MSE comparisons reduce to ``2 * Var(y) * (1 - rho)``. For degenerate constant
    forecasts (``std < 1e-12``), assigns expected matched zero-correlation loss
    ``2 * (y_t - mean(y))^2`` and ``corr = 0.0`` so constant zero cannot exploit
    shrinkage.
    """
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    ya = np.asarray(yhat_a, dtype=np.float64).reshape(-1)
    yb = np.asarray(yhat_b, dtype=np.float64).reshape(-1)
    mask = np.isfinite(y_arr) & np.isfinite(ya) & np.isfinite(yb)
    n = int(np.sum(mask))
    if n < 5:
        return {
            "dm_stat": 0.0,
            "p_value": 1.0,
            "raw_dm_stat": 0.0,
            "raw_p_value": 1.0,
            "mse_matched_a": 0.0,
            "mse_matched_b": 0.0,
            "corr_a": 0.0,
            "corr_b": 0.0,
            "dispersion_ratio_a": 0.0,
            "dispersion_ratio_b": 0.0,
            "degenerate_a": True,
            "degenerate_b": True,
        }

    yf = y_arr[mask]
    af = ya[mask]
    bf = yb[mask]
    mu_y = float(np.mean(yf))
    sd_y = float(np.std(yf))

    raw_loss_a = (yf - af) ** 2
    raw_loss_b = (yf - bf) ** 2
    raw_dm, raw_p = diebold_mariano_hac_test(raw_loss_a, raw_loss_b, nlags=nlags)

    sd_a = float(np.std(af))
    sd_b = float(np.std(bf))
    deg_a = sd_a < 1e-12
    deg_b = sd_b < 1e-12

    if sd_y < 1e-12:
        return {
            "dm_stat": 0.0,
            "p_value": 1.0,
            "raw_dm_stat": raw_dm,
            "raw_p_value": raw_p,
            "mse_matched_a": 0.0,
            "mse_matched_b": 0.0,
            "corr_a": 0.0,
            "corr_b": 0.0,
            "dispersion_ratio_a": 0.0,
            "dispersion_ratio_b": 0.0,
            "degenerate_a": deg_a,
            "degenerate_b": deg_b,
        }

    if deg_a:
        loss_a = 2.0 * ((yf - mu_y) ** 2)
        corr_a = 0.0
    else:
        am = mu_y + (af - float(np.mean(af))) * (sd_y / sd_a)
        loss_a = (yf - am) ** 2
        corr_a = float(np.corrcoef(af, yf)[0, 1])

    if deg_b:
        loss_b = 2.0 * ((yf - mu_y) ** 2)
        corr_b = 0.0
    else:
        bm = mu_y + (bf - float(np.mean(bf))) * (sd_y / sd_b)
        loss_b = (yf - bm) ** 2
        corr_b = float(np.corrcoef(bf, yf)[0, 1])

    dm_stat, p_val = diebold_mariano_hac_test(loss_a, loss_b, nlags=nlags)
    return {
        "dm_stat": dm_stat,
        "p_value": p_val,
        "raw_dm_stat": raw_dm,
        "raw_p_value": raw_p,
        "mse_matched_a": float(np.mean(loss_a)),
        "mse_matched_b": float(np.mean(loss_b)),
        "corr_a": corr_a,
        "corr_b": corr_b,
        "dispersion_ratio_a": sd_a / sd_y,
        "dispersion_ratio_b": sd_b / sd_y,
        "degenerate_a": deg_a,
        "degenerate_b": deg_b,
    }


def clark_west_hac_test(
    y: np.ndarray,
    yhat_model: np.ndarray,
    yhat_bench: np.ndarray,
    nlags: int = 1,
) -> tuple[float, float]:
    """Clark-West (2007) one-sided HAC-adjusted MSPE test vs. nested benchmark."""
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    ym = np.asarray(yhat_model, dtype=np.float64).reshape(-1)
    y0 = np.asarray(yhat_bench, dtype=np.float64).reshape(-1)
    mask = np.isfinite(y_arr) & np.isfinite(ym) & np.isfinite(y0)
    n = int(np.sum(mask))
    if n < 8:
        return 0.0, 1.0
    e0 = y_arr[mask] - y0[mask]
    em = y_arr[mask] - ym[mask]
    f_t = (e0 ** 2) - (em ** 2 - (ym[mask] - y0[mask]) ** 2)
    lrv = newey_west_variance(f_t, nlags=max(1, int(nlags)))
    se = math.sqrt(lrv / n)
    if se <= 1e-12:
        return 0.0, 1.0
    stat = float(np.mean(f_t) / se)
    p_val = float(1.0 - stats.norm.cdf(stat))
    return stat, p_val


def pesaran_timmermann_test(y: np.ndarray, yhat: np.ndarray) -> tuple[float, float]:
    """Pesaran-Timmermann (1992) non-parametric directional timing test."""
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    yh_arr = np.asarray(yhat, dtype=np.float64).reshape(-1)
    mask = np.isfinite(y_arr) & np.isfinite(yh_arr)
    n = int(np.sum(mask))
    if n < 10:
        return 0.0, 1.0
    s_y = (y_arr[mask] > 0.0).astype(np.float64)
    s_f = (yh_arr[mask] > 0.0).astype(np.float64)
    p_y = float(np.mean(s_y))
    p_f = float(np.mean(s_f))
    p_hat = float(np.mean(s_y == s_f))
    p_star = p_y * p_f + (1.0 - p_y) * (1.0 - p_f)
    if p_star <= 1e-6 or p_star >= 1.0 - 1e-6:
        return 0.0, 1.0
    v_p = (p_star * (1.0 - p_star)) / n
    v_star = (
        (((2.0 * p_y - 1.0) ** 2) * p_f * (1.0 - p_f)) / n
        + (((2.0 * p_f - 1.0) ** 2) * p_y * (1.0 - p_y)) / n
        + (4.0 * p_y * p_f * (1.0 - p_y) * (1.0 - p_f)) / (n ** 2)
    )
    denom = v_p - v_star
    if denom <= 1e-12:
        return 0.0, 1.0
    stat = float((p_hat - p_star) / math.sqrt(denom))
    return stat, float(1.0 - stats.norm.cdf(stat))


def balanced_directional_accuracy(y: np.ndarray, yhat: np.ndarray) -> float:
    """Average of positive-regime recall and non-positive-regime recall (strict sign)."""
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    yh_arr = np.asarray(yhat, dtype=np.float64).reshape(-1)
    mask = np.isfinite(y_arr) & np.isfinite(yh_arr)
    if not np.any(mask):
        return 0.5
    yf = y_arr[mask]
    pf = yh_arr[mask]
    up_mask = yf > 0.0
    dn_mask = yf < 0.0
    up_acc = float(np.mean(pf[up_mask] > 0.0)) if np.any(up_mask) else 0.5
    dn_acc = float(np.mean(pf[dn_mask] < 0.0)) if np.any(dn_mask) else 0.5
    return float(0.5 * (up_acc + dn_acc))


def mincer_zarnowitz_diagnostics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    """OLS ``y = alpha + beta * yhat + eps`` plus correlation and dispersion ratio."""
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    yh_arr = np.asarray(yhat, dtype=np.float64).reshape(-1)
    mask = np.isfinite(y_arr) & np.isfinite(yh_arr)
    yf = y_arr[mask]
    pf = yh_arr[mask]
    if len(yf) < 3 or float(np.std(pf)) <= 1e-12 or float(np.std(yf)) <= 1e-12:
        mean_y = float(np.mean(yf)) if len(yf) else 0.0
        sd_y = float(np.std(yf)) if len(yf) else 0.0
        sd_p = float(np.std(pf)) if len(pf) else 0.0
        return {
            "alpha": mean_y,
            "beta": 0.0,
            "r2": 0.0,
            "corr": 0.0,
            "dispersion_ratio": (sd_p / sd_y) if sd_y > 1e-12 else 0.0,
        }
    slope, intercept, r_val, _, _ = stats.linregress(pf, yf)
    return {
        "alpha": float(intercept),
        "beta": float(slope),
        "r2": float(r_val ** 2),
        "corr": float(r_val),
        "dispersion_ratio": float(np.std(pf) / np.std(yf)),
    }


def lins_concordance_correlation(y: np.ndarray, pred: np.ndarray) -> float:
    """Lin's Concordance Correlation Coefficient penalizing shrinkage and bias."""
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    p_arr = np.asarray(pred, dtype=np.float64).reshape(-1)
    mask = np.isfinite(y_arr) & np.isfinite(p_arr)
    if int(np.sum(mask)) < 3:
        return 0.0
    yf = y_arr[mask]
    pf = p_arr[mask]
    my = float(np.mean(yf))
    mp = float(np.mean(pf))
    vy = float(np.var(yf))
    vp = float(np.var(pf))
    cov = float(np.mean((yf - my) * (pf - mp)))
    denom = vy + vp + (my - mp) ** 2
    return float((2.0 * cov) / denom) if denom > 1e-12 else 0.0


def binary_brier_and_logloss(
    y_binary: np.ndarray,
    p_pos: np.ndarray,
    p_prior: np.ndarray | None = None,
) -> dict[str, float]:
    """Proper binary Brier score, LogLoss, prior baselines, and Brier Skill Score.

    When ``p_prior`` is ``None``, benchmarks against the sample base rate
    (preserving backward compatibility). Pass a causal expanding prior vector
    to avoid ex-post hindsight penalty in out-of-sample auditing.
    """
    yb = np.asarray(y_binary, dtype=np.float64).reshape(-1)
    pp = np.asarray(p_pos, dtype=np.float64).reshape(-1)
    mask = np.isfinite(yb) & np.isfinite(pp)
    if p_prior is not None:
        pr_in = np.asarray(p_prior, dtype=np.float64).reshape(-1)
        mask &= np.isfinite(pr_in)
    if int(np.sum(mask)) == 0:
        return {
            "brier": 0.25,
            "brier_prior": 0.25,
            "brier_skill": 0.0,
            "logloss": math.log(2.0),
            "logloss_prior": math.log(2.0),
        }
    yt = np.clip(yb[mask], 0.0, 1.0)
    pt = np.clip(pp[mask], 1e-6, 1.0 - 1e-6)
    brier = float(np.mean((pt - yt) ** 2))
    logloss = float(-np.mean(yt * np.log(pt) + (1.0 - yt) * np.log(1.0 - pt)))

    if p_prior is None:
        base_p = float(np.clip(np.mean(yt), 1e-6, 1.0 - 1e-6))
        brier_prior = float(np.mean((base_p - yt) ** 2))
        logloss_prior = float(
            -np.mean(yt * math.log(base_p) + (1.0 - yt) * math.log(1.0 - base_p))
        )
    else:
        pr = np.clip(np.asarray(p_prior, dtype=np.float64).reshape(-1)[mask], 1e-6, 1.0 - 1e-6)
        brier_prior = float(np.mean((pr - yt) ** 2))
        logloss_prior = float(-np.mean(yt * np.log(pr) + (1.0 - yt) * np.log(1.0 - pr)))

    brier_skill = float(1.0 - brier / brier_prior) if brier_prior > 1e-12 else 0.0
    return {
        "brier": brier,
        "brier_prior": brier_prior,
        "brier_skill": brier_skill,
        "logloss": logloss,
        "logloss_prior": logloss_prior,
    }


def hurdle_two_pillar_score(
    y: np.ndarray,
    p_pos: np.ndarray,
    theta_pos: np.ndarray,
    theta_neg: np.ndarray,
    sigma_exog: np.ndarray,
) -> dict[str, float]:
    """Indicator-localized proper hurdle score for ``(p_t, theta_t+, theta_t-)``.

    Follows Osband (1985), Holzmann & Klar (2017), and Taggart (2022) averaged
    unconditionally over the full sample. ``sigma_exog`` MUST be a strictly
    positive exogenous benchmark scale shared identically across competing models;
    using forecaster-issued volatility breaks strict consistency via ``sigma -> inf``.
    """
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    p_arr = np.asarray(p_pos, dtype=np.float64).reshape(-1)
    tp_arr = np.asarray(theta_pos, dtype=np.float64).reshape(-1)
    tn_arr = np.asarray(theta_neg, dtype=np.float64).reshape(-1)
    sc_raw = np.asarray(sigma_exog, dtype=np.float64).reshape(-1)

    if not (len(y_arr) == len(p_arr) == len(tp_arr) == len(tn_arr) == len(sc_raw)):
        raise ValueError("All inputs to hurdle_two_pillar_score must have equal length")
    if len(sc_raw) > 0 and (not np.all(np.isfinite(sc_raw)) or np.any(sc_raw <= 0.0)):
        raise ValueError("sigma_exog must be strictly finite and positive everywhere")

    mask = np.isfinite(y_arr) & np.isfinite(p_arr) & np.isfinite(tp_arr) & np.isfinite(tn_arr)
    if int(np.sum(mask)) == 0:
        return {
            "brier": 0.25,
            "excursion_mse_pos_z": 0.0,
            "excursion_mse_neg_z": 0.0,
            "excursion_mse_z": 0.0,
            "hurdle_total": 0.25,
        }

    yf = y_arr[mask]
    pf = np.clip(p_arr[mask], 1e-6, 1.0 - 1e-6)
    tpf = tp_arr[mask]
    tnf = tn_arr[mask]
    sc = np.maximum(sc_raw[mask], 1e-6)

    ind_pos = (yf > 0.0).astype(np.float64)
    ind_neg = 1.0 - ind_pos

    brier = float(np.mean((pf - ind_pos) ** 2))
    exc_pos_z = float(np.mean(ind_pos * ((yf - tpf) / sc) ** 2))
    exc_neg_z = float(np.mean(ind_neg * ((yf - tnf) / sc) ** 2))
    exc_total_z = exc_pos_z + exc_neg_z
    return {
        "brier": brier,
        "excursion_mse_pos_z": exc_pos_z,
        "excursion_mse_neg_z": exc_neg_z,
        "excursion_mse_z": exc_total_z,
        "hurdle_total": brier + exc_total_z,
    }
