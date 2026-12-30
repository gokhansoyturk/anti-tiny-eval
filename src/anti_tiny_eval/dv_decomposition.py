"""Exact 3-way Blaskowitz-Herwartz DV decomposition and Layer-Cake capture metrics."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
from scipy import integrate, optimize, stats

from .proper_scoring import newey_west_variance
from .volatility import standardize_by_vol


def _valid_mask(
    y: np.ndarray,
    yhat: np.ndarray,
    sigma: Optional[np.ndarray] = None,
    tau: float = 0.0,
) -> np.ndarray:
    mask = np.isfinite(y) & np.isfinite(yhat) & (np.abs(y) > 1e-12)
    if sigma is not None:
        sc = np.asarray(sigma, dtype=np.float64)
        mask &= np.isfinite(sc) & (sc > 0.0)
        if tau > 0.0:
            z_y = np.abs(y) / np.maximum(sc, 1e-6)
            mask &= z_y >= float(tau)
    return mask


def pointwise_decomposition(
    y: np.ndarray,
    yhat: np.ndarray,
    sigma: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """Compute exact pointwise 3-way decompositions of DA and Blaskowitz-Herwartz DV.

    Strict non-zero sign agreement ``(y * yhat) > 0`` ensures an exact zero
    forecast receives zero hit credit. Pointwise identities (for ``|y| > 0``):

    - ``da = x_cap + d_tiny + d_over``
    - ``dv_total = dv_cap + dv_tiny + dv_over``
    - ``dv_total_z = dv_cap_z + dv_tiny_z + dv_over_z`` (when ``sigma`` given)

    Parameters
    ----------
    y:
        Array of realized returns.
    yhat:
        Array of predicted returns aligned with ``y``.
    sigma:
        Optional array of positive volatility scales. When provided,
        dimensionless ``*_z`` components are appended to the output dictionary.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary with keys ``same_sign``, ``x_cap``, ``d_tiny``, ``d_over``,
        ``dv_total``, ``dv_cap``, ``dv_tiny``, ``dv_over``, ``phi_harm``,
        ``cmdv``, plus ``dv_total_z``, ``dv_cap_z``, ``dv_tiny_z``,
        ``dv_over_z``, and ``cmdv_z`` when ``sigma`` is not ``None``.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    yh_arr = np.asarray(yhat, dtype=np.float64)
    abs_y = np.abs(y_arr)
    abs_p = np.abs(yh_arr)

    same_sign = (y_arr * yh_arr) > 0.0
    da = same_sign.astype(np.float64)

    under = same_sign & (abs_p < abs_y)
    over = same_sign & (abs_p > abs_y)
    exact = same_sign & (abs_p == abs_y)

    x_cap = np.zeros_like(y_arr, dtype=np.float64)
    d_tiny = np.zeros_like(y_arr, dtype=np.float64)
    d_over = np.zeros_like(y_arr, dtype=np.float64)

    if np.any(under):
        ratio_under = abs_p[under] / abs_y[under]
        x_cap[under] = ratio_under
        d_tiny[under] = 1.0 - ratio_under
    if np.any(over):
        ratio_over = abs_y[over] / abs_p[over]
        x_cap[over] = ratio_over
        d_over[over] = 1.0 - ratio_over
    if np.any(exact):
        x_cap[exact] = 1.0

    dv_total = abs_y * da
    dv_cap = abs_y * x_cap
    dv_tiny = np.where(under, abs_y - abs_p, 0.0)
    dv_over = np.where(over, abs_y * d_over, 0.0)

    denom = yh_arr * yh_arr + y_arr * y_arr
    phi_harm = np.zeros_like(y_arr, dtype=np.float64)
    nz = denom > 1e-24
    phi_harm[nz] = (2.0 * yh_arr[nz] * y_arr[nz]) / denom[nz]
    cmdv = abs_y * phi_harm

    out: dict[str, np.ndarray] = {
        "same_sign": da,
        "x_cap": x_cap,
        "d_tiny": d_tiny,
        "d_over": d_over,
        "dv_total": dv_total,
        "dv_cap": dv_cap,
        "dv_tiny": dv_tiny,
        "dv_over": dv_over,
        "phi_harm": phi_harm,
        "cmdv": cmdv,
    }

    if sigma is not None:
        z_y, _ = standardize_by_vol(y_arr, yh_arr, sigma)
        abs_z = np.abs(z_y)
        out["dv_total_z"] = abs_z * da
        out["dv_cap_z"] = abs_z * x_cap
        out["dv_tiny_z"] = abs_z * d_tiny
        out["dv_over_z"] = abs_z * d_over
        out["cmdv_z"] = abs_z * phi_harm

    return out


def capture_profile_curve(
    y: np.ndarray,
    yhat: np.ndarray,
    sigma: Optional[np.ndarray] = None,
    tau: float = 0.0,
    u_grid: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    r"""Compute threshold-free capture curve $C(u \mid \tau) = \mathbb{P}(X_t \ge u \mid |z_t| \ge \tau)$.

    By the Layer-Cake representation, $\int_0^1 C(u \mid \tau)\,du = \mathbb{E}[X_t \mid |z_t| \ge \tau]$.

    Parameters
    ----------
    y:
        Array of realized returns.
    yhat:
        Array of predicted returns aligned with ``y``.
    sigma:
        Optional positive volatility array used when conditioning on ``|y / sigma| >= tau``.
    tau:
        Shock threshold in volatility units (default ``0.0`` for unconditional).
    u_grid:
        Optional 1D grid of capture thresholds in ``[0, 1]`` (defaults to 101
        evenly spaced points on ``[0, 1]``).

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``n_events``, ``tau``, ``u_grid``, ``curve``,
        ``auc_layer_cake``, ``auc_trapezoid``, ``real_hit_sym_40``,
        ``real_hit_sym_50``, ``legacy_real_hit_40``, and ``legacy_tiny_false_hit``.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    yh_arr = np.asarray(yhat, dtype=np.float64)
    grid = (
        np.linspace(0.0, 1.0, 101, dtype=np.float64)
        if u_grid is None
        else np.asarray(u_grid, dtype=np.float64)
    )
    mask = _valid_mask(y_arr, yh_arr, sigma=sigma, tau=tau)
    n_eff = int(np.sum(mask))
    if n_eff == 0:
        return {
            "n_events": 0,
            "tau": float(tau),
            "u_grid": grid,
            "curve": np.zeros_like(grid),
            "auc_layer_cake": 0.0,
            "auc_trapezoid": 0.0,
            "real_hit_sym_40": 0.0,
            "real_hit_sym_50": 0.0,
            "legacy_real_hit_40": 0.0,
            "legacy_tiny_false_hit": 0.0,
        }

    ym = y_arr[mask]
    pm = yh_arr[mask]
    pw = pointwise_decomposition(ym, pm)
    x_cap = pw["x_cap"]
    same_bool = pw["same_sign"] > 0.5
    c_ratio = np.where(np.abs(ym) > 1e-12, pm / ym, 0.0)

    # Strictly positive X_t >= u (u=0 returns strict non-zero directional accuracy)
    curve = np.array(
        [
            float(np.mean(same_bool)) if u <= 0.0 else float(np.mean(x_cap >= u))
            for u in grid
        ],
        dtype=np.float64,
    )
    auc_trap = float(integrate.trapezoid(curve, grid))
    auc_lc = float(np.mean(x_cap))
    real_hit_sym_40 = float(np.mean(x_cap >= 0.40))
    real_hit_sym_50 = float(np.mean(x_cap >= 0.50))
    legacy_rh40 = float(np.mean(same_bool & (c_ratio >= 0.40) & (c_ratio <= 2.00)))
    legacy_tiny = float(np.mean(same_bool & (c_ratio > 0.0) & (c_ratio < 0.25)))

    return {
        "n_events": n_eff,
        "tau": float(tau),
        "u_grid": grid,
        "curve": curve,
        "auc_layer_cake": auc_lc,
        "auc_trapezoid": auc_trap,
        "real_hit_sym_40": real_hit_sym_40,
        "real_hit_sym_50": real_hit_sym_50,
        "legacy_real_hit_40": legacy_rh40,
        "legacy_tiny_false_hit": legacy_tiny,
    }


def _classify_shrinkage_regime(
    corr: float,
    dispersion_ratio: float,
    mz_beta: float,
    dv_overshoot_share: float,
) -> str:
    if dispersion_ratio > 2.0 or dv_overshoot_share > 0.30:
        return "OVER_DISPERSED"
    if corr <= 0.02 and dispersion_ratio < 0.25:
        return "ZERO_SKILL_SHRINKAGE"
    if corr > 0.02 and (mz_beta > 2.20 or dispersion_ratio < 0.45 * corr):
        return "EXCESS_SHRINKAGE"
    if corr > 0.02 and 0.35 <= mz_beta <= 2.20:
        return "RATIONAL_BAYES"
    if corr <= 0.02:
        return "ZERO_SKILL_NOISY"
    return "MODERATE_MISCALIBRATION"


def _subset_dv_summary(
    y: np.ndarray,
    yhat: np.ndarray,
    sigma: Optional[np.ndarray],
    tau: float,
) -> dict[str, Any]:
    mask = _valid_mask(y, yhat, sigma=sigma, tau=tau)
    n_eff = int(np.sum(mask))
    if n_eff == 0:
        return {
            "n_events": 0,
            "tau": float(tau),
            "da": 0.0,
            "auc_cap": 0.0,
            "d_tiny_mean": 0.0,
            "d_over_mean": 0.0,
            "dv_total": 0.0,
            "dv_cap": 0.0,
            "dv_tiny": 0.0,
            "dv_over": 0.0,
            "dv_capture_share": 0.0,
            "dv_tiny_illusion_share": 0.0,
            "dv_overshoot_share": 0.0,
            "cmdv": 0.0,
            "real_hit_sym_40": 0.0,
            "real_hit_sym_50": 0.0,
            "legacy_real_hit_40": 0.0,
            "legacy_tiny_false_hit": 0.0,
        }

    ym = y[mask]
    pm = yhat[mask]
    sm = sigma[mask] if sigma is not None else None
    pw = pointwise_decomposition(ym, pm, sigma=sm)

    dv_t = float(np.mean(pw["dv_total"]))
    dv_c = float(np.mean(pw["dv_cap"]))
    dv_ti = float(np.mean(pw["dv_tiny"]))
    dv_ov = float(np.mean(pw["dv_over"]))
    if dv_t > 1e-15:
        sh_cap = dv_c / dv_t
        sh_tiny = dv_ti / dv_t
        sh_over = dv_ov / dv_t
    else:
        sh_cap = 0.0
        sh_tiny = 0.0
        sh_over = 0.0

    prof = capture_profile_curve(ym, pm, sigma=None, tau=0.0)
    out: dict[str, Any] = {
        "n_events": n_eff,
        "tau": float(tau),
        "da": float(np.mean(pw["same_sign"])),
        "auc_cap": float(np.mean(pw["x_cap"])),
        "d_tiny_mean": float(np.mean(pw["d_tiny"])),
        "d_over_mean": float(np.mean(pw["d_over"])),
        "dv_total": dv_t,
        "dv_cap": dv_c,
        "dv_tiny": dv_ti,
        "dv_over": dv_ov,
        "dv_capture_share": float(sh_cap),
        "dv_tiny_illusion_share": float(sh_tiny),
        "dv_overshoot_share": float(sh_over),
        "cmdv": float(np.mean(pw["cmdv"])),
        "real_hit_sym_40": prof["real_hit_sym_40"],
        "real_hit_sym_50": prof["real_hit_sym_50"],
        "legacy_real_hit_40": prof["legacy_real_hit_40"],
        "legacy_tiny_false_hit": prof["legacy_tiny_false_hit"],
    }
    if sm is not None:
        dv_tz = float(np.mean(pw["dv_total_z"]))
        dv_cz = float(np.mean(pw["dv_cap_z"]))
        dv_tiz = float(np.mean(pw["dv_tiny_z"]))
        dv_ovz = float(np.mean(pw["dv_over_z"]))
        out.update(
            {
                "dv_total_z": dv_tz,
                "dv_cap_z": dv_cz,
                "dv_tiny_z": dv_tiz,
                "dv_over_z": dv_ovz,
                "cmdv_z": float(np.mean(pw["cmdv_z"])),
            }
        )
    return out


def dv_decomposition_metrics(
    y: np.ndarray,
    yhat: np.ndarray,
    sigma: Optional[np.ndarray] = None,
    tau: float = 0.0,
    tau_big: float = 1.2,
) -> dict[str, Any]:
    """Full unconditional + event-conditioned DV decomposition and shrinkage diagnostics.

    Parameters
    ----------
    y:
        Array of realized returns.
    yhat:
        Array of predicted returns aligned with ``y``.
    sigma:
        Optional positive volatility array used for shock conditioning and
        dimensionless ``*_z`` components.
    tau:
        Primary event-shock threshold in volatility units (default ``0.0``).
    tau_big:
        Large-shock threshold used for ``big`` subset and
        ``legacy_tiny_false_hit`` (default ``1.2``).

    Returns
    -------
    dict[str, Any]
        Dictionary containing nested summaries ``unconditional``, ``event``, and
        ``big``; shrinkage diagnostics ``corr``, ``dispersion_ratio``, ``mz_beta``,
        ``shrinkage_alignment_kappa``, and ``shrinkage_regime``; plus top-level
        convenience mirrors of key ``event`` metrics (and
        ``legacy_tiny_false_hit`` mirrored from ``big``).
    """
    y_arr = np.asarray(y, dtype=np.float64)
    yh_arr = np.asarray(yhat, dtype=np.float64)
    sc_arr = np.asarray(sigma, dtype=np.float64) if sigma is not None else None

    uncond = _subset_dv_summary(y_arr, yh_arr, sc_arr, tau=0.0)
    event = _subset_dv_summary(y_arr, yh_arr, sc_arr, tau=float(tau))
    big = _subset_dv_summary(y_arr, yh_arr, sc_arr, tau=float(tau_big))

    fmask = np.isfinite(y_arr) & np.isfinite(yh_arr)
    yf = y_arr[fmask]
    pf = yh_arr[fmask]
    if len(yf) >= 3 and float(np.std(yf)) > 1e-12 and float(np.std(pf)) > 1e-12:
        std_y = float(np.std(yf))
        std_p = float(np.std(pf))
        disp_r = std_p / std_y
        corr = float(np.corrcoef(pf, yf)[0, 1])
        mz_beta = float(corr * (std_y / std_p))
    else:
        std_y = float(np.std(yf)) if len(yf) else 0.0
        std_p = float(np.std(pf)) if len(pf) else 0.0
        disp_r = (std_p / std_y) if std_y > 1e-12 else 0.0
        corr = 0.0
        mz_beta = 0.0

    # kappa = r / |rho| measures actual dispersion relative to Bayes-optimal sqrt(R^2)
    kappa = (disp_r / abs(corr)) if abs(corr) > 1e-6 else float("inf" if disp_r > 1e-6 else 0.0)
    regime = _classify_shrinkage_regime(
        corr=corr,
        dispersion_ratio=disp_r,
        mz_beta=mz_beta,
        dv_overshoot_share=event["dv_overshoot_share"],
    )

    return {
        "unconditional": uncond,
        "event": event,
        "big": big,
        "corr": corr,
        "dispersion_ratio": disp_r,
        "mz_beta": mz_beta,
        "shrinkage_alignment_kappa": kappa,
        "shrinkage_regime": regime,
        # Top-level convenience mirrors of event-conditioned metrics
        "da": event["da"],
        "auc_cap": event["auc_cap"],
        "dv_total": event["dv_total"],
        "dv_cap": event["dv_cap"],
        "dv_tiny": event["dv_tiny"],
        "dv_over": event["dv_over"],
        "dv_capture_share": event["dv_capture_share"],
        "dv_tiny_illusion_share": event["dv_tiny_illusion_share"],
        "dv_overshoot_share": event["dv_overshoot_share"],
        "cmdv": event["cmdv"],
        "legacy_real_hit_40": event["legacy_real_hit_40"],
        "legacy_tiny_false_hit": big["legacy_tiny_false_hit"],
    }


def dv_decomposition_hac_test(
    y: np.ndarray,
    yhat_a: np.ndarray,
    yhat_b: np.ndarray,
    sigma: Optional[np.ndarray] = None,
    tau: float = 0.0,
    nlags: int = 1,
) -> dict[str, dict[str, float]]:
    """Paired Newey-West HAC test comparing Model B minus Model A on DV components.

    Parameters
    ----------
    y:
        Array of realized returns.
    yhat_a:
        Baseline model predictions (Model A).
    yhat_b:
        Candidate model predictions (Model B).
    sigma:
        Optional positive volatility array used for ``tau`` event conditioning.
    tau:
        Event-shock threshold in volatility units (default ``0.0``).
    nlags:
        Number of Bartlett-kernel Newey-West lags (clamped at ``>= 0``).

    Returns
    -------
    dict[str, dict[str, float]]
        Mapping keyed by ``"dv_total"``, ``"dv_cap"``, ``"dv_tiny"``,
        ``"dv_over"``, ``"cmdv"``, and ``"x_cap"``. Each entry contains
        ``diff_mean``, ``se_hac``, ``t_stat``, and two-sided ``p_value``.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    ya = np.asarray(yhat_a, dtype=np.float64)
    yb = np.asarray(yhat_b, dtype=np.float64)
    mask = (
        np.isfinite(y_arr)
        & np.isfinite(ya)
        & np.isfinite(yb)
        & (np.abs(y_arr) > 1e-12)
    )
    if sigma is not None:
        sc = np.asarray(sigma, dtype=np.float64)
        mask &= np.isfinite(sc) & (sc > 0.0)
        if tau > 0.0:
            mask &= (np.abs(y_arr) / np.maximum(sc, 1e-6)) >= float(tau)

    keys = ("dv_total", "dv_cap", "dv_tiny", "dv_over", "cmdv", "x_cap")
    n = int(np.sum(mask))
    if n < 5:
        return {
            k: {"diff_mean": 0.0, "se_hac": 0.0, "t_stat": 0.0, "p_value": 1.0}
            for k in keys
        }

    pw_a = pointwise_decomposition(y_arr[mask], ya[mask])
    pw_b = pointwise_decomposition(y_arr[mask], yb[mask])
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        diff = pw_b[k] - pw_a[k]
        mean_d = float(np.mean(diff))
        lrv = newey_west_variance(diff, nlags=max(0, int(nlags)))
        se = math.sqrt(lrv / n)
        if se <= 1e-12 or abs(mean_d) <= 1e-15:
            t_stat = 0.0
            p_val = 1.0
        else:
            t_stat = mean_d / se
            p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(t_stat))))
        out[k] = {
            "diff_mean": mean_d,
            "se_hac": se,
            "t_stat": t_stat,
            "p_value": p_val,
        }
    return out


def _expected_x_for_normal(mean_c: float, sd_c: float) -> float:
    """Exact ``E[I(c > 0) * min(c, 1/c)]`` for ``c ~ N(mean_c, sd_c^2)``."""
    if sd_c <= 1e-15:
        if mean_c <= 0.0:
            return 0.0
        return float(min(mean_c, 1.0 / mean_c))

    def f_low(c: float) -> float:
        return c * float(stats.norm.pdf(c, loc=mean_c, scale=sd_c))

    def f_high(c: float) -> float:
        return (1.0 / c) * float(stats.norm.pdf(c, loc=mean_c, scale=sd_c))

    upper = max(1.0, mean_c + 12.0 * sd_c)
    part1, _ = integrate.quad(f_low, 0.0, 1.0, epsabs=1e-11, epsrel=1e-9, limit=200)
    part2, _ = integrate.quad(f_high, 1.0, upper, epsabs=1e-11, epsrel=1e-9, limit=200)
    return float(max(0.0, min(1.0, part1 + part2)))


def theorem1_gaussian_analytical(
    r2: float,
    z_abs: float = 2.0,
    u_low: float = 0.40,
    u_high: float = 2.00,
    tiny_cut: float = 0.25,
    noise_dispersion_r: float = 1.0,
) -> dict[str, float]:
    r"""Closed-form Gaussian predictions for Theorem 1 (Oracle) & Proposition 2 (Noise).

    Under $y = \mu + \varepsilon$ with $\mu \perp \varepsilon$, $\mathrm{Var}(y) = \sigma_y^2$,
    and $\mathrm{Var}(\mu) = R^2 \sigma_y^2$, conditional on $y = z \sigma_y$:

    - Oracle Bayes-optimal mean: $c^* = \mu / y \sim \mathcal{N}(R^2, R^2(1 - R^2) / z^2)$.
    - Zero-skill noise with dispersion ratio $r$: $c_{\text{noise}} \sim \mathcal{N}(0, r^2 / z^2)$.

    Parameters
    ----------
    r2:
        Population signal-to-noise ratio $R^2 \in [0, 1)$.
    z_abs:
        Absolute realized shock magnitude $|z| = |y| / \sigma_y$.
    u_low:
        Lower bound for legacy ``RealHit`` ratio band (default ``0.40``).
    u_high:
        Upper bound for legacy ``RealHit`` ratio band (default ``2.00``).
    tiny_cut:
        Upper bound for legacy ``TinyFalseHit`` ratio band (default ``0.25``).
    noise_dispersion_r:
        Dispersion ratio $r = \sigma_{\hat{y}} / \sigma_y$ for the zero-skill
        noise comparator (default ``1.0``).

    Returns
    -------
    dict[str, float]
        Analytical moments and probabilities: ``r2``, ``z_abs``,
        ``noise_dispersion_r``, ``oracle_c_mean``, ``oracle_c_sd``,
        ``oracle_da``, ``oracle_real_hit_prob``, ``oracle_tiny_false_hit_prob``,
        ``oracle_expected_x``, ``noise_c_sd``, ``noise_da``,
        ``noise_real_hit_prob``, ``noise_tiny_false_hit_prob``, and
        ``noise_expected_x``.
    """
    r2_c = float(np.clip(r2, 0.0, 1.0 - 1e-12))
    z = max(abs(float(z_abs)), 1e-6)
    r_noise = max(float(noise_dispersion_r), 0.0)

    # Oracle Bayes-optimal distribution of c* | y = z * sigma_y
    oracle_mean = r2_c
    oracle_sd = math.sqrt(r2_c * (1.0 - r2_c)) / z
    if oracle_sd <= 1e-15:
        oracle_rh = 1.0 if (u_low <= oracle_mean <= u_high) else 0.0
        oracle_tiny = 1.0 if (0.0 < oracle_mean < tiny_cut) else 0.0
        oracle_da = 1.0 if oracle_mean > 0.0 else 0.0
        oracle_exp_x = _expected_x_for_normal(oracle_mean, 0.0)
    else:
        oracle_rh = float(
            stats.norm.cdf(u_high, loc=oracle_mean, scale=oracle_sd)
            - stats.norm.cdf(u_low, loc=oracle_mean, scale=oracle_sd)
        )
        oracle_tiny = float(
            stats.norm.cdf(tiny_cut, loc=oracle_mean, scale=oracle_sd)
            - stats.norm.cdf(0.0, loc=oracle_mean, scale=oracle_sd)
        )
        oracle_da = float(1.0 - stats.norm.cdf(0.0, loc=oracle_mean, scale=oracle_sd))
        oracle_exp_x = _expected_x_for_normal(oracle_mean, oracle_sd)

    # Zero-skill inflated noise distribution of c_noise | y = z * sigma_y
    noise_mean = 0.0
    noise_sd = r_noise / z
    if noise_sd <= 1e-15:
        noise_rh = 0.0
        noise_tiny = 0.0
        noise_da = 0.0
        noise_exp_x = 0.0
    else:
        noise_rh = float(
            stats.norm.cdf(u_high, loc=noise_mean, scale=noise_sd)
            - stats.norm.cdf(u_low, loc=noise_mean, scale=noise_sd)
        )
        noise_tiny = float(
            stats.norm.cdf(tiny_cut, loc=noise_mean, scale=noise_sd)
            - stats.norm.cdf(0.0, loc=noise_mean, scale=noise_sd)
        )
        noise_da = 0.5
        noise_exp_x = _expected_x_for_normal(noise_mean, noise_sd)

    return {
        "r2": r2_c,
        "z_abs": z,
        "noise_dispersion_r": r_noise,
        "oracle_c_mean": oracle_mean,
        "oracle_c_sd": oracle_sd,
        "oracle_da": oracle_da,
        "oracle_real_hit_prob": oracle_rh,
        "oracle_tiny_false_hit_prob": oracle_tiny,
        "oracle_expected_x": oracle_exp_x,
        "noise_c_sd": noise_sd,
        "noise_da": noise_da,
        "noise_real_hit_prob": noise_rh,
        "noise_tiny_false_hit_prob": noise_tiny,
        "noise_expected_x": noise_exp_x,
    }


def power_capture_optimal_scale(
    p: float = 1.0,
    dist: str = "normal",
    df: float = 5.0,
    tau: float = 0.0,
) -> dict[str, float]:
    r"""Compute Bayes-optimal scale $\kappa^*$ maximizing $\mathbb{E}[|Z|^p X(Z, \kappa) \mid |Z| \ge \tau]$.

    Evaluates a symmetric unit-variance distribution (``"normal"`` or ``"student_t"``
    with ``df > max(p, 2.0)``) over the positive open branch $\kappa > \tau$,
    alongside the generalized proportional hazard $H_p(\kappa^*)$ (uniqueness
    criterion $H_p > 1$) and zero-SNR truncated conditional excursion
    $\theta^+ = \mathbb{E}[Z \mid Z > 0]$.

    Parameters
    ----------
    p:
        Non-negative power weight on $|Z|^p$ (default ``1.0`` corresponds to DV).
    dist:
        Innovation distribution family: ``"normal"`` or ``"student_t"``.
    df:
        Degrees of freedom for ``"student_t"`` (must satisfy ``df > max(p, 2.0)``).
    tau:
        Non-negative shock-conditioning threshold $|Z| \ge \tau$.

    Returns
    -------
    dict[str, float]
        Dictionary with keys ``p``, ``dist``, ``df``, ``tau``, ``kappa_star``,
        ``expected_power_capture``, ``hazard_at_opt``, and ``theta_pos_zero_snr``.

    Raises
    ------
    ValueError
        If ``p < 0``, ``tau < 0``, ``dist`` is unsupported, ``df`` is invalid
        for ``"student_t"``, or the event probability is numerically zero.
    """
    p_val = float(p)
    tau_val = float(tau)
    df_val = float(df)
    if p_val < 0.0:
        raise ValueError(f"p must be non-negative, got {p_val}")
    if tau_val < 0.0:
        raise ValueError(f"tau must be non-negative, got {tau_val}")

    dist_key = str(dist).lower()
    if dist_key == "normal":
        dist_obj = stats.norm(loc=0.0, scale=1.0)
    elif dist_key == "student_t":
        min_df = max(p_val, 2.0)
        if df_val <= min_df:
            raise ValueError(
                f"student_t requires df > max(p, 2.0) ({min_df}) for unit-variance scaling, got {df_val}"
            )
        t_scale = math.sqrt((df_val - 2.0) / df_val)
        dist_obj = stats.t(df=df_val, loc=0.0, scale=t_scale)
    else:
        raise ValueError(f"Unsupported distribution '{dist}'; expected 'normal' or 'student_t'")

    # Denominator P(|Z| >= tau) = 2 * P(Z >= tau) for symmetric Z
    p_event = float(2.0 * dist_obj.sf(tau_val))
    if p_event <= 1e-15:
        raise ValueError(f"Event probability too small for tau={tau_val}")

    def _tail_integral(k: float) -> float:
        val, _ = integrate.quad(
            lambda z: (z ** (p_val - 1.0)) * float(dist_obj.pdf(z)),
            k,
            np.inf,
            epsabs=1e-11,
            epsrel=1e-9,
            limit=200,
        )
        return float(val)

    def _expected_obj(k: float) -> float:
        if k <= 1e-12:
            return 0.0
        part_over, _ = integrate.quad(
            lambda z: (z ** (p_val + 1.0)) * float(dist_obj.pdf(z)),
            tau_val,
            k,
            epsabs=1e-11,
            epsrel=1e-9,
            limit=200,
        )
        part_under = _tail_integral(k)
        return float((part_over / k + k * part_under) / p_event)

    lo = max(tau_val, 1e-4)
    hi = max(lo + 4.0, 10.0)
    res = optimize.minimize_scalar(
        lambda k: -_expected_obj(float(k)),
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-8},
    )
    k_star = float(res.x)
    val_star = float(-res.fun)
    tail_star = _tail_integral(k_star)
    haz_star = float((k_star ** p_val) * float(dist_obj.pdf(k_star)) / max(tail_star, 1e-15))
    theta_pos, _ = integrate.quad(
        lambda z: z * float(dist_obj.pdf(z)),
        0.0,
        np.inf,
        epsabs=1e-11,
        epsrel=1e-9,
        limit=200,
    )
    return {
        "p": p_val,
        "dist": dist_key,
        "df": df_val,
        "tau": tau_val,
        "kappa_star": k_star,
        "expected_power_capture": val_star,
        "hazard_at_opt": haz_star,
        "theta_pos_zero_snr": float(2.0 * theta_pos),
    }
