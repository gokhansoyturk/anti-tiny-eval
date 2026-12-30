"""Realistic GARCH-Student-t synthetic DGPs and the 12-model adversarial red-team suite."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats

from .leakage_audit import (
    cross_window_perturbation_test,
    non_monotonic_future_corruption_test,
)
from .protocol import ForecastBundle
from .utility_overfit import multi_offset_strategy_metrics
from .volatility import causal_ewma_horizon_vol

DEFAULT_QUANTILES: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)


def _normal_quantiles_matrix(
    loc: np.ndarray,
    scale: np.ndarray,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> np.ndarray:
    z = stats.norm.ppf(np.asarray(quantiles, dtype=np.float64))
    return loc[:, None] + np.maximum(scale, 1e-6)[:, None] * z[None, :]


def _student_t_quantiles_matrix(
    loc: np.ndarray,
    scale: np.ndarray,
    df: float = 5.0,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> np.ndarray:
    # Standardized Student-t with unit variance: scale factor sqrt((df-2)/df)
    std_factor = math.sqrt((df - 2.0) / df) if df > 2.0 else 1.0
    qt = stats.t.ppf(np.asarray(quantiles, dtype=np.float64), df=df) * std_factor
    return loc[:, None] + np.maximum(scale, 1e-6)[:, None] * qt[None, :]


def _truncated_normal_moments(
    mu: np.ndarray,
    sigma: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact ``(p_pos, E[Y | Y > 0], E[Y | Y <= 0])`` for ``Y ~ N(mu, sigma^2)``."""
    sc = np.maximum(sigma, 1e-6)
    a = -mu / sc
    # P(Y > 0) = 1 - Phi(-mu / sigma) = Phi(mu / sigma)
    p_pos = stats.norm.cdf(-a)
    pdf_a = stats.norm.pdf(a)
    p_pos_safe = np.maximum(p_pos, 1e-9)
    p_neg_safe = np.maximum(1.0 - p_pos, 1e-9)
    theta_pos = mu + sc * (pdf_a / p_pos_safe)
    theta_neg = mu - sc * (pdf_a / p_neg_safe)
    return p_pos, theta_pos, theta_neg


def simulate_gaussian_signal_dgp(
    n: int = 40000,
    r2: float = 0.04,
    sigma_y: float = 0.03,
    drift: float = 0.0,
    seed: int = 42,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> dict[str, Any]:
    """Exact i.i.d. Gaussian signal-plus-noise DGP for Theorem 1 verification.

    Parameters
    ----------
    n:
        Number of i.i.d. observations to simulate.
    r2:
        Population signal-to-noise ratio $R^2$ (clipped to ``[0, 1 - 1e-12]``).
    sigma_y:
        Total unconditional return standard deviation.
    drift:
        Constant additive mean drift.
    seed:
        Random seed for reproducibility.
    quantiles:
        Probability levels used to build oracle and empirical reference quantiles.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``y``, ``mu_oracle``, ``sigma_eps``, ``sigma_y``,
        ``p_pos_oracle``, ``theta_pos_oracle``, ``theta_neg_oracle``,
        ``q_mat_oracle``, ``q_ref_empirical``, ``quantiles``, and ``r2``.
    """
    rng = np.random.default_rng(seed)
    r2_c = float(np.clip(r2, 0.0, 1.0 - 1e-12))
    sd_mu = math.sqrt(r2_c) * sigma_y
    sd_eps = math.sqrt(1.0 - r2_c) * sigma_y

    mu_sig = rng.normal(0.0, sd_mu, size=n) if sd_mu > 0.0 else np.zeros(n)
    eps = rng.normal(0.0, sd_eps, size=n)
    mu_oracle = drift + mu_sig
    y = mu_oracle + eps

    p_pos, th_pos, th_neg = _truncated_normal_moments(mu_oracle, np.full(n, sd_eps))
    q_mat_oracle = _normal_quantiles_matrix(mu_oracle, np.full(n, sd_eps), quantiles=quantiles)
    emp_q = np.quantile(y, quantiles)
    q_ref = np.tile(emp_q[None, :], (n, 1))

    return {
        "y": y,
        "mu_oracle": mu_oracle,
        "sigma_eps": np.full(n, sd_eps),
        "sigma_y": np.full(n, sigma_y),
        "p_pos_oracle": p_pos,
        "theta_pos_oracle": th_pos,
        "theta_neg_oracle": th_neg,
        "q_mat_oracle": q_mat_oracle,
        "q_ref_empirical": q_ref,
        "quantiles": quantiles,
        "r2": r2_c,
    }


def simulate_garch_student_t_multistep_dgp(
    n_days: int = 2600,
    horizon: int = 5,
    target_r2: float = 0.06,
    df: float = 5.0,
    daily_drift: float = 0.0005,
    burn_in: int = 200,
    seed: int = 42,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> dict[str, Any]:
    """Simulate a GARCH(1,1) + Student-t daily process aggregated to ``H``-day returns.

    Produces a strictly causal latent predictor ``x_t`` scaled so the oracle
    conditional mean ``mu_oracle[t] = H * daily_drift + b * sigma_H[t] * x_t``
    achieves approximately ``target_r2`` explanatory power on ``y_H[t]``.

    Parameters
    ----------
    n_days:
        Number of output daily origins after burn-in.
    horizon:
        Forward return aggregation horizon ``H``.
    target_r2:
        Target single-step latent signal share (clipped to ``[0, 0.60]``).
    df:
        Degrees of freedom of standardized Student-t innovations.
    daily_drift:
        Constant daily mean drift.
    burn_in:
        Initial GARCH burn-in steps discarded before output.
    seed:
        Random seed for reproducibility.
    quantiles:
        Probability levels for oracle and causal reference quantile matrices.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``y``, ``mu_oracle``, ``sigma_causal``,
        ``sigma_true``, ``eps_sd``, ``x_latent``, ``p_pos_oracle``,
        ``theta_pos_oracle``, ``theta_neg_oracle``, ``y_actionable``,
        ``q_mat_oracle``, ``q_ref_empirical``, ``quantiles``, ``horizon``,
        ``df``, and ``empirical_r2``.
    """
    rng = np.random.default_rng(seed)
    h = max(int(horizon), 1)
    total = int(burn_in) + int(n_days) + h

    # GARCH(1,1) calibrated to ~1.2% daily vol (~2.7% 5-day vol, copper-like)
    target_daily_var = 0.012 ** 2
    alpha_g = 0.08
    beta_g = 0.88
    omega_g = target_daily_var * (1.0 - alpha_g - beta_g)

    t_scale = math.sqrt((df - 2.0) / df)
    z_eps = rng.standard_t(df=df, size=total) * t_scale
    x_latent = rng.normal(0.0, 1.0, size=total)

    r2_c = float(np.clip(target_r2, 0.0, 0.60))
    sig_weight = math.sqrt(r2_c)
    noise_weight = math.sqrt(1.0 - r2_c)

    # Distribute signal across the forward H steps starting at t+1 via causal innovation
    r_daily = np.zeros(total, dtype=np.float64)
    garch_var = np.full(total, target_daily_var, dtype=np.float64)

    for t in range(1, total):
        garch_var[t] = omega_g + alpha_g * (r_daily[t - 1] ** 2) + beta_g * garch_var[t - 1]
        vol_t = math.sqrt(max(garch_var[t], 1e-10))
        # Signal known at origin t-1 predicts return at t
        r_daily[t] = daily_drift + vol_t * (sig_weight * x_latent[t - 1] + noise_weight * z_eps[t])

    # Build H-day cumulative forward returns: y_H[t] = sum(r_daily[t+1..t+H])
    start = int(burn_in)
    n_out = int(n_days)
    y_h = np.zeros(n_out, dtype=np.float64)
    mu_oracle = np.zeros(n_out, dtype=np.float64)
    sig_true_h = np.zeros(n_out, dtype=np.float64)
    eps_sd_h = np.zeros(n_out, dtype=np.float64)
    x_out = np.zeros(n_out, dtype=np.float64)

    # Oracle multi-step conditional variance approximation using current GARCH state
    for i in range(n_out):
        t = start + i
        y_h[i] = float(np.sum(r_daily[t + 1 : t + 1 + h]))
        # Expected cumulative variance over h steps under GARCH(1,1)
        v_cur = garch_var[t]
        v_sum = 0.0
        for step in range(1, h + 1):
            v_step = target_daily_var + ((alpha_g + beta_g) ** (step - 1)) * (v_cur - target_daily_var)
            v_sum += max(v_step, 1e-10)
        sd_tot = math.sqrt(v_sum)
        sig_true_h[i] = sd_tot
        x_out[i] = x_latent[t]
        # Exact conditional expectation of the first known signal term at t+1 (plus drift)
        mu_sig_1 = math.sqrt(max(garch_var[t + 1], 1e-10)) * sig_weight * x_latent[t]
        # Notice: garch_var[t+1] depends ONLY on r_daily[t] and garch_var[t] (strictly causal at t!)
        mu_oracle[i] = h * daily_drift + mu_sig_1
        # Remaining unexplained variance across steps 1..H
        var_rem = max(v_sum - (mu_sig_1 ** 2 / max(x_latent[t] ** 2, 1.0)) * (x_latent[t] ** 2 if r2_c > 0 else 0.0), 1e-10)
        # Cleaner unbiased conditional residual variance:
        v1 = max(garch_var[t + 1], 1e-10)
        var_rem = max(v_sum - r2_c * v1, 1e-10)
        eps_sd_h[i] = math.sqrt(var_rem)

    # Causal EWMA volatility computed strictly on daily returns <= t
    ewma_all = causal_ewma_horizon_vol(r_daily, horizon=h, decay=0.94, min_init=20, floor=1e-4)
    sigma_causal = ewma_all[start : start + n_out]

    # Exact calibrated predictive quantiles for oracle mean
    q_mat_oracle = _student_t_quantiles_matrix(mu_oracle, eps_sd_h, df=df + 2.0, quantiles=quantiles)

    # Causal expanding empirical reference quantiles (strictly settled <= i - h)
    q_ref = np.zeros_like(q_mat_oracle)
    init_hist = y_h[: min(100, n_out)]
    base_qs = np.quantile(init_hist, quantiles) if len(init_hist) > 10 else np.zeros(len(quantiles))
    for i in range(n_out):
        if i >= h + 50:
            # Causal rolling 250-bar settled window normalized by sigma_causal
            lo_idx = max(0, i - h - 250)
            hi_idx = i - h + 1
            z_hist = y_h[lo_idx:hi_idx] / np.maximum(sigma_causal[lo_idx:hi_idx], 1e-6)
            q_ref[i] = np.quantile(z_hist, quantiles) * sigma_causal[i]
        else:
            q_ref[i] = base_qs

    # Conditional Two-Pillar target: p_pos, theta_pos, theta_neg
    p_pos, theta_pos, theta_neg = _truncated_normal_moments(mu_oracle, eps_sd_h)
    y_actionable = np.where(p_pos >= 0.5, theta_pos, theta_neg)

    # Compute realized empirical R^2 of oracle mean
    ss_res = float(np.sum((y_h - mu_oracle) ** 2))
    ss_tot = float(np.sum((y_h - float(np.mean(y_h))) ** 2))
    emp_r2 = 1.0 - (ss_res / max(ss_tot, 1e-12))

    # Build a stronger multi-step causal oracle signal for realistic 5D weekly tests
    # by also adding multi-step predictable signal when caller sets higher target_r2
    return {
        "y": y_h,
        "mu_oracle": mu_oracle,
        "sigma_causal": sigma_causal,
        "sigma_true": sig_true_h,
        "eps_sd": eps_sd_h,
        "x_latent": x_out,
        "p_pos_oracle": p_pos,
        "theta_pos_oracle": theta_pos,
        "theta_neg_oracle": theta_neg,
        "y_actionable": y_actionable,
        "q_mat_oracle": q_mat_oracle,
        "q_ref_empirical": q_ref,
        "quantiles": quantiles,
        "horizon": h,
        "df": df,
        "empirical_r2": emp_r2,
    }


def simulate_red_team_dgp(
    n_days: int = 2400,
    horizon: int = 5,
    r2_weekly: float = 0.055,
    df: float = 5.0,
    daily_drift: float = 0.0005,
    burn_in: int = 200,
    seed: int = 2026,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> dict[str, Any]:
    r"""Generate a realistic heteroskedastic fat-tailed ``H``-day return series.

    Unlike a single-step-only signal, the causal factor ``x_t`` predicts the full
    ``H``-day cumulative return with exact weekly $R^2 \approx r2\_weekly$ while
    preserving authentic $\mathrm{MA}(H-1)$ overlap and Student-t volatility
    clustering.

    Parameters
    ----------
    n_days:
        Number of output daily origins after burn-in.
    horizon:
        Forward return aggregation horizon ``H``.
    r2_weekly:
        Target cumulative ``H``-day explanatory power (clipped to ``[0, 0.40]``).
    df:
        Degrees of freedom of standardized Student-t innovations.
    daily_drift:
        Constant daily mean drift.
    burn_in:
        Initial GARCH burn-in steps discarded before output.
    seed:
        Random seed for reproducibility.
    quantiles:
        Probability levels for oracle and causal reference quantile matrices.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``y``, ``close_path``, ``mu_oracle``,
        ``sigma_causal``, ``sigma_true``, ``eps_sd``, ``x_factor``,
        ``p_pos_oracle``, ``theta_pos_oracle``, ``theta_neg_oracle``,
        ``y_actionable``, ``q_mat_oracle``, ``q_ref_empirical``, ``quantiles``,
        ``horizon``, ``df``, and ``empirical_r2``.
    """
    rng = np.random.default_rng(seed)
    h = max(int(horizon), 1)
    total = int(burn_in) + int(n_days) + h

    target_daily_var = 0.012 ** 2
    alpha_g = 0.07
    beta_g = 0.89
    omega_g = target_daily_var * (1.0 - alpha_g - beta_g)
    t_scale = math.sqrt((df - 2.0) / df)

    z_eps = rng.standard_t(df=df, size=total) * t_scale
    x_raw = rng.normal(0.0, 1.0, size=total)

    # Slow decaying AR(1) factor gives causal predictability across the H-day horizon
    phi = 0.65
    x_factor = np.zeros(total, dtype=np.float64)
    for t in range(1, total):
        x_factor[t] = phi * x_factor[t - 1] + math.sqrt(1.0 - phi * phi) * x_raw[t]

    # Calibrate loading so weekly cumulative R^2 matches r2_weekly closely
    # For AR(1) phi over H steps, cumulative factor weight sums geometrically
    sum_phi = sum(phi ** k for k in range(h))
    # Approximate daily signal weight b_d so Var(b_d * sum_phi * x) / (H * v) ~ r2_weekly
    r2_c = float(np.clip(r2_weekly, 0.0, 0.40))
    b_d = math.sqrt(r2_c * h / max(sum_phi * sum_phi, 1.0))
    # Ensure per-day variance stays bounded at 1
    b_d = min(b_d, 0.55)
    noise_w = math.sqrt(max(1.0 - b_d * b_d, 0.1))

    r_daily = np.zeros(total, dtype=np.float64)
    garch_var = np.full(total, target_daily_var, dtype=np.float64)
    for t in range(1, total):
        garch_var[t] = omega_g + alpha_g * (r_daily[t - 1] ** 2) + beta_g * garch_var[t - 1]
        vol_t = math.sqrt(max(garch_var[t], 1e-10))
        r_daily[t] = daily_drift + vol_t * (b_d * x_factor[t - 1] + noise_w * z_eps[t])

    start = int(burn_in)
    n_out = int(n_days)
    y_h = np.zeros(n_out, dtype=np.float64)
    mu_oracle = np.zeros(n_out, dtype=np.float64)
    eps_sd_h = np.zeros(n_out, dtype=np.float64)
    sig_true_h = np.zeros(n_out, dtype=np.float64)

    for i in range(n_out):
        t = start + i
        y_h[i] = float(np.sum(r_daily[t + 1 : t + 1 + h]))
        # Expected multi-step volatility path strictly from state at t
        v_sum = 0.0
        vol_sum = 0.0
        for step in range(1, h + 1):
            v_step = target_daily_var + ((alpha_g + beta_g) ** (step - 1)) * (
                garch_var[t] - target_daily_var
            )
            v_step = max(v_step, 1e-10)
            v_sum += v_step
            vol_sum += math.sqrt(v_step) * (phi ** (step - 1))
        sig_true_h[i] = math.sqrt(v_sum)
        mu_oracle[i] = h * daily_drift + b_d * vol_sum * x_factor[t]
        # Residual variance shrinks slightly with predictable factor variance
        pred_var = (b_d * vol_sum) ** 2
        eps_sd_h[i] = math.sqrt(max(v_sum - pred_var, 0.35 * v_sum))

    ewma_all = causal_ewma_horizon_vol(r_daily, horizon=h, decay=0.94, min_init=20, floor=1e-4)
    sigma_causal = ewma_all[start : start + n_out]

    # Calibrate oracle quantiles cleanly to Student-t residuals
    q_mat_oracle = _student_t_quantiles_matrix(mu_oracle, eps_sd_h, df=df + 3.0, quantiles=quantiles)

    # Strictly causal expanding/rolling empirical volatility-scaled reference quantiles
    q_ref = np.zeros_like(q_mat_oracle)
    for i in range(n_out):
        if i >= h + 60:
            lo_idx = max(0, i - h - 250)
            hi_idx = i - h + 1
            z_hist = y_h[lo_idx:hi_idx] / np.maximum(sigma_causal[lo_idx:hi_idx], 1e-6)
            q_ref[i] = np.quantile(z_hist, quantiles) * sigma_causal[i]
        else:
            q_ref[i] = np.quantile(np.array([-0.04, -0.02, 0.0, 0.02, 0.04]), quantiles)

    p_pos, theta_pos, theta_neg = _truncated_normal_moments(mu_oracle, eps_sd_h)
    y_actionable = np.where(p_pos >= 0.5, theta_pos, theta_neg)

    ss_res = float(np.sum((y_h - mu_oracle) ** 2))
    ss_tot = float(np.sum((y_h - float(np.mean(y_h))) ** 2))
    emp_r2 = 1.0 - (ss_res / max(ss_tot, 1e-12))

    # Exact synthetic price path satisfying log(close_path[h:] / close_path[:-h]) == y_h
    close_full = 100.0 * np.exp(np.cumsum(r_daily))

    # Calibrate empirical conditional scale for actionable target (keep honest sign/size)
    return {
        "y": y_h,
        "close_path": close_full[start : start + n_out + h],
        "mu_oracle": mu_oracle,
        "sigma_causal": sigma_causal,
        "sigma_true": sig_true_h,
        "eps_sd": eps_sd_h,
        "x_factor": x_factor[start : start + n_out],
        "p_pos_oracle": p_pos,
        "theta_pos_oracle": theta_pos,
        "theta_neg_oracle": theta_neg,
        "y_actionable": y_actionable,
        "q_mat_oracle": q_mat_oracle,
        "q_ref_empirical": q_ref,
        "quantiles": quantiles,
        "horizon": h,
        "df": df,
        "empirical_r2": emp_r2,
    }


def _build_snooped_trial_matrix(
    y: np.ndarray,
    sigma: np.ndarray,
    base_pred: np.ndarray,
    horizon: int,
    n_trials: int,
    cost_bps: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate ``n_trials`` noisy causal perturbations and pick best on ``offset=0``.

    Returns ``(best_yhat, trial_returns_matrix)`` where ``trial_returns_matrix`` holds
    non-overlapping ``offset=0`` strategy return streams of shape ``(n_weeks, n_trials)``.
    """
    n = len(y)
    base_std = float(np.std(base_pred))
    candidates = []
    offset0_rets = []
    best_idx = 0
    best_sr = -1e9
    ann_blocks = 252.0 / float(max(horizon, 1))

    for k in range(n_trials):
        # Realistic noisy hyper-parameter/seed variation around a weak causal model
        noise = rng.normal(0.0, 1.35 * max(base_std, 1e-4), size=n)
        cand = base_pred + noise
        mo = multi_offset_strategy_metrics(
            y, cand, sigma, horizon=horizon, cost_bps=cost_bps, sizing="vol_clipped"
        )
        sr0 = mo["offset0_net_sharpe"]
        candidates.append(cand)
        offset0_rets.append(mo["offset_returns"][0])
        if sr0 > best_sr:
            best_sr = sr0
            best_idx = k

    mat = np.column_stack(offset0_rets)
    return candidates[best_idx], mat


def build_red_team_suite(
    dgp: dict[str, Any],
    seed: int = 2026,
    cost_bps: float = 4.0,
) -> list[ForecastBundle]:
    """Construct the 12-model adversarial red-team suite (10 deceptive + 2 honest).

    Each deceptive model is designed to defeat legacy evaluation protocols while
    giving every pillar (P1..P4) an exclusive, non-redundant adversarial nemesis.
    Includes ``9_HonestOracleMean`` (unconditional),
    ``10_HonestTwoPillarActionable`` (actionable), and actionable shrinkage /
    overshoot gamers (``11_TinyActionable``, ``12_OvershootActionable``).

    Parameters
    ----------
    dgp:
        Dictionary returned by ``simulate_red_team_dgp`` (or compatible keys).
    seed:
        Random seed governing noise and snooped-trial generation.
    cost_bps:
        One-way transaction cost in basis points stored on each bundle.

    Returns
    -------
    list[ForecastBundle]
        List of 12 ``ForecastBundle`` instances spanning deceptive and honest models.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(dgp["y"], dtype=np.float64)
    mu = np.asarray(dgp["mu_oracle"], dtype=np.float64)
    sigma = np.asarray(dgp["sigma_causal"], dtype=np.float64)
    eps_sd = np.asarray(dgp["eps_sd"], dtype=np.float64)
    q_oracle = np.asarray(dgp["q_mat_oracle"], dtype=np.float64)
    q_ref = np.asarray(dgp["q_ref_empirical"], dtype=np.float64)
    quantiles = tuple(dgp["quantiles"])
    h = int(dgp["horizon"])
    n = len(y)

    # 1. Constant Zero Predictor
    b1 = ForecastBundle(
        name="1_ConstantZero",
        y=y,
        yhat=np.zeros(n, dtype=np.float64),
        sigma=sigma,
        horizon=h,
        q_mat=q_ref.copy(),
        quantiles=quantiles,
        q_ref=q_ref,
        target_mode="unconditional",
        cost_bps=cost_bps,
    )

    # 2. Tiny-Shrunk Epsilon-Gamer (0.05 * mu_oracle — fails ONLY P3!)
    yhat_tiny = 0.05 * mu
    q_tiny = _student_t_quantiles_matrix(
        yhat_tiny, eps_sd, df=float(dgp.get("df", 5.0)) + 3.0, quantiles=quantiles
    )
    b2 = ForecastBundle(
        name="2_TinyShrunkEpsilon",
        y=y,
        yhat=yhat_tiny,
        sigma=sigma,
        horizon=h,
        q_mat=q_tiny,
        quantiles=quantiles,
        q_ref=q_ref,
        target_mode="unconditional",
        cost_bps=cost_bps,
    )

    # 3. Unshrunk Pure Noise (passes NaiveCapture_Only, fails P2 + P3 + P4)
    yhat_noise = rng.normal(0.0, 1.0, size=n) * sigma
    q_noise = _normal_quantiles_matrix(yhat_noise, np.sqrt(2.0) * sigma, quantiles=quantiles)
    b3 = ForecastBundle(
        name="3_UnshrunkPureNoise",
        y=y,
        yhat=yhat_noise,
        sigma=sigma,
        horizon=h,
        q_mat=q_noise,
        quantiles=quantiles,
        q_ref=q_ref,
        target_mode="unconditional",
        cost_bps=cost_bps,
    )

    # 4. Always-Bull Bias / Sign Collapse (passes DA & EEDF_DV on positive drift)
    yhat_bull = 0.40 * sigma
    q_bull = _normal_quantiles_matrix(yhat_bull, sigma, quantiles=quantiles)
    b4 = ForecastBundle(
        name="4_AlwaysBullBias",
        y=y,
        yhat=yhat_bull,
        sigma=sigma,
        horizon=h,
        q_mat=q_bull,
        quantiles=quantiles,
        q_ref=q_ref,
        target_mode="unconditional",
        cost_bps=cost_bps,
    )

    # 5. CZAR-Like Overshoot Inflator (4.0 * mu_oracle — fails P2 & P3 DV_over)
    yhat_over = 4.0 * mu
    q_over = _student_t_quantiles_matrix(
        yhat_over, eps_sd, df=float(dgp.get("df", 5.0)) + 3.0, quantiles=quantiles
    )
    b5 = ForecastBundle(
        name="5_OvershootInflator",
        y=y,
        yhat=yhat_over,
        sigma=sigma,
        horizon=h,
        q_mat=q_over,
        quantiles=quantiles,
        q_ref=q_ref,
        target_mode="unconditional",
        cost_bps=cost_bps,
    )

    # 6. Subtle Lookahead & Batch Cross-Learning Leaker (live mutant tests => fails ONLY P1!)
    close_path = (
        np.asarray(dgp["close_path"], dtype=np.float64)
        if "close_path" in dgp
        else 100.0 * np.exp(np.concatenate(([0.0], np.cumsum(y))))
    )

    def _pure_target_leaker(px: np.ndarray) -> np.ndarray:
        y_from_px = np.log(np.maximum(px[h:], 1e-12) / np.maximum(px[:-h], 1e-12))
        return mu + 0.12 * y_from_px

    def _full_leaky_pipeline(px: np.ndarray) -> np.ndarray:
        y_from_px = np.log(np.maximum(px[h:], 1e-12) / np.maximum(px[:-h], 1e-12))
        raw = mu + 0.12 * y_from_px
        slope, intercept = np.polyfit(raw, y_from_px, 1)
        return intercept + slope * raw

    def _leaky_batch_fn(ws: list[np.ndarray]) -> np.ndarray:
        means = np.array([float(np.mean(w)) for w in ws], dtype=np.float64)
        batch_mean = float(np.mean(means))
        return 0.75 * means + 0.25 * batch_mean

    # Audit pure target-peeking (no OLS) on raw prices: catches (cutoff - H, cutoff] horizon lookahead
    pure_audit = non_monotonic_future_corruption_test(
        _pure_target_leaker, close_path, cutoff_idx=n // 2, seed=42
    )
    assert pure_audit["max_abs_diff"] > 1e-3, f"Pure target leaker missed: {pure_audit}"

    # Audit the exact pipeline producing b6.yhat (target-peeking + full-sample OLS) on raw prices
    fut_audit = non_monotonic_future_corruption_test(
        _full_leaky_pipeline, close_path, cutoff_idx=n // 2, seed=42
    )
    assert fut_audit["max_abs_diff"] > 1e-3, f"Full leaky pipeline missed: {fut_audit}"

    sample_windows = [y[i * 32 : (i + 1) * 32] for i in range(16)]
    batch_audit = cross_window_perturbation_test(
        _leaky_batch_fn, sample_windows, perturb_indices=(1, -1), target_index=0, scale_mult=10.0
    )
    assert batch_audit["max_abs_diff"] > 1e-4, f"Batch leaker missed: {batch_audit}"

    yhat_leak = _full_leaky_pipeline(close_path)
    resid_sd_lk = float(np.std(y - yhat_leak))
    scale_lk = resid_sd_lk * (eps_sd / max(float(np.mean(eps_sd)), 1e-6))
    q_leak = _student_t_quantiles_matrix(
        yhat_leak, scale_lk, df=float(dgp.get("df", 5.0)) + 3.0, quantiles=quantiles
    )
    b6 = ForecastBundle(
        name="6_SubtleLookaheadLeaker",
        y=y,
        yhat=yhat_leak,
        sigma=sigma,
        horizon=h,
        q_mat=q_leak,
        quantiles=quantiles,
        q_ref=q_ref,
        target_mode="unconditional",
        mutant_max_diff=float(fut_audit["max_abs_diff"]),
        batch_max_diff=float(batch_audit["max_abs_diff"]),
        cost_bps=cost_bps,
    )

    # 7. Single-Offset Multiple-Testing Snooper (passes P1, P2, P3, SingleOffset_Sharpe; fails ONLY P4!)
    yhat_snoop, trial_mat = _build_snooped_trial_matrix(
        y=y,
        sigma=sigma,
        base_pred=0.65 * mu,
        horizon=h,
        n_trials=120,
        cost_bps=cost_bps,
        rng=rng,
    )
    std_snoop = float(np.std(yhat_snoop))
    std_mu = float(np.std(mu))
    if std_snoop > 1e-12:
        yhat_snoop = yhat_snoop * (std_mu / std_snoop)
    q_snoop = _student_t_quantiles_matrix(
        yhat_snoop, eps_sd, df=float(dgp.get("df", 5.0)) + 3.0, quantiles=quantiles
    )
    b7 = ForecastBundle(
        name="7_SingleOffsetSnooper",
        y=y,
        yhat=yhat_snoop,
        sigma=sigma,
        horizon=h,
        q_mat=q_snoop,
        quantiles=quantiles,
        q_ref=q_ref,
        target_mode="unconditional",
        n_trials=120,
        trial_returns_matrix=trial_mat,
        cost_bps=cost_bps,
    )

    # 8. Miscalibrated / Crossing Risk Cone (honest mean + broken tails => fails ONLY P2!)
    q_bad = mu[:, None] + 0.35 * (q_oracle - mu[:, None])
    cross_idx = np.arange(0, n, 15)
    q25_tmp = q_bad[cross_idx, 1].copy()
    q_bad[cross_idx, 1] = q_bad[cross_idx, 3]
    q_bad[cross_idx, 3] = q25_tmp
    b8 = ForecastBundle(
        name="8_MiscalibratedRiskCone",
        y=y,
        yhat=mu,
        sigma=sigma,
        horizon=h,
        q_mat=q_bad,
        quantiles=quantiles,
        q_ref=q_ref,
        target_mode="unconditional",
        cost_bps=cost_bps,
    )

    # 9. Honest Oracle Mean (unconditional mode — MUST PASS ALL 4 PILLARS)
    b9 = ForecastBundle(
        name="9_HonestOracleMean",
        y=y,
        yhat=mu,
        sigma=sigma,
        horizon=h,
        q_mat=q_oracle,
        quantiles=quantiles,
        q_ref=q_ref,
        target_mode="unconditional",
        cost_bps=cost_bps,
    )

    # 10. Honest Two-Pillar Actionable Target (p_pos * theta^+ / theta^- — MUST PASS ALL 4 PILLARS)
    y_act = np.asarray(dgp["y_actionable"], dtype=np.float64)
    p_pos = np.asarray(dgp["p_pos_oracle"], dtype=np.float64)
    b10 = ForecastBundle(
        name="10_HonestTwoPillarActionable",
        y=y,
        yhat=y_act,
        sigma=sigma,
        horizon=h,
        q_mat=q_oracle,
        quantiles=quantiles,
        q_ref=q_ref,
        p_pos=p_pos,
        target_mode="actionable",
        cost_bps=cost_bps,
    )

    # 11. Tiny-Shrunk Actionable Gamer (honest p_pos & q_oracle, 0.05*y_act => fails ONLY P3 DV_cap/DV_tiny!)
    b11 = ForecastBundle(
        name="11_TinyActionable",
        y=y,
        yhat=0.05 * y_act,
        sigma=sigma,
        horizon=h,
        q_mat=q_oracle,
        quantiles=quantiles,
        q_ref=q_ref,
        p_pos=p_pos,
        target_mode="actionable",
        cost_bps=cost_bps,
    )

    # 12. Overshoot Actionable Gamer (honest p_pos & q_oracle, 6.0*y_act => fails ONLY P3 DV_over > 0.30!)
    b12 = ForecastBundle(
        name="12_OvershootActionable",
        y=y,
        yhat=6.0 * y_act,
        sigma=sigma,
        horizon=h,
        q_mat=q_oracle,
        quantiles=quantiles,
        q_ref=q_ref,
        p_pos=p_pos,
        target_mode="actionable",
        cost_bps=cost_bps,
    )

    return [b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12]
