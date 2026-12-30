"""Unit and property tests for v1.1.0 upgrades: Propositions 4-5, Tier-0 hinge & proper scoring."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import optimize, stats

from anti_tiny_eval import (
    binary_brier_and_logloss,
    black_box_batch_hinge_test,
    christoffersen_cc_test,
    crps_from_quantiles,
    crps_skill,
    czar_loss_and_derivatives,
    hurdle_two_pillar_score,
    pksl_correlated_beta,
    pksl_czar_loss_and_derivatives,
    pksl_initial_bayes_slope,
    pointwise_decomposition,
    power_capture_optimal_scale,
    simulate_gaussian_signal_dgp,
)
from anti_tiny_eval.dv_decomposition import _classify_shrinkage_regime


def test_shrinkage_regime_overshoot_threshold_aligned_to_030() -> None:
    assert _classify_shrinkage_regime(corr=0.10, dispersion_ratio=1.2, mz_beta=0.8, dv_overshoot_share=0.35) == "OVER_DISPERSED"
    assert _classify_shrinkage_regime(corr=0.10, dispersion_ratio=1.2, mz_beta=0.8, dv_overshoot_share=0.25) == "RATIONAL_BAYES"


def test_proposition4_power_capture_optimal_scale_normal_and_student_t() -> None:
    n0 = power_capture_optimal_scale(p=1.0, dist="normal", tau=0.0)
    assert abs(n0["kappa_star"] - 1.246859) < 1e-4
    assert abs(n0["expected_power_capture"] - 0.264894) < 1e-4
    assert n0["hazard_at_opt"] > 1.0
    assert abs(n0["theta_pos_zero_snr"] - math.sqrt(2.0 / math.pi)) < 1e-5
    assert n0["kappa_star"] > n0["theta_pos_zero_snr"]

    n1 = power_capture_optimal_scale(p=1.0, dist="normal", tau=1.0)
    assert abs(n1["kappa_star"] - 1.528023) < 1e-4
    assert abs(n1["expected_power_capture"] - 0.609200) < 1e-4
    assert n1["hazard_at_opt"] > 1.0

    t0 = power_capture_optimal_scale(p=1.0, dist="student_t", df=5.0, tau=0.0)
    t1 = power_capture_optimal_scale(p=1.0, dist="student_t", df=5.0, tau=1.0)
    assert abs(t0["kappa_star"] - 1.1555) < 1e-3
    assert abs(t1["kappa_star"] - 1.5711) < 1e-3
    assert t0["hazard_at_opt"] > 1.0 and t1["hazard_at_opt"] > 1.0


def test_proposition4_bimodal_local_minimum_counterexample() -> None:
    # F = 0.9 * delta_1 + 0.1 * delta_9 => E[DV_cap(Y, x)] = 0.9/x + 0.1*x on [1, 9]
    y_pts = np.array([1.0, 9.0], dtype=np.float64)
    w_pts = np.array([0.9, 0.1], dtype=np.float64)

    def exp_dv_cap(x: float) -> float:
        pw = pointwise_decomposition(y_pts, np.full_like(y_pts, x))
        return float(np.dot(w_pts, pw["dv_cap"]))

    assert math.isclose(exp_dv_cap(1.0), 1.0, abs_tol=1e-12)
    assert math.isclose(exp_dv_cap(9.0), 1.0, abs_tol=1e-12)
    # Interior FOC root x = 3.0 is a strict local minimum (0.60 < 1.00)
    assert math.isclose(exp_dv_cap(3.0), 0.6, abs_tol=1e-12)
    assert exp_dv_cap(3.0) < exp_dv_cap(2.5) and exp_dv_cap(3.0) < exp_dv_cap(3.5)


def test_proposition4_low_snr_oracle_two_pillar_loses_to_coinflip_1sig() -> None:
    dgp = simulate_gaussian_signal_dgp(n=300_000, r2=0.01, sigma_y=1.0, seed=404)
    y = dgp["y"]
    mu = dgp["mu_oracle"]
    p_pos = dgp["p_pos_oracle"]
    th_pos = dgp["theta_pos_oracle"]
    th_neg = dgp["theta_neg_oracle"]
    y_2p = np.where(p_pos >= 0.5, th_pos, th_neg)
    sigma = np.ones_like(y)
    evt = np.abs(y) >= 1.0

    rng = np.random.default_rng(405)
    coin_1sig = rng.choice([-1.0, 1.0], size=len(y)) * 1.0

    dv_2p = float(np.mean(pointwise_decomposition(y[evt], y_2p[evt], sigma=sigma[evt])["dv_cap_z"]))
    dv_cf = float(np.mean(pointwise_decomposition(y[evt], coin_1sig[evt], sigma=sigma[evt])["dv_cap_z"]))
    assert 0.44 < dv_2p < 0.48
    assert 0.485 < dv_cf < 0.515
    assert dv_cf > dv_2p


def test_proposition5_pksl_derivatives_kink_and_symmetry() -> None:
    z_true = np.array([0.0, 0.0, 1.5, 1.5, -2.0, -2.0, 0.8, -0.8])
    z_pred = np.array([-1.2, 1.2, 0.2, 2.8, -0.5, -3.5, -1.0, 1.0])
    eps = 1e-5

    loss, grad, hess = pksl_czar_loss_and_derivatives(z_true, z_pred, alpha=0.3)
    loss_p, grad_p, _ = pksl_czar_loss_and_derivatives(z_true, z_pred + eps, alpha=0.3)
    loss_m, grad_m, _ = pksl_czar_loss_and_derivatives(z_true, z_pred - eps, alpha=0.3)
    fd_grad = (loss_p - loss_m) / (2.0 * eps)
    fd_hess = (grad_p - grad_m) / (2.0 * eps)

    assert np.allclose(grad, fd_grad, atol=1e-5)
    assert np.allclose(hess, fd_hess, atol=1e-5)
    assert np.all(hess > 0.0)
    # Exact symmetry at z_true == 0
    assert math.isclose(float(loss[0]), float(loss[1]), abs_tol=1e-12)
    assert math.isclose(float(grad[0]), -float(grad[1]), abs_tol=1e-12)

    # First-derivative jump across z_pred = z_true equals 1 - b_eff(z)
    z0 = np.array([1.5])
    beta = pksl_correlated_beta(0.3)
    b_eff = 1.0 / (1.0 + beta * 1.5)
    _, g_left, _ = pksl_czar_loss_and_derivatives(z0, z0 - 1e-6, alpha=0.3, beta=beta)
    _, g_right, _ = pksl_czar_loss_and_derivatives(z0, z0 + 1e-6, alpha=0.3, beta=beta)
    assert abs((float(g_right[0]) - float(g_left[0])) - (1.0 - b_eff)) < 1e-5


def _bayes_opt_z(mu: float, sd: float, loss_fn) -> float:
    from scipy import integrate

    def exp_grad(zh: float) -> float:
        def integrand(z: float) -> float:
            _, g, _ = loss_fn(np.array([z], dtype=np.float64), np.array([zh], dtype=np.float64))
            return float(g[0] * stats.norm.pdf(z, loc=mu, scale=sd))

        # Split at exact possible kinks z=0 and z=zh for full adaptive quadrature accuracy
        pts = sorted({p for p in (0.0, zh) if mu - 8.0 * sd < p < mu + 8.0 * sd})
        val, _ = integrate.quad(
            integrand,
            mu - 8.0 * sd,
            mu + 8.0 * sd,
            points=pts,
            epsabs=1e-12,
            epsrel=1e-10,
            limit=200,
        )
        return float(val)

    return float(optimize.brentq(exp_grad, -1.0, 2.0, xtol=1e-11))


def test_proposition5_smooth_2mu_ceiling_vs_pksl_slope() -> None:
    mu_small = 1e-4
    # Smooth C^{1,1} (piecewise-C^2) surrogate: continuous zero gradient and branch Hessians at e -> 0-/+
    _, g_lr, h_lr = czar_loss_and_derivatives(
        np.array([1.5, 1.5]),
        np.array([1.5 - 1e-9, 1.5 + 1e-9]),
        beta=10.0,
        delta=1.5,
        eps_div=0.05,
    )
    assert abs(g_lr[0]) < 1e-8 and abs(g_lr[1]) < 1e-8
    assert abs(h_lr[0] - 1.05) < 1e-9
    assert abs(h_lr[1] - (1.05 / (1.0 + 10.0 * 1.5))) < 1e-9
    # Symmetric strictly positive Pseudo-Huber + quadratic floor at z = 0
    l0, g0, h0 = czar_loss_and_derivatives(
        np.array([0.0, 0.0, 0.0]),
        np.array([-2.0, 0.0, 2.0]),
        beta=10.0,
        delta=1.5,
        eps_div=0.05,
    )
    assert l0[0] > 0.0 and l0[1] == 0.0 and abs(l0[0] - l0[2]) < 1e-12
    assert abs(g0[0] + g0[2]) < 1e-12 and g0[2] > 0.0 and abs(g0[1]) < 1e-12
    assert h0[0] > 0.05 and h0[1] == 1.05 and abs(h0[0] - h0[2]) < 1e-12
    # Unit local slope at mu -> 0 and strictly below 2*mu across (delta, beta)
    for delta, beta in ((1.5, 3.0), (1.5, 30.0), (0.1, 30.0)):
        zh_small = _bayes_opt_z(
            mu_small,
            1.0,
            lambda z, zh, d=delta, b=beta: czar_loss_and_derivatives(z, zh, beta=b, delta=d, eps_div=0.05),
        )
        assert abs(zh_small / mu_small - 1.0) < 2e-2

    for delta, beta, ed in ((1.5, 30.0, 0.05), (0.1, 30.0, 0.005), (1e-3, 1e8, 1e-6)):
        mu = 0.10
        sd = math.sqrt(0.99)
        zh = _bayes_opt_z(
            mu,
            sd,
            lambda z, zh, d=delta, b=beta, e=ed: czar_loss_and_derivatives(z, zh, beta=b, delta=d, eps_div=e),
        )
        assert 0.0 < zh < 2.0 * mu

    # Exact kinked PKSL CZAR: slope matches analytical integral and exceeds 2.0 at alpha=0.3
    for alpha, expected in ((1.0, 1.7687), (0.3, 3.1193)):
        theo = pksl_initial_bayes_slope(alpha=alpha)
        assert abs(theo - expected) < 5e-4
        zh_pk = _bayes_opt_z(
            mu_small,
            1.0,
            lambda z, zh, a=alpha: pksl_czar_loss_and_derivatives(z, zh, alpha=a),
        )
        assert abs((zh_pk / mu_small) - theo) < 5e-3
    assert pksl_initial_bayes_slope(alpha=0.3) > 2.0


def test_black_box_batch_hinge_catches_leaker_and_ignores_staleness() -> None:
    rng = np.random.default_rng(123)
    n = 1536  # 24 full batches of 64
    b_size = 64
    h = 5
    sigma = np.ones(n, dtype=np.float64)

    # 1. Synthetic contiguous batch leaker: sees m_H(j) = min(H, B - 1 - j) future daily steps
    r = rng.normal(0.0, 1.0 / math.sqrt(h), size=n + h)
    y = np.array([float(np.sum(r[t + 1 : t + 1 + h])) for t in range(n)], dtype=np.float64)
    yhat_leak = np.empty(n, dtype=np.float64)
    for t in range(n):
        j = t % b_size
        m_fut = min(h, b_size - 1 - j)
        yhat_leak[t] = 0.85 * float(np.sum(r[t + 1 : t + 1 + m_fut]))

    res_leak = black_box_batch_hinge_test(y, yhat_leak, sigma, horizon=h, n_perm=300, seed=42)
    assert res_leak["flagged_leak"] is True
    assert res_leak["detected_batch_size"] == 64
    assert res_leak["p_value"] <= 0.02

    # 2. Causal walk-forward linear staleness drift across j=0..63 (zero future leak!)
    n_s = 3200  # 50 folds of 64
    sigma_s = np.ones(n_s, dtype=np.float64)
    j_pos = np.arange(n_s) % b_size
    err_sd = np.sqrt(1.0 + (j_pos + h) * (0.25 ** 2))
    y_s = rng.normal(0.0, err_sd)
    yhat_stale = np.zeros(n_s, dtype=np.float64)
    res_stale = black_box_batch_hinge_test(y_s, yhat_stale, sigma_s, horizon=h, n_perm=300, seed=42)
    assert res_stale["flagged_leak"] is False


def test_trapezoidal_crps_cct_christoffersen_and_hurdle_score() -> None:
    rng = np.random.default_rng(77)
    y = rng.normal(0.0, 0.03, size=3000)
    qs = (0.10, 0.25, 0.50, 0.75, 0.90)
    z = stats.norm.ppf(qs)
    q_good = np.tile((0.03 * z)[None, :], (len(y), 1))
    q_wide = np.tile((0.09 * z)[None, :], (len(y), 1))

    assert crps_from_quantiles(y, q_good, qs, quadrature="trapezoidal") < crps_from_quantiles(
        y, q_wide, qs, quadrature="trapezoidal"
    )
    assert crps_skill(y, q_good, q_wide, qs, quadrature="trapezoidal") > 0.0
    # Unsorted quantile order must produce identical value
    perm = [4, 2, 0, 3, 1]
    assert math.isclose(
        crps_from_quantiles(y, q_good, qs, quadrature="trapezoidal"),
        crps_from_quantiles(y, q_good[:, perm], tuple(qs[i] for i in perm), quadrature="trapezoidal"),
        abs_tol=1e-12,
    )

    # CCT Christoffersen: clean overlapped passes; single-offset violation caught more strongly than mean_lr
    base = (rng.random(400) < 0.80).astype(np.int64)
    _, p_clean = christoffersen_cc_test(np.repeat(base, 5), alpha=0.20, step=5, combination="cct")
    assert p_clean > 0.05

    hits_bad_off0 = (rng.random(1000) < 0.80).astype(np.int64)
    hits_bad_off0[0::5] = (rng.random(200) < 0.55).astype(np.int64)
    _, p_mean = christoffersen_cc_test(hits_bad_off0, alpha=0.20, step=5, combination="mean_lr")
    _, p_cct = christoffersen_cc_test(hits_bad_off0, alpha=0.20, step=5, combination="cct")
    assert p_cct < p_mean and p_cct < 1e-4

    # Binary Brier with explicit causal p_prior
    p_pr = np.full(len(y), 0.50)
    yb = (y > 0.0).astype(float)
    b_res = binary_brier_and_logloss(yb, p_pr, p_prior=p_pr)
    assert math.isclose(b_res["brier_skill"], 0.0, abs_tol=1e-12)

    # Hurdle two-pillar score strictly minimized by true (p, theta+, theta-) under exogenous sigma
    dgp = simulate_gaussian_signal_dgp(n=200_000, r2=0.04, sigma_y=0.03, seed=91)
    yh = dgp["y"]
    p0 = dgp["p_pos_oracle"]
    tp0 = dgp["theta_pos_oracle"]
    tn0 = dgp["theta_neg_oracle"]
    sig_ex = np.full_like(yh, 0.03)
    s_opt = hurdle_two_pillar_score(yh, p0, tp0, tn0, sig_ex)["hurdle_total"]
    assert hurdle_two_pillar_score(yh, np.clip(p0 + 0.05, 1e-4, 1 - 1e-4), tp0, tn0, sig_ex)["hurdle_total"] > s_opt
    assert hurdle_two_pillar_score(yh, p0, tp0 * 1.15, tn0, sig_ex)["hurdle_total"] > s_opt
    assert hurdle_two_pillar_score(yh, p0, tp0, tn0 * 0.85, sig_ex)["hurdle_total"] > s_opt
    with pytest.raises(ValueError):
        hurdle_two_pillar_score(yh[:10], p0[:10], tp0[:10], tn0[:10], np.zeros(10))
