"""Unit and property tests for exact 3-way DV decomposition and Theorem 1."""

from __future__ import annotations

import numpy as np

from anti_tiny_eval import (
    capture_profile_curve,
    dv_decomposition_hac_test,
    dv_decomposition_metrics,
    pointwise_decomposition,
    simulate_gaussian_signal_dgp,
    theorem1_gaussian_analytical,
)


def test_pointwise_da_and_dv_identities_exact() -> None:
    rng = np.random.default_rng(7)
    y = rng.normal(0.0, 0.03, size=500)
    # Cover opposite sign, tiny, exact match, huge overshoot, and exact zero
    yhat = rng.normal(0.0, 0.05, size=500)
    yhat[:10] = 0.0
    yhat[10:20] = y[10:20]
    yhat[20:30] = 1e-4 * np.sign(y[20:30])
    yhat[30:40] = 8.0 * y[30:40]
    sigma = np.full_like(y, 0.03)

    pw = pointwise_decomposition(y, yhat, sigma=sigma)

    assert np.allclose(
        pw["same_sign"], pw["x_cap"] + pw["d_tiny"] + pw["d_over"], atol=1e-12
    )
    assert np.allclose(
        pw["dv_total"], pw["dv_cap"] + pw["dv_tiny"] + pw["dv_over"], atol=1e-12
    )
    assert np.allclose(
        pw["dv_total_z"],
        pw["dv_cap_z"] + pw["dv_tiny_z"] + pw["dv_over_z"],
        atol=1e-12,
    )
    assert np.all(pw["x_cap"] >= 0.0) and np.all(pw["x_cap"] <= 1.0 + 1e-12)
    assert np.all(pw["d_tiny"] >= 0.0) and np.all(pw["d_over"] >= 0.0)


def test_shares_sum_to_one_and_zero_gets_no_credit() -> None:
    y = np.array([0.05, -0.04, 0.03, -0.02, 0.01])
    yhat_zero = np.zeros_like(y)
    m_zero = dv_decomposition_metrics(y, yhat_zero)
    assert m_zero["da"] == 0.0
    assert m_zero["dv_total"] == 0.0
    assert m_zero["auc_cap"] == 0.0

    yhat_mix = np.array([0.005, -0.10, -0.02, -0.02, 0.03])
    m_mix = dv_decomposition_metrics(y, yhat_mix)
    total_share = (
        m_mix["dv_capture_share"]
        + m_mix["dv_tiny_illusion_share"]
        + m_mix["dv_overshoot_share"]
    )
    assert np.isclose(total_share, 1.0, atol=1e-12)


def test_layer_cake_integral_matches_mean_x() -> None:
    rng = np.random.default_rng(19)
    y = rng.normal(0.0, 0.03, size=4000)
    yhat = 0.6 * y + rng.normal(0.0, 0.025, size=4000)
    sigma = np.full_like(y, 0.03)

    prof = capture_profile_curve(y, yhat, sigma=sigma, tau=0.8)
    assert prof["n_events"] > 500
    assert abs(prof["auc_trapezoid"] - prof["auc_layer_cake"]) < 0.015
    assert np.all(np.diff(prof["curve"]) <= 1e-12)  # monotonically non-increasing


def test_dv_scale_invariance_vs_decomposition() -> None:
    rng = np.random.default_rng(23)
    y = rng.normal(0.0, 0.03, size=2000)
    yhat_full = 0.8 * y + rng.normal(0.0, 0.01, size=2000)
    yhat_tiny = 0.01 * yhat_full

    m_full = dv_decomposition_metrics(y, yhat_full)
    m_tiny = dv_decomposition_metrics(y, yhat_tiny)

    # Classic Blaskowitz-Herwartz DV is identically invariant to positive scaling
    assert np.isclose(m_full["dv_total"], m_tiny["dv_total"], atol=1e-12)
    assert np.isclose(m_full["da"], m_tiny["da"], atol=1e-12)

    # 3-way decomposition immediately catches the 0.01x shrinkage
    assert m_tiny["dv_capture_share"] < 0.03
    assert m_tiny["dv_tiny_illusion_share"] > 0.97
    assert m_full["dv_capture_share"] > 0.60


def test_dv_hac_paired_test_detects_tiny_shrinkage() -> None:
    rng = np.random.default_rng(31)
    y = rng.normal(0.0, 0.03, size=800)
    yhat_full = 0.7 * y + rng.normal(0.0, 0.015, size=800)
    yhat_tiny = 0.05 * yhat_full

    res = dv_decomposition_hac_test(y, yhat_tiny, yhat_full, nlags=2)
    assert res["dv_total"]["t_stat"] == 0.0
    assert res["dv_cap"]["t_stat"] > 10.0
    assert res["dv_cap"]["p_value"] < 1e-6
    assert res["dv_tiny"]["t_stat"] < -10.0


def test_theorem1_analytical_matches_monte_carlo() -> None:
    r2 = 0.04
    z_target = 2.0
    half_band = 0.08
    n_mc = 1_500_000

    ana = theorem1_gaussian_analytical(
        r2=r2, z_abs=z_target, u_low=0.40, u_high=2.00, tiny_cut=0.25, noise_dispersion_r=1.0
    )
    # Sanity check against hand-derived Theorem 1 numbers
    assert ana["oracle_real_hit_prob"] < 0.002
    assert 0.60 < ana["oracle_tiny_false_hit_prob"] < 0.68
    assert 0.19 < ana["noise_real_hit_prob"] < 0.24
    assert 0.17 < ana["noise_tiny_false_hit_prob"] < 0.22

    # Direct conditional Monte Carlo draw: verify mu | (|y| ~ z*sigma_y) matches analytical
    rng = np.random.default_rng(101)
    sigma_y = 0.03
    dgp = simulate_gaussian_signal_dgp(n=n_mc, r2=r2, sigma_y=sigma_y, seed=101)
    y = dgp["y"]
    mu = dgp["mu_oracle"]
    z = np.abs(y) / sigma_y
    band = (z >= z_target - half_band) & (z <= z_target + half_band)
    assert int(np.sum(band)) > 15000

    yb = y[band]
    mub = mu[band]
    noise = rng.normal(0.0, sigma_y, size=len(yb))

    c_oracle = mub / yb
    c_noise = noise / yb

    mc_oracle_rh = float(np.mean((c_oracle >= 0.40) & (c_oracle <= 2.00)))
    mc_oracle_tiny = float(np.mean((c_oracle > 0.0) & (c_oracle < 0.25)))
    mc_noise_rh = float(np.mean((c_noise >= 0.40) & (c_noise <= 2.00)))
    mc_noise_tiny = float(np.mean((c_noise > 0.0) & (c_noise < 0.25)))

    assert abs(mc_oracle_rh - ana["oracle_real_hit_prob"]) < 0.012
    assert abs(mc_oracle_tiny - ana["oracle_tiny_false_hit_prob"]) < 0.012
    assert abs(mc_noise_rh - ana["noise_real_hit_prob"]) < 0.012
    assert abs(mc_noise_tiny - ana["noise_tiny_false_hit_prob"]) < 0.012
