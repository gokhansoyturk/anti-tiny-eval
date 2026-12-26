"""Tests for proper scoring rules, FZ0 strict consistency, and dispersion-matched DM."""

from __future__ import annotations

import numpy as np
from scipy import stats

from anti_tiny_eval import (
    binary_brier_and_logloss,
    christoffersen_cc_test,
    crps_from_quantiles,
    crps_skill,
    diebold_mariano_hac_test,
    dispersion_matched_dm_test,
    fz0_loss,
    lins_concordance_correlation,
    winkler_interval_score,
)


def test_fz0_loss_strictly_consistent_for_gaussian_var_es() -> None:
    rng = np.random.default_rng(123)
    sigma = 0.03
    alpha = 0.05
    y = rng.normal(0.0, sigma, size=200000)

    z_a = float(stats.norm.ppf(alpha))
    true_var = z_a * sigma
    true_es = -float(stats.norm.pdf(z_a) / alpha) * sigma

    base_score = fz0_loss(y, np.full_like(y, true_var), np.full_like(y, true_es), alpha=alpha)

    perturbations = [
        (true_var * 0.80, true_es),
        (true_var * 1.25, true_es),
        (true_var, true_es * 0.80),
        (true_var, true_es * 1.25),
        (true_var * 0.85, true_es * 0.85),
        (true_var * 1.20, true_es * 1.20),
    ]
    for v_p, e_p in perturbations:
        alt_score = fz0_loss(y, np.full_like(y, v_p), np.full_like(y, e_p), alpha=alpha)
        assert alt_score > base_score


def test_crps_winkler_and_brier_ordering() -> None:
    rng = np.random.default_rng(42)
    y = rng.normal(0.0, 0.03, size=3000)
    qs = (0.10, 0.25, 0.50, 0.75, 0.90)
    z = stats.norm.ppf(qs)
    q_good = np.tile((0.03 * z)[None, :], (len(y), 1))
    q_wide = np.tile((0.09 * z)[None, :], (len(y), 1))

    assert crps_from_quantiles(y, q_good, qs) < crps_from_quantiles(y, q_wide, qs)
    assert crps_skill(y, q_good, q_wide, qs) > 0.0
    assert winkler_interval_score(y, q_good[:, 0], q_good[:, -1], 0.20) < winkler_interval_score(
        y, q_wide[:, 0], q_wide[:, -1], 0.20
    )

    p_const = np.full_like(y, float(np.mean(y > 0.0)))
    p_bad = np.where(y > 0.0, 0.25, 0.75)
    assert binary_brier_and_logloss((y > 0.0).astype(float), p_const)["brier_skill"] < 1e-6
    assert binary_brier_and_logloss((y > 0.0).astype(float), p_bad)["brier_skill"] < 0.0


def test_dispersion_matched_dm_kills_zero_skill_shrinkage_illusion() -> None:
    rng = np.random.default_rng(55)
    n = 10000
    y = rng.normal(0.0, 0.03, size=n)
    # Two zero-skill forecasts with vastly different dispersion ratios
    yhat_a_shrunk = rng.normal(0.0, 0.05 * 0.03, size=n)
    yhat_b_unshrunk = rng.normal(0.0, 0.80 * 0.03, size=n)

    # Naive DM strongly favors shrunk model A (loss_b - loss_a > 0 => dm_stat > 0)
    raw_dm, raw_p = diebold_mariano_hac_test((y - yhat_b_unshrunk) ** 2, (y - yhat_a_shrunk) ** 2, nlags=1)
    assert raw_dm > 30.0
    assert raw_p < 1e-6

    # Dispersion-matched DM strips out shrinkage cleanly
    dm_res = dispersion_matched_dm_test(y, yhat_b_unshrunk, yhat_a_shrunk, nlags=1)
    assert abs(float(dm_res["dm_stat"])) < 2.5
    assert abs(float(dm_res["corr_a"])) < 0.03
    assert abs(float(dm_res["corr_b"])) < 0.03

    # Degenerate constant zero cannot beat an active model after matching
    dm_zero = dispersion_matched_dm_test(y, np.zeros_like(y), 0.1 * y + rng.normal(0.0, 0.02, size=n))
    assert bool(dm_zero["degenerate_a"]) is True
    assert float(dm_zero["dm_stat"]) > 2.0


def test_christoffersen_step_aware_and_ccc() -> None:
    rng = np.random.default_rng(88)
    # Independent Bernoulli(0.80) hits repeated in blocks to emulate overlapping MA(4)
    base = (rng.random(400) < 0.80).astype(np.int64)
    overlapped = np.repeat(base, 5)
    _, p_naive = christoffersen_cc_test(overlapped, alpha=0.20, step=1)
    _, p_step = christoffersen_cc_test(overlapped, alpha=0.20, step=5)
    assert p_naive < 1e-4
    assert p_step > 0.05

    y = rng.normal(0.0, 0.03, size=1000)
    assert lins_concordance_correlation(y, 0.05 * y) < 0.12
    assert lins_concordance_correlation(y, y) > 0.999
