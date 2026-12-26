"""Tests for multi-offset utility schedules, DSR, and CSCV PBO."""

from __future__ import annotations

import numpy as np

from anti_tiny_eval import (
    cscv_pbo,
    deflated_sharpe_ratio,
    multi_offset_strategy_metrics,
    two_half_ic_consistency,
)


def test_multi_offset_matches_single_when_horizon_is_one() -> None:
    rng = np.random.default_rng(9)
    y = rng.normal(0.001, 0.02, size=250)
    yhat = 0.5 * y + rng.normal(0.0, 0.02, size=250)
    sigma = np.full_like(y, 0.02)

    mo1 = multi_offset_strategy_metrics(y, yhat, sigma, horizon=1, cost_bps=4.0)
    assert mo1["min_offset_net_sharpe"] == mo1["max_offset_net_sharpe"]
    assert mo1["mean_net_sharpe"] == mo1["offset0_net_sharpe"]

    mo5 = multi_offset_strategy_metrics(y, yhat, sigma, horizon=5, cost_bps=4.0)
    assert len(mo5["per_offset"]) == 5
    assert sum(int(d["n_trades"]) for d in mo5["per_offset"]) == 250


def test_dsr_monotonically_decreases_with_trials() -> None:
    rng = np.random.default_rng(11)
    r = rng.normal(0.002, 0.02, size=300)
    sr_obs = float(np.mean(r) / np.std(r, ddof=1) * np.sqrt(50.4))
    d5 = deflated_sharpe_ratio(sr_obs, r, n_trials=5, annualisation=50.4, effective_n=300)
    d50 = deflated_sharpe_ratio(sr_obs, r, n_trials=50, annualisation=50.4, effective_n=300)
    d500 = deflated_sharpe_ratio(sr_obs, r, n_trials=500, annualisation=50.4, effective_n=300)
    assert d5 > d50 > d500


def test_cscv_pbo_noise_vs_true_alpha() -> None:
    rng = np.random.default_rng(21)
    noise_mat = rng.normal(0.0, 0.02, size=(240, 20))
    pbo_noise = cscv_pbo(noise_mat, n_blocks=8)
    assert pbo_noise > 0.35

    alpha_mat = rng.normal(0.0, 0.02, size=(240, 20))
    alpha_mat[:, 0] += 0.015  # Strong persistent alpha in model 0
    pbo_alpha = cscv_pbo(alpha_mat, n_blocks=8)
    assert pbo_alpha < 0.10


def test_two_half_ic_consistency() -> None:
    rng = np.random.default_rng(77)
    y = rng.normal(0.0, 0.03, size=400)
    yhat_good = 0.3 * y + rng.normal(0.0, 0.03, size=400)
    yhat_flip = np.concatenate([0.4 * y[:200], -0.4 * y[200:]])
    assert two_half_ic_consistency(y, yhat_good)["both_positive"] is True
    assert two_half_ic_consistency(y, yhat_flip)["both_positive"] is False
