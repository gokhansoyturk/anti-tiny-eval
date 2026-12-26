"""Tests for mutant/batch leakage auditing and full red-team pillar ablation."""

from __future__ import annotations

import numpy as np

from anti_tiny_eval import (
    batch_independence_test,
    build_red_team_suite,
    causal_ewma_horizon_vol,
    cross_window_perturbation_test,
    evaluate_four_pillar_protocol,
    mutant_future_corruption_test,
    non_monotonic_future_corruption_test,
    run_protocol_ablation,
    simulate_red_team_dgp,
)


def test_mutant_future_corruption_causal_vs_leaky() -> None:
    rng = np.random.default_rng(3)
    returns = rng.normal(0.0, 0.012, size=300)

    clean_res = mutant_future_corruption_test(
        lambda x: causal_ewma_horizon_vol(x, horizon=5, decay=0.94, min_init=20),
        returns,
        cutoff_idx=200,
    )
    assert clean_res["passed"] is True
    assert clean_res["max_abs_diff"] == 0.0

    # Full-sample z-score leaks future mean/std into history
    def leaky_zscore(x: np.ndarray) -> np.ndarray:
        return (x - np.mean(x)) / (np.std(x) + 1e-8)

    leak_res = mutant_future_corruption_test(leaky_zscore, returns, cutoff_idx=200)
    assert leak_res["passed"] is False
    assert leak_res["max_abs_diff"] > 1e-2


def test_non_monotonic_mutant_catches_rank_only_future_leaker() -> None:
    rng = np.random.default_rng(11)
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=200)))

    # Predicts 1 if final future bar exceeds the prior future bar (invariant to positive affine scaling!)
    def rank_sign_leaker(px: np.ndarray) -> np.ndarray:
        sig = 1.0 if px[-1] > px[-2] else -1.0
        return np.full(len(px), sig, dtype=np.float64)

    # Positive affine transform preserves ordering so affine test can miss it
    aff = mutant_future_corruption_test(rank_sign_leaker, prices, cutoff_idx=120, scale_mult=1.65, shift=0.10)
    assert aff["passed"] is True

    # Non-monotonic log-return inversion catches the rank/sign leak
    non_mono = non_monotonic_future_corruption_test(rank_sign_leaker, prices, cutoff_idx=120, seed=7)
    assert non_mono["passed"] is False
    assert non_mono["max_abs_diff"] > 0.5

    # Strictly causal EWMA passes non-monotonic test identically
    clean = non_monotonic_future_corruption_test(
        lambda x: causal_ewma_horizon_vol(np.diff(np.log(x), prepend=np.log(x[0])), horizon=5, decay=0.94, min_init=20),
        prices,
        cutoff_idx=120,
        seed=7,
    )
    assert clean["passed"] is True
    assert clean["max_abs_diff"] == 0.0


def test_batch_independence_independent_vs_cross_learning() -> None:
    rng = np.random.default_rng(5)
    windows = [rng.normal(loc=0.01 * i, scale=0.02, size=32) for i in range(10)]

    def clean_batch_fn(ws: list[np.ndarray]) -> np.ndarray:
        return np.array([float(np.mean(w)) for w in ws], dtype=np.float64)

    def leaky_cross_batch_fn(ws: list[np.ndarray]) -> np.ndarray:
        means = np.array([float(np.mean(w)) for w in ws], dtype=np.float64)
        return means - float(np.mean(means))

    def leaky_neighbor_fn(ws: list[np.ndarray]) -> np.ndarray:
        means = np.array([float(np.mean(w)) for w in ws], dtype=np.float64)
        out = means.copy()
        out[0] = 0.5 * means[0] + 0.5 * means[1]
        return out

    assert batch_independence_test(clean_batch_fn, windows)["passed"] is True
    leak = batch_independence_test(leaky_cross_batch_fn, windows)
    assert leak["passed"] is False
    assert leak["max_abs_diff"] > 1e-2

    cw_clean = cross_window_perturbation_test(clean_batch_fn, windows, perturb_indices=(1, -1))
    assert cw_clean["passed"] is True
    assert cw_clean["max_abs_diff"] == 0.0

    cw_global = cross_window_perturbation_test(leaky_cross_batch_fn, windows, perturb_indices=(1, -1))
    assert cw_global["passed"] is False
    assert cw_global["per_index_diffs"][1] > 1e-3
    assert cw_global["per_index_diffs"][9] > 1e-3

    cw_local = cross_window_perturbation_test(leaky_neighbor_fn, windows, perturb_indices=(1, -1))
    assert cw_local["passed"] is False
    assert cw_local["per_index_diffs"][1] > 1e-3
    assert cw_local["per_index_diffs"][9] == 0.0


def test_red_team_full_separation_and_every_pillar_non_redundant() -> None:
    dgp = simulate_red_team_dgp(n_days=2400, horizon=5, r2_weekly=0.055, seed=2026)
    suite = build_red_team_suite(dgp, seed=2026, cost_bps=4.0)

    ablation_table = {b.name: run_protocol_ablation(b) for b in suite}
    deceptive = [b.name for b in suite if not b.name.startswith(("9_", "10_"))]
    honest = [b.name for b in suite if b.name.startswith(("9_", "10_"))]
    assert len(deceptive) == 10
    assert len(honest) == 2

    # Full 4-pillar protocol must reject ALL 10 deceptive and accept BOTH honest models
    for name in deceptive:
        res = ablation_table[name]["Full"]
        assert res.passed is False, f"Deceptive model {name} slipped past Full protocol!"
    for name in honest:
        res = ablation_table[name]["Full"]
        assert res.passed is True, (
            f"Honest model {name} rejected: {res.pillar_reasons}"
        )

    # Exact pillar isolation: every leave-one-pillar-out ablation lets its targeted nemeses pass
    expected_exclusive = {
        "wo_P1_leakage": (["6_SubtleLookaheadLeaker"], "P1_leakage"),
        "wo_P2_proper": (["8_MiscalibratedRiskCone"], "P2_proper"),
        "wo_P3_capture": (
            ["2_TinyShrunkEpsilon", "11_TinyActionable", "12_OvershootActionable"],
            "P3_capture",
        ),
        "wo_P4_utility": (["7_SingleOffsetSnooper"], "P4_utility"),
    }
    by_name = {b.name: b for b in suite}
    for abl_key, (nemeses, sole_pillar) in expected_exclusive.items():
        slipped = sorted(nm for nm in deceptive if ablation_table[nm][abl_key].passed)
        assert slipped == sorted(nemeses), (
            f"Ablation {abl_key}: expected {sorted(nemeses)} to slip, got {slipped}"
        )
        for nemesis in nemeses:
            full_res = evaluate_four_pillar_protocol(by_name[nemesis])
            expected_flags = {p: (p != sole_pillar) for p in full_res.pillar_passed}
            assert full_res.pillar_passed == expected_flags, (
                f"{nemesis} failed wrong pillars: {full_res.pillar_passed}, "
                f"reasons={full_res.pillar_reasons}"
            )


def test_price_level_mutant_catches_pure_target_peeking_and_ols_leakers() -> None:
    dgp = simulate_red_team_dgp(n_days=600, horizon=5, r2_weekly=0.055, seed=2026)
    close_path = np.asarray(dgp["close_path"], dtype=np.float64)
    y = np.asarray(dgp["y"], dtype=np.float64)
    mu = np.asarray(dgp["mu_oracle"], dtype=np.float64)
    assert len(close_path) == len(y) + 5
    assert np.allclose(np.log(close_path[5:] / close_path[:-5]), y, atol=1e-12)

    # Pure target-peeking leaker (NO OLS): catches the (cutoff - H, cutoff] horizon boundary
    def pure_target_leaker(px: np.ndarray) -> np.ndarray:
        return mu + 0.12 * np.log(np.maximum(px[5:], 1e-12) / np.maximum(px[:-5], 1e-12))

    pure_res = non_monotonic_future_corruption_test(pure_target_leaker, close_path, cutoff_idx=300, seed=42)
    assert pure_res["passed"] is False
    assert pure_res["max_abs_diff"] > 1e-3

    # Causal baseline independent of future prices passes identically
    causal_res = non_monotonic_future_corruption_test(lambda px: mu.copy(), close_path, cutoff_idx=300, seed=42)
    assert causal_res["passed"] is True
    assert causal_res["max_abs_diff"] == 0.0

    # Built red-team 6_SubtleLookaheadLeaker triggers BOTH MutantLeakage and BatchLeakage
    suite = build_red_team_suite(dgp, seed=2026, cost_bps=4.0)
    b6 = next(b for b in suite if b.name == "6_SubtleLookaheadLeaker")
    assert b6.mutant_max_diff is not None and b6.mutant_max_diff > 1e-3
    assert b6.batch_max_diff is not None and b6.batch_max_diff > 1e-5
    reasons = evaluate_four_pillar_protocol(b6).pillar_reasons["P1_leakage"]
    assert any("MutantLeakage" in r for r in reasons), f"Missing MutantLeakage in {reasons}"
    assert any("BatchLeakage" in r for r in reasons), f"Missing BatchLeakage in {reasons}"
