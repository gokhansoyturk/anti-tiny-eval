"""Unit, derivative, and zero-leakage tests for CZAR, causal features, and 8 models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from anti_tiny_eval import (
    FEATURE_COLS,
    MODEL_NAMES,
    build_causal_features,
    czar_loss_and_derivatives,
    make_lgbm_czar_objective,
    mutant_future_corruption_test,
    run_purged_walk_forward,
)


def _make_synthetic_ohlcv(n: int = 1100, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-01", periods=n)
    rets = rng.normal(0.0003, 0.014, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_p = close * np.exp(rng.normal(0.0, 0.004, size=n))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.0, 0.006, size=n)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.0, 0.006, size=n)))
    vol = rng.integers(1000, 10000, size=n).astype(np.float64)
    return pd.DataFrame(
        {"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=idx,
    )


def test_czar_finite_difference_grad_and_hess() -> None:
    z_true = np.array([0.0, 0.0, 1.5, 1.5, -2.0, -2.0, 0.8, -0.8])
    z_pred = np.array([-1.2, 1.2, 0.2, 2.8, -0.5, -3.5, -1.0, 1.0])
    eps = 1e-5

    loss, grad, hess = czar_loss_and_derivatives(z_true, z_pred, beta=3.0, delta=1.5, eps_div=0.05)
    loss_p, grad_p, _ = czar_loss_and_derivatives(
        z_true, z_pred + eps, beta=3.0, delta=1.5, eps_div=0.05
    )
    loss_m, grad_m, _ = czar_loss_and_derivatives(
        z_true, z_pred - eps, beta=3.0, delta=1.5, eps_div=0.05
    )
    fd_grad = (loss_p - loss_m) / (2.0 * eps)
    fd_hess = (grad_p - grad_m) / (2.0 * eps)

    assert np.allclose(grad, fd_grad, atol=1e-5)
    assert np.allclose(hess, fd_hess, atol=1e-5)
    assert np.all(hess > 0.0)  # Strict convexity everywhere

    # Exact symmetry at z_true == 0
    assert np.isclose(loss[0], loss[1], atol=1e-12)
    assert np.isclose(grad[0], -grad[1], atol=1e-12)

    # Strict overshoot damping when |z_true| > 0
    # Compare e = -1.0 (Region A undershoot) vs e = +1.0 (Region B overshoot) at z = 2.0
    l_under, _, _ = czar_loss_and_derivatives(np.array([2.0]), np.array([1.0]))
    l_over, _, _ = czar_loss_and_derivatives(np.array([2.0]), np.array([3.0]))
    assert float(l_over[0]) < float(l_under[0])


def test_czar_lgbm_reduces_shrinkage_vs_mae() -> None:
    import lightgbm as lgb

    rng = np.random.default_rng(99)
    n = 1200
    x = rng.normal(0.0, 1.0, size=(n, 6))
    y = 0.25 * x[:, 0] + rng.normal(0.0, 1.0, size=n)
    x_tr, y_tr, x_te = x[:800], y[:800], x[800:]

    params = {
        "n_estimators": 60,
        "max_depth": 3,
        "num_leaves": 7,
        "learning_rate": 0.05,
        "min_child_samples": 30,
        "random_state": 42,
        "verbose": -1,
        "force_col_wise": True,
    }
    m_mae = lgb.LGBMRegressor(objective="regression_l1", **params).fit(x_tr, y_tr)
    m_czar = lgb.LGBMRegressor(
        objective=make_lgbm_czar_objective(beta=3.0, delta=1.5, eps_div=0.05), **params
    ).fit(x_tr, y_tr)

    p_mae = m_mae.predict(x_te)
    p_czar = m_czar.predict(x_te)
    assert float(np.std(p_czar)) > float(np.std(p_mae))


def test_market_features_zero_leakage_mutant() -> None:
    df = _make_synthetic_ohlcv(n=500, seed=12)
    check_cols = list(FEATURE_COLS) + ["sigma_h"]
    for col in check_cols:
        res = mutant_future_corruption_test(
            lambda d, c=col: build_causal_features(d, horizon=5)[c].to_numpy(),
            df,
            cutoff_idx=300,
            atol=1e-12,
        )
        assert res["passed"] is True, f"Leakage detected in {col}: {res}"
        assert res["max_abs_diff"] == 0.0, f"Non-zero diff in {col}: {res['max_abs_diff']}"


def test_purged_walk_forward_zero_leakage_and_smoke() -> None:
    df = _make_synthetic_ohlcv(n=1000, seed=7)
    feat = build_causal_features(df, horizon=5)
    bundles = run_purged_walk_forward(
        feat,
        FEATURE_COLS,
        horizon=5,
        model_names=MODEL_NAMES,
        min_train=600,
        step=150,
        cost_bps=4.0,
        seed=42,
        asset_name="SYN",
    )
    assert set(bundles.keys()) == set(MODEL_NAMES)
    for name, b in bundles.items():
        assert len(b.y) > 200
        assert np.all(np.isfinite(b.yhat)), f"Non-finite yhat in {name}"
        assert b.q_mat is not None and np.all(np.isfinite(b.q_mat)), f"Bad q_mat in {name}"
        cross_rate = float(np.mean(np.any(np.diff(b.q_mat, axis=1) < -1e-9, axis=1)))
        assert cross_rate == 0.0, f"Quantile crossing in {name}: {cross_rate}"
        if name == "TwoPillar_Conditional":
            assert b.p_pos is not None
            assert np.all((b.p_pos > 0.0) & (b.p_pos < 1.0))

    # Strict mutant future-corruption audit across purged walk-forward predictions
    # Clean dropna() drops ~60 leading warmup rows, so fold 0 [600, 750) maps to raw <= ~810.
    # Corrupt strictly raw bars > 820 and verify ALL 150 fold-0 predictions match exactly.
    df_mut = df.copy()
    cut_pos = 820
    for col in ("Open", "High", "Low", "Close"):
        df_mut.iloc[cut_pos + 1 :, df_mut.columns.get_loc(col)] *= 1.65
    feat_mut = build_causal_features(df_mut, horizon=5)

    audit_models = ("Ridge_MSE", "LGBM_CZAR", "TwoPillar_Conditional")
    b_clean = run_purged_walk_forward(
        feat, FEATURE_COLS, horizon=5, model_names=audit_models, min_train=600, step=150, seed=42
    )
    b_mut = run_purged_walk_forward(
        feat_mut,
        FEATURE_COLS,
        horizon=5,
        model_names=audit_models,
        min_train=600,
        step=150,
        seed=42,
    )
    for m in audit_models:
        max_diff = float(np.max(np.abs(b_clean[m].yhat[:150] - b_mut[m].yhat[:150])))
        assert max_diff <= 1e-10, f"Walk-forward leak in {m}: max_diff={max_diff}"
