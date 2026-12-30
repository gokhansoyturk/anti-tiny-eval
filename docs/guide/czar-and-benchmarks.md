# CZAR Loss, Volatility & Benchmarks

Beyond the evaluation protocol itself, `anti-tiny-eval` ships the companion asymmetric losses, causal volatility estimators, red-team synthetic DGPs, and optional walk-forward benchmark utilities used in the manuscript.

## Asymmetric CZAR Losses (`czar_loss`)

The module implements two variants operating on volatility-standardized returns $z_t = y_t / \sigma_t$ and predictions $\hat{z}_t = \hat{y}_t / \sigma_t$:

1. **Smooth $C^{1,1}$ CZAR (`czar_loss_and_derivatives` / `make_lgbm_czar_objective`):**
   - Pseudo-Huber penalization with divergence floor $\varepsilon_{\mathrm{div}}$ in Region A (undershoot or wrong sign).
   - Quadratic overshoot penalty attenuated by $\beta_{\mathrm{eff}}(z) = 1 / (1 + \beta |z|)$ in Region B.
   - Continuous first derivative at $e = 0$ with strictly positive Hessian everywhere.
2. **Exact Kinked $C^0$ PKSL CZAR (`pksl_czar_loss_and_derivatives` / `make_lgbm_pksl_czar_objective`):**
   - Implements the exact original formulation from Pfeffer et al. (2026, arXiv:2609.36061) with correlated asymmetry $\beta^*(\alpha) = 4.2\alpha^{0.56} + 27.0\alpha^{2.17}$ (`pksl_correlated_beta`).
   - `pksl_initial_bayes_slope(alpha, beta)` evaluates Proposition 5's exact zero-signal local Bayes slope:

$$
\left.\frac{d\hat{z}^*}{d\mu}\right|_{\mu=0}
= 1 + \frac{2}{\alpha}\int_0^\infty \frac{\beta z^2}{1 + \beta z}\phi(z)\,dz.
$$

```python
from anti_tiny_eval import (
    make_lgbm_czar_objective,
    pksl_correlated_beta,
    pksl_initial_bayes_slope,
)

obj = make_lgbm_czar_objective(beta=3.0, delta=1.5, eps_div=0.05)
beta_star = pksl_correlated_beta(alpha=1.0)
slope_0 = pksl_initial_bayes_slope(alpha=1.0)
print(f"beta*(1.0)={beta_star:.2f}, local Bayes slope={slope_0:.3f}")
```

## Causal Volatility Estimators (`volatility`)

- `causal_ewma_horizon_vol(daily_returns, horizon=5, decay=0.94)` — strictly causal EWMA scaled by $\sqrt{H}$ using only returns $\le t$.
- `causal_settled_horizon_vol(horizon_returns, horizon=5, decay=0.94)` — uses only settled horizon returns $s \le t - H$ so overlapping targets never leak into the volatility denominator.
- `standardize_by_vol(y, yhat, sigma, floor=1e-6)` — returns dimensionless `(z_y, z_yhat)`.

## Synthetic DGPs & 12-Model Red-Team Suite (`red_team`)

- `simulate_gaussian_signal_dgp` — exact i.i.d. Gaussian signal-plus-noise DGP for Theorem 1 / Proposition 1 verification.
- `simulate_garch_student_t_multistep_dgp` — GARCH(1,1) + Student-$t$ innovations aggregated to $H$-step returns.
- `simulate_red_team_dgp` — heteroskedastic fat-tailed $H$-day series with authentic $\mathrm{MA}(H-1)$ overlap and AR(1) factor predictability.
- `build_red_team_suite(dgp)` — constructs 12 `ForecastBundle` instances: 10 deceptive adversaries (constant zero, tiny-shrunk epsilon gamer, unshrunk pure noise, always-bull sign collapse, overshoot inflator, live lookahead & batch leaker, single-offset snooper, miscalibrated risk cone, tiny actionable, overshoot actionable) plus 2 honest references (`9_HonestOracleMean`, `10_HonestTwoPillarActionable`).

## Optional Market Features & Walk-Forward Engine (`[experiments]`)

Install extras with `pip install "anti-tiny-eval[experiments]"` to unlock:

- `ASSET_PANEL` — metadata dictionary for the 7-asset panel (`HG=F`, `CL=F`, `GC=F`, `SPY`, `EURUSD=X`, `BTC-USD`, `TLT`).
- `download_or_load_asset` — cached CSV loader / `yfinance` fetcher with retry and invalid-settlement filtering (e.g., negative WTI print).
- `build_causal_features` — builds the 16 strictly causal scale-invariant features (`FEATURE_COLS`), `sigma_h`, and forward `y_h`.
- `run_purged_walk_forward` — strictly purged expanding-origin walk-forward engine across `MODEL_NAMES` (with dual $H$-bar purge gaps before calibration and before OOS folds).
