# `anti-tiny-eval`: Four-Pillar Admissibility Protocol for Financial Forecast Evaluation

[![PyPI](https://img.shields.io/pypi/v/anti-tiny-eval?style=for-the-badge&logo=pypi&logoColor=white&color=3775a9)](https://pypi.org/project/anti-tiny-eval/)
[![Downloads](https://img.shields.io/pypi/dm/anti-tiny-eval?style=for-the-badge&label=downloads&color=7c6ae6)](https://pypistats.org/packages/anti-tiny-eval)
[![Docs](https://img.shields.io/badge/Docs-Zensical-0969da?style=for-the-badge&logo=zensical&logoColor=white)](https://gokhansoyturk.github.io/anti-tiny-eval/)
[![CI Tests](https://img.shields.io/github/actions/workflow/status/gokhansoyturk/anti-tiny-eval/tests.yml?branch=main&style=for-the-badge&label=CI%20Tests)](https://github.com/gokhansoyturk/anti-tiny-eval/actions/workflows/tests.yml)<br>
[![SSRN](https://img.shields.io/badge/SSRN-7869918-1f4e79?style=for-the-badge)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7869918)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25667136-007ec6?style=for-the-badge)](https://doi.org/10.5281/zenodo.25667136)
[![License: MIT](https://img.shields.io/badge/License-MIT-e29a5f?style=for-the-badge)](https://github.com/gokhansoyturk/anti-tiny-eval/blob/main/LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0002--8702--1893-A6CE39?style=for-the-badge&logo=orcid&logoColor=white)](https://orcid.org/0009-0002-8702-1893)

[![PyPI Download History](https://raw.githubusercontent.com/gokhansoyturk/anti-tiny-eval/main/assets/pypi_downloads_light.svg)](https://pypistats.org/packages/anti-tiny-eval)

Standalone, zero-overhead (`numpy` + `scipy`) reference implementation of the **Four-Pillar Admissibility Protocol** and exact **3-Way Blaskowitz–Herwartz Directional Value (`DV`) Decomposition**, accompanying the manuscript *Beyond Shrinkage Illusions: Zero-Parameter Directional Value Decomposition and a Four-Pillar Admissibility Protocol for Low-SNR Financial Forecasts* ([SSRN 7869918](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7869918) · [GitHub PDF](https://github.com/gokhansoyturk/anti-tiny-eval/blob/main/paper/main.pdf)).

> **Full Documentation, Rendered Equations & API Reference:** [https://gokhansoyturk.github.io/anti-tiny-eval/](https://gokhansoyturk.github.io/anti-tiny-eval/)  
> **Changelog:** [https://gokhansoyturk.github.io/anti-tiny-eval/changelog/](https://gokhansoyturk.github.io/anti-tiny-eval/changelog/) · **Source & Reproduction Scripts:** [https://github.com/gokhansoyturk/anti-tiny-eval](https://github.com/gokhansoyturk/anti-tiny-eval)

## Installation

```bash
# Core evaluation protocol only (numpy + scipy, typed via PEP 561 py.typed)
pip install anti-tiny-eval

# With walk-forward benchmark, feature-building, and plotting extras
pip install "anti-tiny-eval[experiments]"
```

## Quickstart

```python
import numpy as np
from anti_tiny_eval import (
    ForecastBundle,
    dv_decomposition_metrics,
    evaluate_four_pillar_protocol,
)

rng = np.random.default_rng(42)
y = rng.normal(0.0, 0.02, size=500)
yhat_tiny = 0.05 * y  # Near-zero shrunken forecast exploiting DA/DV scale invariance
sigma = np.full_like(y, 0.02)

# Zero-parameter 3-way DV decomposition on |z_t| >= 1.0 sigma shocks
dv = dv_decomposition_metrics(y, yhat_tiny, sigma=sigma, tau=1.0)
print(
    f"DA={dv['da']:.3f}, "
    f"DV_cap={dv['dv_capture_share']:.3f}, "
    f"DV_tiny={dv['dv_tiny_illusion_share']:.3f}, "
    f"DV_over={dv['dv_overshoot_share']:.3f}, "
    f"AUC_cap={dv['auc_cap']:.3f}"
)

# Full Four-Pillar Admissibility Protocol evaluation
bundle = ForecastBundle(
    name="tiny_shrunk_example",
    y=y,
    yhat=yhat_tiny,
    sigma=sigma,
    horizon=5,
    target_mode="unconditional",
)
result = evaluate_four_pillar_protocol(bundle)
print(f"Admitted={result.passed}, pillars={result.pillar_passed}")
```

## Why This Exists

In low signal-to-noise financial return forecasting (`R² << 0.25`), single-axis evaluation pipelines suffer from mutually reinforcing blind spots:

- **MSE / MAE & Naive Diebold–Mariano (DM):** Rank zero-skill models by forecast shrinkage ratio `r = σ_ŷ / σ_y`, with expected DM statistics diverging as `O(√T)` (Khuntia et al., 2026).
- **DA & Blaskowitz–Herwartz `DV`:** Completely invariant to positive scaling `ε · ŷ_t` (`ε > 0`); a `+0.05%` call on a `+10%` move collects full `+10%` directional credit (*TinyBenchmaxxing*).
- **Unprotected Capture Metrics:** Ad-hoc magnitude bands (`RealHit40`, `TinyFalseHit`) penalize unconditional Bayes-optimal means (*Oracle Shrinkage Trap*, Prop. 1) while rewarding zero-skill inflated noise (Prop. 2).
- **Single-Offset Backtests & Silent Leakage:** Overlapping horizons inflate autocorrelation and let snooped weekday schedules or batch `cross_learning=True` leakage pass unchecked.

## Exact Zero-Parameter 3-Way `DV` Decomposition (Proposition 3)

For strict non-zero directional agreement `s_t = I(ŷ_t · y_t > 0)`, capture ratio `c_t = ŷ_t / y_t`, and bounded 1D signed capture index (IoU) `X_t ∈ [0, 1]`:

```text
X_t  = I(c_t > 0) * min(c_t, 1 / c_t)
     = I(ŷ_t * y_t > 0) * min(|ŷ_t|, |y_t|) / max(|ŷ_t|, |y_t|)

DV_t = |y_t| * I(c_t > 0)
     = DV_cap,t  +  DV_tiny,t  +  DV_over,t

where:
  DV_cap,t  = |y_t| * X_t                               (real magnitude capture)
  DV_tiny,t = I(0 < c_t < 1) * (|y_t| - |ŷ_t|)          (shrinkage illusion)
  DV_over,t = I(c_t > 1) * |y_t| * (1 - |y_t| / |ŷ_t|)  (overshoot excess)

Layer-Cake identity:
  AUC_cap(τ) = ∫₀¹ P(X_t >= u | |z_t| >= τ) du = E[X_t | |z_t| >= τ]
```

See the [full mathematical documentation](https://gokhansoyturk.github.io/anti-tiny-eval/) for rendered LaTeX derivations of Propositions 1–5.

## Four-Pillar Admissibility Protocol

1. **P1 — Causal Leakage Invariance:** White-box non-monotonic future-corruption mutant (`non_monotonic_future_corruption_test`, `max_diff <= 1e-6`), adjacent/distant cross-window perturbation mutant (`cross_window_perturbation_test`, `max_diff <= 1e-5`), and the Tier-0 prediction-only boundary-hinge screen (`black_box_batch_hinge_test`, catching `7/7` contiguous `Chronos-3` leaks with `2/70` clean false positives).
2. **P2 — Strictly Proper Probabilistic & Timing Calibration:** Evaluated unconditionally over the full sample — quantile monotonicity (`<= 0.001`), binomial `PI80` (`[0.65, 0.93]`), `CRPS Skill >= -0.02` (equal or probability-domain trapezoidal quadrature), phase-shifted Cauchy-combined `Christoffersen CCp >= 0.001` (`CCT`, Liu & Xie, 2020), `Clark–West HAC`, `Balanced DA >= 0.48` / sign-collapse guard, and `Brier Skill > 0` (`actionable` mode).
3. **P3 — Zero-Parameter `DV` Decomposition & Scale Guards:** Separates Type I (rational Bayes) from Type II (pathological) shrinkage via `(corr, dispersion_ratio, mz_beta)` in `unconditional` mode, caps overshoot at `dv_overshoot_share <= 0.30`, and enforces `(dv_capture_share, dv_tiny_illusion_share, dv_overshoot_share, auc_cap)` in `actionable` mode.
4. **P4 — Multi-Offset Post-Cost Utility & Overfitting Defense:** Non-overlapping `H`-offset net Sharpe (`4 bp` one-way cost), `2`-half chronological IC consistency, `DSR` (Bailey & López de Prado, 2014; Pearson kurtosis, null variance `1/n_eff`), and homogeneous-grid `CSCV PBO` (Bailey et al., 2017).

Additional primitives included in the core package: `power_capture_optimal_scale` (Proposition 4), `hurdle_two_pillar_score` (indicator-localized two-pillar Bregman score), `czar_loss_and_derivatives` / `make_lgbm_czar_objective`, and the exact kinked `PKSL CZAR` suite (`pksl_correlated_beta`, `pksl_czar_loss_and_derivatives`, `make_lgbm_pksl_czar_objective`, `pksl_initial_bayes_slope`, Proposition 5).

## Citation

If you use this software or evaluation protocol, please cite the archived repository and companion working paper ([SSRN 7869918](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7869918)):

```bibtex
@software{soyturk2026antitinyeval,
  author  = {Soyt{\"u}rk, G{\"o}khan},
  title   = {anti-tiny-eval: Zero-Parameter Directional Value Decomposition and Four-Pillar Admissibility Protocol for Low-SNR Financial Forecasts},
  year    = {2026},
  version = {1.1.2},
  doi     = {10.5281/zenodo.25667136},
  url     = {https://github.com/gokhansoyturk/anti-tiny-eval},
  license = {MIT}
}
```

## License

Released under the [MIT License](https://github.com/gokhansoyturk/anti-tiny-eval/blob/main/LICENSE).
