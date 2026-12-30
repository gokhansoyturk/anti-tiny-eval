# `anti-tiny-eval`: Four-Pillar Admissibility Protocol for Financial Forecast Evaluation

[![PyPI](https://img.shields.io/pypi/v/anti-tiny-eval?style=for-the-badge&logo=pypi&logoColor=white&color=3775a9)](https://pypi.org/project/anti-tiny-eval/)
[![Downloads](https://img.shields.io/pypi/dm/anti-tiny-eval?style=for-the-badge&label=downloads&color=7c6ae6)](https://pypistats.org/packages/anti-tiny-eval)
[![Docs](https://img.shields.io/badge/Docs-Zensical-0969da?style=for-the-badge&logo=zensical&logoColor=white)](https://gokhansoyturk.github.io/anti-tiny-eval/)
[![CI Tests](https://img.shields.io/github/actions/workflow/status/gokhansoyturk/anti-tiny-eval/tests.yml?branch=main&style=for-the-badge&label=CI%20Tests)](https://github.com/gokhansoyturk/anti-tiny-eval/actions/workflows/tests.yml)<br>
[![SSRN](https://img.shields.io/badge/SSRN-7869918-1f4e79?style=for-the-badge)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7869918)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25667136-007ec6?style=for-the-badge)](https://doi.org/10.5281/zenodo.25667136)
[![License: MIT](https://img.shields.io/badge/License-MIT-e29a5f?style=for-the-badge)](https://github.com/gokhansoyturk/anti-tiny-eval/blob/main/LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0002--8702--1893-A6CE39?style=for-the-badge&logo=orcid&logoColor=white)](https://orcid.org/0009-0002-8702-1893)

Standalone, zero-overhead (`numpy` + `scipy`) reference implementation of the **Four-Pillar Admissibility Protocol** and exact **3-Way Blaskowitz–Herwartz Directional Value (`DV`) Decomposition**, accompanying the manuscript *Beyond Shrinkage Illusions: Zero-Parameter Directional Value Decomposition and a Four-Pillar Admissibility Protocol for Low-SNR Financial Forecasts* ([`paper/main.pdf`](https://github.com/gokhansoyturk/anti-tiny-eval/blob/main/paper/main.pdf) · [SSRN 7869918](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7869918)).

**Documentation & API Reference:** [gokhansoyturk.github.io/anti-tiny-eval](https://gokhansoyturk.github.io/anti-tiny-eval/)

## Why This Exists

In low signal-to-noise financial return forecasting ($R^2 \ll 0.25$), standard evaluation protocols suffer from mutually reinforcing failure modes:

- **MSE / MAE & Naive Diebold–Mariano (DM):** Rank zero-skill models by forecast shrinkage ratio $r = \sigma_{\hat{y}} / \sigma_y$, with expected DM statistics diverging as $O(\sqrt{T})$ (Khuntia et al., 2026).
- **DA & Blaskowitz–Herwartz `DV`:** Completely invariant to positive scaling $\epsilon \cdot \hat{y}_t$ ($\epsilon > 0$); a $+0.05\%$ call on a $+10\%$ move collects full `+10%` credit.
- **Unprotected Capture Metrics:** Naive magnitude-capture thresholds (`RealHit40`, `TinyFalseHit`) are penalized by Proposition 1 (*Oracle Shrinkage Trap*) on unconditional Bayes-optimal means and can be gamed by inflated pure noise (Proposition 2).
- **Single-Offset Backtests & Silent Leakage:** Overlapping horizons inflate autocorrelation and let snooped single-weekday strategies or batch `cross_learning=True` leakage pass unchecked.

## Exact Zero-Parameter DV Decomposition (Proposition 3)

For strict non-zero directional agreement $s_t = \mathbb{I}(\hat{y}_t y_t > 0)$, ratio $c_t = \hat{y}_t / y_t$, and bounded 1D capture index (IoU):

$$X_t = \mathbb{I}(c_t > 0) \cdot \min\!\left(c_t, \frac{1}{c_t}\right) = \mathbb{I}(\hat{y}_t y_t > 0) \cdot \frac{\min(|\hat{y}_t|, |y_t|)}{\max(|\hat{y}_t|, |y_t|)} \in [0, 1]$$

every observation decomposes **pointwise and without remainders**:

$$\underbrace{|y_t|\,\mathbb{I}(c_t > 0)}_{\text{DV}_t} = \underbrace{|y_t|\,X_t}_{\text{DV}_{\text{cap}}} + \underbrace{\mathbb{I}(0 < c_t < 1)(|y_t| - |\hat{y}_t|)}_{\text{DV}_{\text{tiny}}} + \underbrace{\mathbb{I}(c_t > 1)|y_t|\left(1 - \frac{|y_t|}{|\hat{y}_t|}\right)}_{\text{DV}_{\text{over}}}$$

with the Layer-Cake identity $\text{AUC}_{\text{cap}}(\tau) = \int_0^1 \mathbb{P}(X_t \ge u \mid |z_t| \ge \tau)\,du = \mathbb{E}[X_t \mid |z_t| \ge \tau]$.

## Four Pillars

1. **P1 — Causal Leakage Invariance:** Non-monotonic future-corruption mutant (`non_monotonic_future_corruption_test`, inverting/shuffling future log-returns, `max_diff <= 1e-6`), adjacent/distant cross-window perturbation mutant (`cross_window_perturbation_test`, perturbing `W_1` and `W_{B-1}` by `10×`, `max_diff <= 1e-5`), and the `v1.1.1` Tier-0 model-agnostic boundary-hinge screen (`black_box_batch_hinge_test`, catching `7/7` contiguous `Chronos-3` leaks with `2/70` clean false positives).
2. **P2 — Strictly Proper Probabilistic & Timing Calibration:** Quantile monotonicity (`<= 0.001`), binomial `PI80` (`[0.65, 0.93]`), `CRPS Skill >= -0.02` (supporting equal or probability-domain trapezoidal quadrature), phase-shifted Cauchy-combined `Christoffersen CCp >= 0.001` (`CCT`, Liu & Xie, 2020), `Clark–West HAC`, `Balanced DA >= 0.48` / sign-collapse guard, and `Brier Skill > 0` (in `actionable` mode), all evaluated unconditionally over the full sample.
3. **P3 — Zero-Parameter `DV` Decomposition & Excess-Shrinkage Guard:** Separates Type I (rational Bayes) from Type II (pathological) shrinkage via `(corr, dispersion_ratio, mz_beta)` in `unconditional` mode, caps overshoot at `dv_overshoot_share <= 0.30`, and enforces `(dv_capture_share, dv_tiny_illusion_share, dv_overshoot_share, auc_cap)` in `actionable` mode.
4. **P4 — Multi-Offset Post-Cost Utility & Overfitting Defense:** Non-overlapping `H`-offset net Sharpe (`4 bp` one-way cost), `2`-half IC sign consistency, `DSR` (Bailey & López de Prado, 2014; Pearson kurtosis, null trial variance `1/n_eff`), and homogeneous-grid `CSCV PBO` (Bailey et al., 2017).

Key `v1.1.1` library additions include `power_capture_optimal_scale` (Proposition 4), `hurdle_two_pillar_score` (indicator-localized two-pillar Bregman score), `pksl_correlated_beta` / `pksl_czar_loss_and_derivatives` / `make_lgbm_pksl_czar_objective` / `pksl_initial_bayes_slope` (Proposition 5 exact kinked PKSL CZAR comparison), and `black_box_batch_hinge_test` (Tier-0 drift-controlled cyclic-shift permutation screen).

## Installation

```bash
# Core evaluation protocol only (numpy + scipy)
pip install anti-tiny-eval

# With walk-forward benchmark, feature-building, and plotting extras
pip install "anti-tiny-eval[experiments]"

# Editable source clone for full paper reproduction
git clone https://github.com/gokhansoyturk/anti-tiny-eval.git
cd anti-tiny-eval
pip install -e ".[experiments,dev]"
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

## Repository Structure

```text
anti-tiny-eval/
├── src/anti_tiny_eval/     # Core library (PEP 561 py.typed), CZAR/PKSL losses, causal features, leakage mutants & walk-forward engine
├── tests/                  # Algebraic, Prop. 4–5, PKSL, black-box hinge, leakage & 12-model red-team tests (31/31)
├── docs/                   # Zensical + mkdocstrings + MathJax documentation site source, changelog & llms.txt
├── experiments/            # Monte Carlo, 12-model red-team, 7-asset ML/macro, CZAR, Chronos-2/3, TimesFM-2.5, panel MCS, ±20% audit & figures
├── data_cache/             # Cached OHLCV CSVs (HG=F, CL=F, GC=F, SPY, EURUSD=X, BTC-USD, TLT)
├── outputs/
│   ├── tsfm_raw/           # Colab T4 Chronos-2/3 & TimesFM-2.5 audits, raw quantiles & aligned multi-model cache
│   ├── figures/            # Figures 1-11 (300 DPI, Okabe-Ito palette)
│   └── *.json, table*.*    # Results & Markdown/LaTeX Tables (Prop. 1-2, red-team, cross-asset, CZAR, unified TSFM, panel MCS, ±20% sensitivity)
├── paper/
│   ├── main.tex            # Self-contained Overleaf/arXiv manuscript (Sections 1-9 + Appendices A-B)
│   ├── main.pdf            # Compiled 29-page camera-ready PDF (3.87 MB, 0 errors, 0 BibTeX/Overfull/non-font warnings)
│   ├── references.bib      # Live-verified BibTeX bibliography (38 entries, 0 warnings)
│   ├── tables/             # 12 sanitized single-column-safe LaTeX tables copied by build_overleaf_bundle.py
│   ├── figures/            # 11 PNG figures (fig1..fig11) copied by build_overleaf_bundle.py
│   ├── build_overleaf_bundle.py # Builds paper/overleaf_bundle.zip on demand (gitignored)
│   └── verify_latex.py     # Automated syntax, ASCII, path, label, citation, graphic & placeholder verifier
├── README_PYPI.md          # PyPI-safe long description (Unicode/plain-text equations, zero raw LaTeX)
└── zensical.toml           # Documentation site build configuration
```

## Reproducing Results

Run from the repository root (`python` on Linux/macOS, `py -3` on Windows):

```bash
python -m pytest -v
python experiments/run_theorem1_monte_carlo.py
python experiments/run_red_team_ablation.py
python experiments/generate_paper_figures.py
python experiments/run_cross_asset_benchmark.py
python experiments/run_full_p1_cross_asset_audit.py
python experiments/run_drift_and_overshoot_audit.py
python experiments/generate_phase2_figures.py
python experiments/run_czar_sensitivity.py
python experiments/evaluate_tsfm_cross_asset.py
python experiments/generate_phase3_figures.py
python experiments/run_macro_covariate_benchmark.py
python experiments/evaluate_tsfm2_cross_asset.py
python experiments/run_bootstrap_ci_and_mcs.py
python experiments/run_threshold_sensitivity.py
python experiments/generate_phaseC_figures.py
python paper/build_overleaf_bundle.py
python paper/verify_latex.py
```

Note: `experiments/colab_tsfm_worker.py` (`chronos-forecasting==3.0.0`) and `experiments/colab_tsfm2_worker.py` (`transformers==5.24.1` `TimesFm2_5ModelForPrediction`) run remotely on a Colab `Tesla T4` VM to produce `outputs/tsfm_raw/`; local evaluations, calendar-synchronized panel bootstrap CIs (`L=10`, verified at `L ∈ {5, 10, 20}`), same-scale baselines (`CoinFlip`/`sgn(Pinball)` × `κσ̂`), 4-lens `90% MCS`, `±20%` threshold sensitivity, figure rendering, and LaTeX verification run completely offline.

## PyPI Download History

<a href="https://pypistats.org/packages/anti-tiny-eval">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/pypi_downloads_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/pypi_downloads_light.svg" />
    <img alt="PyPI Download History (without mirrors)" src="assets/pypi_downloads_light.svg" width="100%" />
  </picture>
</a>

## Citation

If you use the software or evaluation protocol, please cite the archived repository and companion preprint ([SSRN Abstract 7869918](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7869918)):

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
