# Changelog

## v1.1.3

- Added auto-updating Star-History-style XKCD **PyPI Download History** chart (organic `without_mirrors`, starting from 0, embedded `xkcd` font and maintainer avatar) to GitHub `README.md` and `README_PYPI.md` via daily GitHub Actions workflow.
- Unified `for-the-badge` styling across GitHub, PyPI, and documentation landing pages.
- Zero algorithmic changes; core implementation and all 31 unit tests remain identical to `v1.1.1`.

## v1.1.2

- Added PyPI-clean `README_PYPI.md` (Unicode/plain-text math with zero broken LaTeX rendering on PyPI) and linked live documentation prominently at the top.
- Added **Zensical + `mkdocstrings[python]` + MathJax** documentation site published to GitHub Pages via `.github/workflows/docs.yml`.
- Standardized NumPy-style docstrings (`Parameters`, `Returns`, `Attributes`, `Raises`) across all 54 public functions and classes in `src/anti_tiny_eval/`.
- Added PEP 561 `src/anti_tiny_eval/py.typed` marker and updated `pyproject.toml` with `Documentation`, `Changelog`, and `[docs]` extra.
- Added `docs/llms.txt` index for AI coding assistants.

## v1.1.1

- Added `power_capture_optimal_scale` (Proposition 4 Bayes-optimal power-capture scale $\kappa^*$ and generalized hazard uniqueness criterion).
- Added `hurdle_two_pillar_score` (indicator-localized proper hurdle score with strictly exogenous shared `sigma_exog`).
- Added exact kinked PKSL CZAR suite: `pksl_correlated_beta`, `pksl_czar_loss_and_derivatives`, `make_lgbm_pksl_czar_objective`, and `pksl_initial_bayes_slope` (Proposition 5).
- Added `black_box_batch_hinge_test` (Tier-0 drift-controlled cyclic-shift permutation screen for contiguous cross-window batch leakage).
- Extended `crps_from_quantiles` / `crps_skill` with `quadrature="trapezoidal"` and `christoffersen_cc_test` with phase-shifted Cauchy Combination Test (`combination="cct"`).
- Added `non_monotonic_future_corruption_test` and `cross_window_perturbation_test` in `leakage_audit.py`.
- Expanded `build_red_team_suite` to 12 models (10 deceptive + 2 honest, including `11_TinyActionable` and `12_OvershootActionable`).
- Synchronized SSRN (`7869918`) and Zenodo DOI (`10.5281/zenodo.25667136`) metadata.

For full commit history, see [GitHub Releases](https://github.com/gokhansoyturk/anti-tiny-eval/releases).
