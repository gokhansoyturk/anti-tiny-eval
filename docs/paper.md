# Paper & Citation

`anti-tiny-eval` is the reference implementation accompanying:

> **Beyond Shrinkage Illusions: Zero-Parameter Directional Value Decomposition and a Four-Pillar Admissibility Protocol for Low-SNR Financial Forecasts**  
> Gökhan Soytürk (2026)

- **Preprint (SSRN):** [ssrn.com/abstract=7869918](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7869918)
- **Archived Release (Zenodo):** [doi.org/10.5281/zenodo.25667136](https://doi.org/10.5281/zenodo.25667136)
- **Camera-Ready PDF:** [`paper/main.pdf`](https://github.com/gokhansoyturk/anti-tiny-eval/blob/main/paper/main.pdf)
- **Source Code:** [github.com/gokhansoyturk/anti-tiny-eval](https://github.com/gokhansoyturk/anti-tiny-eval)

## Proposition-to-Code Map

| Manuscript Result | Implementation |
| :--- | :--- |
| **Prop. 1** — Oracle Shrinkage Trap | `theorem1_gaussian_analytical` (`dv_decomposition.py`), `simulate_gaussian_signal_dgp` (`red_team.py`) |
| **Prop. 2** — Noise-Inflation Gaming | `theorem1_gaussian_analytical` (`dv_decomposition.py`) |
| **Prop. 3** — Exact 3-Way `DV` Decomposition & Layer-Cake `AUC_cap` | `pointwise_decomposition`, `capture_profile_curve`, `dv_decomposition_metrics` (`dv_decomposition.py`) |
| **Prop. 4** — Power-Capture Optimal Scale $\kappa^*$ | `power_capture_optimal_scale` (`dv_decomposition.py`) |
| **Prop. 5** — Exact Kinked PKSL CZAR Local Bayes Slope | `pksl_correlated_beta`, `pksl_czar_loss_and_derivatives`, `pksl_initial_bayes_slope` (`czar_loss.py`) |
| **Tier-0 Screen** — Drift-Controlled Boundary-Hinge Test | `black_box_batch_hinge_test` (`leakage_audit.py`) |
| **Two-Pillar Score** — Indicator-Localized Hurdle Loss | `hurdle_two_pillar_score` (`proper_scoring.py`) |

## Reproducing Paper Results

```bash
python -m pytest -v
python experiments/run_theorem1_monte_carlo.py
python experiments/run_red_team_ablation.py
python experiments/generate_paper_figures.py
python experiments/run_cross_asset_benchmark.py
python experiments/run_full_p1_cross_asset_audit.py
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

## BibTeX Citation

```bibtex
@software{soyturk2026antitinyeval,
  author  = {Soyt{\"u}rk, G{\"o}khan},
  title   = {anti-tiny-eval: Zero-Parameter Directional Value Decomposition and Four-Pillar Admissibility Protocol for Low-SNR Financial Forecasts},
  year    = {2026},
  version = {1.1.1},
  doi     = {10.5281/zenodo.25667136},
  url     = {https://github.com/gokhansoyturk/anti-tiny-eval},
  license = {MIT}
}
```
