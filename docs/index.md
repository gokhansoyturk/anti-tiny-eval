# `anti-tiny-eval`

**Four-Pillar Admissibility Protocol and exact zero-parameter Blaskowitz–Herwartz Directional Value (`DV`) decomposition for low-SNR financial forecast evaluation.**

[![PyPI](https://img.shields.io/pypi/v/anti-tiny-eval?style=for-the-badge&logo=pypi&logoColor=white&color=3775a9)](https://pypi.org/project/anti-tiny-eval/)
[![SSRN](https://img.shields.io/badge/SSRN-7869918-1f4e79?style=for-the-badge)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7869918)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25667136-007ec6?style=for-the-badge)](https://doi.org/10.5281/zenodo.25667136)
[![License: MIT](https://img.shields.io/badge/License-MIT-e29a5f?style=for-the-badge)](https://github.com/gokhansoyturk/anti-tiny-eval/blob/main/LICENSE)

`anti-tiny-eval` is a lightweight (`numpy` + `scipy`) reference library accompanying the manuscript *Beyond Shrinkage Illusions: Zero-Parameter Directional Value Decomposition and a Four-Pillar Admissibility Protocol for Low-SNR Financial Forecasts*.

## Why Standard Evaluation Fails in Low-SNR Finance

When return predictability is small ($R^2 \ll 0.25$), single-axis evaluation protocols exhibit mutually reinforcing failure modes:

- **MSE / MAE & naive Diebold–Mariano (DM):** Rank zero-skill models by forecast shrinkage ratio $r = \sigma_{\hat{y}} / \sigma_y$, with expected DM statistics diverging as $O(\sqrt{T})$ (Khuntia et al., 2026).
- **DA & Blaskowitz–Herwartz `DV`:** Completely invariant to positive scaling $\epsilon \cdot \hat{y}_t$ ($\epsilon > 0$); a $+0.05\%$ call on a $+10\%$ move collects full `+10%` credit.
- **Unprotected magnitude-capture metrics:** Naive thresholds (`RealHit40`, `TinyFalseHit`) penalize unconditional Bayes-optimal conditional means (*Oracle Shrinkage Trap*, Proposition 1) and can be gamed by inflated pure noise (Proposition 2).
- **Single-offset backtests & silent leakage:** Overlapping return horizons inflate autocorrelation and allow snooped single-weekday strategies or batch `cross_learning=True` leakage to pass undetected.

## The Four Pillars at a Glance

| Pillar | Purpose | Core Functions |
| :--- | :--- | :--- |
| **P1 — Causal Leakage** | Reject future lookahead, rank-breaking leakage, and cross-window batch coupling | `non_monotonic_future_corruption_test`, `cross_window_perturbation_test`, `black_box_batch_hinge_test` |
| **P2 — Proper Scoring & Timing** | Enforce quantile coherence, `CRPS` skill, `Christoffersen CCp`, `Clark–West HAC`, balanced `DA`, and `Brier` skill | `crps_skill`, `christoffersen_cc_test`, `clark_west_hac_test`, `hurdle_two_pillar_score` |
| **P3 — DV Decomposition & Shrinkage** | Separate captured magnitude, tiny-forecast illusion, and overshoot without arbitrary thresholds | `dv_decomposition_metrics`, `capture_profile_curve`, `power_capture_optimal_scale` |
| **P4 — Multi-Offset Utility & Overfit** | Require post-cost robustness across all $H$ non-overlapping offsets plus `DSR` and `CSCV PBO` | `multi_offset_strategy_metrics`, `deflated_sharpe_ratio`, `cscv_pbo`, `two_half_ic_consistency` |

## Installation

```bash
# Core evaluation protocol only (numpy + scipy)
pip install anti-tiny-eval

# With walk-forward benchmarks, feature building, and plotting extras
pip install "anti-tiny-eval[experiments]"

# Editable install with tests or documentation toolchain
pip install -e ".[experiments,dev,docs]"
```

!!! info "Optional `[experiments]` modules"
    `benchmark_models` and `market_features` are lazily loaded via PEP 562 `__getattr__`, so core `numpy` + `scipy` installations can import `anti_tiny_eval` without installing `pandas`, `scikit-learn`, `lightgbm`, `torch`, or `yfinance`.

## Quick Example

```python
import numpy as np
from anti_tiny_eval import (
    ForecastBundle,
    dv_decomposition_metrics,
    evaluate_four_pillar_protocol,
)

rng = np.random.default_rng(42)
y = rng.normal(0.0, 0.02, size=500)
yhat_tiny = 0.05 * y
sigma = np.full_like(y, 0.02)

dv = dv_decomposition_metrics(y, yhat_tiny, sigma=sigma, tau=1.0)
print(
    f"DA={dv['da']:.3f}, "
    f"DV_cap={dv['dv_capture_share']:.3f}, "
    f"DV_tiny={dv['dv_tiny_illusion_share']:.3f}, "
    f"DV_over={dv['dv_overshoot_share']:.3f}, "
    f"AUC_cap={dv['auc_cap']:.3f}"
)

res = evaluate_four_pillar_protocol(
    ForecastBundle(name="tiny_shrunk", y=y, yhat=yhat_tiny, sigma=sigma, horizon=5)
)
print(f"Admitted={res.passed}, pillars={res.pillar_passed}")
```

## Where to Go Next

- Start with the [Quickstart Guide](guide/quickstart.md) to configure `ForecastBundle` and choose between `unconditional` and `actionable` evaluation modes.
- Read the [Four-Pillar Protocol](guide/four-pillars.md) for every default threshold in `ProtocolConfig`.
- Review the exact equations in [DV Decomposition & Theory](guide/dv-decomposition.md).
- Browse the complete auto-generated [API Reference](api/index.md) covering all 10 modules (54 public objects).
- Check [`llms.txt`](llms.txt) for a compact plain-text index suited for AI coding assistants.
