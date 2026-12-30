# API Reference

Complete module-by-module reference generated directly from source docstrings via `mkdocstrings[python]` and `griffe`.

## Module Overview

| Module | Tier | Summary | Public Symbols |
| :--- | :---: | :--- | :---: |
| [`protocol`](protocol.md) | Core | Four-Pillar evaluator, dataclasses, legacy baselines & ablations | 6 |
| [`dv_decomposition`](dv_decomposition.md) | Core | Exact 3-way `DV` decomposition, Layer-Cake curves, HAC test & Props. 1–4 | 6 |
| [`proper_scoring`](proper_scoring.md) | Core | `CRPS`, Winkler, `FZ0`, `Christoffersen CC`, `DM`, `Clark–West`, `PT`, `Brier` & hurdle score | 16 |
| [`leakage_audit`](leakage_audit.md) | Core | White-box future/batch invariance audits & Tier-0 black-box hinge screen | 5 |
| [`utility_overfit`](utility_overfit.md) | Core | Multi-offset net Sharpe, `CER`, `DSR`, `CSCV PBO` & two-half IC consistency | 5 |
| [`czar_loss`](czar_loss.md) | Core | Smooth $C^{1,1}$ CZAR & exact kinked PKSL CZAR losses + LightGBM objectives | 6 |
| [`volatility`](volatility.md) | Core | Causal EWMA & settled-horizon volatility estimators + standardization | 3 |
| [`red_team`](red_team.md) | Core | Gaussian / GARCH-Student-$t$ DGPs & 12-model adversarial red-team suite | 4 |
| [`market_features`](market_features.md) | `[experiments]` | Cached OHLCV loader & 16 strictly causal scale-invariant features | 2 |
| [`benchmark_models`](benchmark_models.md) | `[experiments]` | 8-model strictly purged expanding-origin walk-forward engine | 1 |

All **core** symbols are re-exported at top level (`from anti_tiny_eval import ...`). The `[experiments]` symbols are also exposed lazily at top level via PEP 562 `__getattr__`, raising an informative `ImportError` if optional dependencies are not installed.
