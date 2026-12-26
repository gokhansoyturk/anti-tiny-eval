# Table 9 — Cross-Asset Macro-Covariate Ablation (`HG=F`, `CL=F`, `SPY`, `H=5D`)

All-7-asset future-corruption mutant audit (`HG=F`, cut `2013-10-11`, `34` features): `max_feature_diff = 0.00e+00`, `wf_diffs = {'LGBM_MAE': 0.0, 'TwoPillar_Conditional': 0.0}`, `passed = True`.

| Asset | Model | Features | MAE/0 | CRPS Sk | Brier Sk | Cap Sh | Tiny Sh | Sh4 | Sh8 | P2 | 4P |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| `HG=F` | `LGBM_MAE` | OHLCV | 0.9957 | -0.0133 | — | 0.076 | 0.924 | +0.36 | +0.29 | PASS | **FAIL** |
| `HG=F` | `LGBM_Pinball` | OHLCV | 0.9954 | +0.0011 | — | 0.068 | 0.932 | +0.36 | +0.29 | PASS | **FAIL** |
| `HG=F` | `LGBM_CZAR` | OHLCV | 1.0002 | -0.0176 | — | 0.082 | 0.918 | +0.31 | +0.24 | PASS | **FAIL** |
| `HG=F` | `TwoPillar_Conditional` | OHLCV | 1.2947 | -0.0206 | +0.0027 | 0.529 | 0.471 | +0.17 | +0.11 | FAIL | **FAIL** |
| `HG=F` | `LGBM_MAE` | OHLCV+Macro | 1.0038 | -0.0190 | — | 0.077 | 0.923 | +0.09 | +0.03 | FAIL | **FAIL** |
| `HG=F` | `LGBM_Pinball` | OHLCV+Macro | 1.0060 | -0.0002 | — | 0.063 | 0.937 | -0.08 | -0.15 | FAIL | **FAIL** |
| `HG=F` | `LGBM_CZAR` | OHLCV+Macro | 1.0065 | -0.0255 | — | 0.088 | 0.912 | +0.04 | -0.03 | FAIL | **FAIL** |
| `HG=F` | `TwoPillar_Conditional` | OHLCV+Macro | 1.3344 | -0.0403 | -0.0251 | 0.538 | 0.458 | +0.07 | -0.00 | FAIL | **FAIL** |
| `CL=F` | `LGBM_MAE` | OHLCV | 1.0182 | -0.0255 | — | 0.092 | 0.908 | -0.10 | -0.12 | FAIL | **FAIL** |
| `CL=F` | `LGBM_Pinball` | OHLCV | 1.0098 | -0.0111 | — | 0.082 | 0.918 | +0.01 | -0.02 | FAIL | **FAIL** |
| `CL=F` | `LGBM_CZAR` | OHLCV | 1.0207 | -0.0323 | — | 0.093 | 0.907 | -0.14 | -0.17 | FAIL | **FAIL** |
| `CL=F` | `TwoPillar_Conditional` | OHLCV | 1.2945 | -0.0317 | -0.0494 | 0.483 | 0.510 | -0.07 | -0.10 | FAIL | **FAIL** |
| `CL=F` | `LGBM_MAE` | OHLCV+Macro | 1.0184 | -0.0313 | — | 0.086 | 0.914 | -0.28 | -0.31 | FAIL | **FAIL** |
| `CL=F` | `LGBM_Pinball` | OHLCV+Macro | 1.0114 | -0.0130 | — | 0.076 | 0.924 | -0.15 | -0.19 | PASS | **FAIL** |
| `CL=F` | `LGBM_CZAR` | OHLCV+Macro | 1.0273 | -0.0410 | — | 0.093 | 0.907 | -0.29 | -0.32 | FAIL | **FAIL** |
| `CL=F` | `TwoPillar_Conditional` | OHLCV+Macro | 1.3619 | -0.1025 | -0.1040 | 0.525 | 0.462 | -0.01 | -0.04 | FAIL | **FAIL** |
| `SPY` | `LGBM_MAE` | OHLCV | 0.9746 | -0.0212 | — | 0.202 | 0.798 | +0.69 | +0.64 | FAIL | **FAIL** |
| `SPY` | `LGBM_Pinball` | OHLCV | 0.9750 | +0.0085 | — | 0.193 | 0.807 | +0.66 | +0.61 | PASS | **PASS** |
| `SPY` | `LGBM_CZAR` | OHLCV | 0.9865 | -0.0291 | — | 0.158 | 0.842 | +0.51 | +0.45 | FAIL | **FAIL** |
| `SPY` | `TwoPillar_Conditional` | OHLCV | 1.1596 | -0.0267 | -0.0234 | 0.563 | 0.435 | +0.52 | +0.47 | FAIL | **FAIL** |
| `SPY` | `LGBM_MAE` | OHLCV+Macro | 0.9776 | -0.0211 | — | 0.178 | 0.822 | +0.66 | +0.61 | FAIL | **FAIL** |
| `SPY` | `LGBM_Pinball` | OHLCV+Macro | 0.9776 | +0.0044 | — | 0.169 | 0.831 | +0.65 | +0.60 | PASS | **PASS** |
| `SPY` | `LGBM_CZAR` | OHLCV+Macro | 0.9951 | -0.0303 | — | 0.133 | 0.867 | +0.47 | +0.40 | FAIL | **FAIL** |
| `SPY` | `TwoPillar_Conditional` | OHLCV+Macro | 1.1796 | -0.0359 | -0.0454 | 0.555 | 0.442 | +0.41 | +0.34 | FAIL | **FAIL** |
