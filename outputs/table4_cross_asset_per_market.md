# Table 4 — Per-Market Real Benchmark at H=5D (with `LGBM_Pinball`, `N_trials=8`)

| Asset | Med $\sigma_H$ | Model | MAE/0 | Cap Sh. | Tiny Sh. | Over Sh. | AUC_cap | Sh4 | EEDF | 4P |
|:---|---:|:---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| `EURUSD=X` | 0.98% | `LGBM_MAE` | 1.025 | 0.084 | 0.916 | 0.000 | 0.045 | -0.69 | FAIL | FAIL |
| `EURUSD=X` | 0.98% | `LGBM_Pinball` | 1.022 | 0.074 | 0.926 | 0.000 | 0.040 | -0.73 | FAIL | FAIL |
| `EURUSD=X` | 0.98% | `LGBM_CZAR` | 1.030 | 0.089 | 0.911 | 0.000 | 0.049 | -0.72 | FAIL | FAIL |
| `EURUSD=X` | 0.98% | `Neural_Pinball_CCC_MADL` | 1.078 | 0.201 | 0.799 | 0.000 | 0.115 | -0.23 | FAIL | FAIL |
| `EURUSD=X` | 0.98% | `TwoPillar_Conditional` | 1.436 | 0.546 | 0.453 | 0.001 | 0.288 | -0.53 | FAIL | FAIL |
| `SPY` | 1.75% | `LGBM_MAE` | 0.975 | 0.202 | 0.798 | 0.000 | 0.102 | +0.69 | PASS | FAIL |
| `SPY` | 1.75% | `LGBM_Pinball` | 0.975 | 0.193 | 0.807 | 0.000 | 0.098 | +0.66 | PASS | PASS |
| `SPY` | 1.75% | `LGBM_CZAR` | 0.987 | 0.158 | 0.842 | 0.000 | 0.078 | +0.51 | PASS | FAIL |
| `SPY` | 1.75% | `Neural_Pinball_CCC_MADL` | 1.086 | 0.277 | 0.721 | 0.003 | 0.137 | +0.17 | FAIL | FAIL |
| `SPY` | 1.75% | `TwoPillar_Conditional` | 1.160 | 0.563 | 0.435 | 0.002 | 0.319 | +0.52 | PASS | FAIL |
| `TLT` | 1.76% | `LGBM_MAE` | 1.015 | 0.129 | 0.871 | 0.000 | 0.073 | +0.13 | FAIL | FAIL |
| `TLT` | 1.76% | `LGBM_Pinball` | 1.012 | 0.116 | 0.884 | 0.000 | 0.066 | +0.08 | FAIL | FAIL |
| `TLT` | 1.76% | `LGBM_CZAR` | 1.019 | 0.122 | 0.878 | 0.000 | 0.068 | +0.04 | FAIL | FAIL |
| `TLT` | 1.76% | `Neural_Pinball_CCC_MADL` | 1.079 | 0.228 | 0.772 | 0.000 | 0.135 | +0.21 | FAIL | FAIL |
| `TLT` | 1.76% | `TwoPillar_Conditional` | 1.301 | 0.520 | 0.480 | 0.000 | 0.291 | +0.02 | FAIL | FAIL |
| `GC=F` | 2.05% | `LGBM_MAE` | 1.016 | 0.098 | 0.902 | 0.000 | 0.057 | -0.08 | FAIL | FAIL |
| `GC=F` | 2.05% | `LGBM_Pinball` | 1.009 | 0.094 | 0.906 | 0.000 | 0.053 | +0.04 | FAIL | FAIL |
| `GC=F` | 2.05% | `LGBM_CZAR` | 1.018 | 0.106 | 0.894 | 0.000 | 0.060 | -0.04 | FAIL | FAIL |
| `GC=F` | 2.05% | `Neural_Pinball_CCC_MADL` | 1.061 | 0.179 | 0.821 | 0.000 | 0.092 | -0.09 | FAIL | FAIL |
| `GC=F` | 2.05% | `TwoPillar_Conditional` | 1.324 | 0.521 | 0.478 | 0.001 | 0.299 | +0.09 | PASS | FAIL |
| `HG=F` | 2.98% | `LGBM_MAE` | 0.996 | 0.076 | 0.924 | 0.000 | 0.046 | +0.36 | PASS | FAIL |
| `HG=F` | 2.98% | `LGBM_Pinball` | 0.995 | 0.068 | 0.932 | 0.000 | 0.040 | +0.36 | PASS | FAIL |
| `HG=F` | 2.98% | `LGBM_CZAR` | 1.000 | 0.082 | 0.918 | 0.000 | 0.054 | +0.31 | PASS | FAIL |
| `HG=F` | 2.98% | `Neural_Pinball_CCC_MADL` | 1.085 | 0.197 | 0.803 | 0.000 | 0.108 | +0.09 | FAIL | FAIL |
| `HG=F` | 2.98% | `TwoPillar_Conditional` | 1.295 | 0.529 | 0.471 | 0.000 | 0.309 | +0.17 | PASS | FAIL |
| `CL=F` | 4.64% | `LGBM_MAE` | 1.018 | 0.092 | 0.908 | 0.000 | 0.043 | -0.10 | FAIL | FAIL |
| `CL=F` | 4.64% | `LGBM_Pinball` | 1.010 | 0.082 | 0.918 | 0.000 | 0.040 | +0.01 | FAIL | FAIL |
| `CL=F` | 4.64% | `LGBM_CZAR` | 1.021 | 0.093 | 0.907 | 0.000 | 0.045 | -0.14 | FAIL | FAIL |
| `CL=F` | 4.64% | `Neural_Pinball_CCC_MADL` | 1.115 | 0.219 | 0.779 | 0.002 | 0.108 | -0.22 | FAIL | FAIL |
| `CL=F` | 4.64% | `TwoPillar_Conditional` | 1.294 | 0.483 | 0.510 | 0.007 | 0.271 | -0.07 | FAIL | FAIL |
| `BTC-USD` | 6.52% | `LGBM_MAE` | 1.009 | 0.103 | 0.897 | 0.000 | 0.063 | +0.81 | FAIL | PASS |
| `BTC-USD` | 6.52% | `LGBM_Pinball` | 1.010 | 0.097 | 0.903 | 0.000 | 0.061 | +0.76 | PASS | FAIL |
| `BTC-USD` | 6.52% | `LGBM_CZAR` | 1.020 | 0.120 | 0.880 | 0.000 | 0.078 | +0.75 | FAIL | FAIL |
| `BTC-USD` | 6.52% | `Neural_Pinball_CCC_MADL` | 1.115 | 0.220 | 0.780 | 0.000 | 0.133 | +0.37 | FAIL | FAIL |
| `BTC-USD` | 6.52% | `TwoPillar_Conditional` | 1.389 | 0.513 | 0.473 | 0.014 | 0.311 | +0.46 | FAIL | FAIL |
