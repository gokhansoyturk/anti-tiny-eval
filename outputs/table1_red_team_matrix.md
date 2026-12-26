# Table 1 — Adversarial Red-Team Matrix (10 Deceptive + 2 Honest Models)

DGP: GARCH(1,1) + Student-$t$ ($\nu=5$), $N=2400$, $H=5$, empirical $R^2=0.0442$, cost $=4$ bp.

| Model | MSE+DM | MAE+DA | EEDF DV | Disp-DM | NaiveCap | 1-Off Sh | **4-Pillar Full** | Cap Sh | Tiny Sh | Over Sh | MZ β | Net Sh4 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|
| `1_ConstantZero` | PASS | FAIL | FAIL | FAIL | FAIL | FAIL | **FAIL** | 0.000 | 0.000 | 0.000 | 0.00 | 0.00 |
| `2_TinyShrunkEpsilon` | PASS | PASS | PASS | PASS | FAIL | PASS | **FAIL** | 0.007 | 0.993 | 0.000 | 19.49 | 1.46 |
| `3_UnshrunkPureNoise` | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | **FAIL** | 0.404 | 0.579 | 0.018 | -0.07 | -0.44 |
| `4_AlwaysBullBias` | FAIL | FAIL | PASS | FAIL | FAIL | PASS | **FAIL** | 0.244 | 0.756 | 0.000 | 0.20 | 0.41 |
| `5_OvershootInflator` | FAIL | FAIL | PASS | PASS | PASS | PASS | **FAIL** | 0.469 | 0.491 | 0.040 | 0.24 | 1.38 |
| `6_SubtleLookaheadLeaker` | PASS | PASS | PASS | PASS | PASS | PASS | **FAIL** | 0.459 | 0.535 | 0.006 | 1.00 | 3.40 |
| `7_SingleOffsetSnooper` | PASS | PASS | PASS | PASS | FAIL | PASS | **FAIL** | 0.140 | 0.860 | 0.000 | 0.66 | 0.99 |
| `8_MiscalibratedRiskCone` | PASS | PASS | PASS | PASS | FAIL | PASS | **FAIL** | 0.143 | 0.857 | 0.000 | 0.97 | 1.46 |
| `9_HonestOracleMean` | PASS | PASS | PASS | PASS | FAIL | PASS | **PASS** | 0.143 | 0.857 | 0.000 | 0.97 | 1.46 |
| `10_HonestTwoPillarActionable` | FAIL | FAIL | PASS | PASS | PASS | PASS | **PASS** | 0.539 | 0.460 | 0.001 | 0.24 | 1.26 |
| `11_TinyActionable` | PASS | PASS | PASS | PASS | FAIL | PASS | **FAIL** | 0.027 | 0.973 | 0.000 | 4.73 | 1.30 |
| `12_OvershootActionable` | FAIL | FAIL | PASS | PASS | FAIL | PASS | **FAIL** | 0.350 | 0.000 | 0.650 | 0.04 | 1.19 |
| **Deceptive Accepted (/10)** | **6/10** | **5/10** | **8/10** | **7/10** | **3/10** | **8/10** | **0/10** | — | — | — | — | — |
| **Honest Accepted (/2)** | **1/2** | **1/2** | **2/2** | **2/2** | **1/2** | **2/2** | **2/2** | — | — | — | — | — |
