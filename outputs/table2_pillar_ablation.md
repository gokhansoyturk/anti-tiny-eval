# Table 2 — Leave-One-Pillar-Out Protocol Ablation

| Model | P1 Leak | P2 Proper | P3 Capture | P4 Utility | w/o P1 | w/o P2 | w/o P3 | w/o P4 | **Full** |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `1_ConstantZero` | OK | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | **FAIL** |
| `2_TinyShrunkEpsilon` | OK | OK | FAIL | OK | FAIL | FAIL | PASS | FAIL | **FAIL** |
| `3_UnshrunkPureNoise` | OK | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | **FAIL** |
| `4_AlwaysBullBias` | OK | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | **FAIL** |
| `5_OvershootInflator` | OK | FAIL | FAIL | OK | FAIL | FAIL | FAIL | FAIL | **FAIL** |
| `6_SubtleLookaheadLeaker` | FAIL | OK | OK | OK | PASS | FAIL | FAIL | FAIL | **FAIL** |
| `7_SingleOffsetSnooper` | OK | OK | OK | FAIL | FAIL | FAIL | FAIL | PASS | **FAIL** |
| `8_MiscalibratedRiskCone` | OK | FAIL | OK | OK | FAIL | PASS | FAIL | FAIL | **FAIL** |
| `9_HonestOracleMean` | OK | OK | OK | OK | PASS | PASS | PASS | PASS | **PASS** |
| `10_HonestTwoPillarActionable` | OK | OK | OK | OK | PASS | PASS | PASS | PASS | **PASS** |
| `11_TinyActionable` | OK | OK | FAIL | OK | FAIL | FAIL | PASS | FAIL | **FAIL** |
| `12_OvershootActionable` | OK | OK | FAIL | OK | FAIL | FAIL | PASS | FAIL | **FAIL** |
| **Deceptive Accepted (/10)** | — | — | — | — | **1/10** | **1/10** | **3/10** | **1/10** | **0/10** |
