# Four-Pillar Admissibility Protocol

`evaluate_four_pillar_protocol` audits a `ForecastBundle` across four non-redundant pillars. A model is admitted (`result.passed == True`) if and only if **every enabled pillar** passes.

```mermaid
flowchart LR
    B["ForecastBundle"] --> P1["P1: Causal Leakage"]
    B --> P2["P2: Proper Scoring & Timing"]
    B --> P3["P3: DV Decomposition & Shrinkage"]
    B --> P4["P4: Multi-Offset Utility & Overfit"]
    P1 --> V{"All Enabled Pass?"}
    P2 --> V
    P3 --> V
    P4 --> V
```

## Pillar Breakdown & Default `ProtocolConfig` Thresholds

### P1 — Causal Leakage Invariance (`P1_leakage`)

Verifies that predictions are invariant to future edits and cross-window batch contamination.

| Parameter | Default | Rule |
| :--- | :---: | :--- |
| `mutant_atol` | `1e-6` | `mutant_max_diff <= 1e-6` (and finite) |
| `batch_atol` | `1e-5` | `batch_max_diff <= 1e-5` (and finite) |

See [Leakage Auditing](leakage-auditing.md) for how to compute `mutant_max_diff`, `batch_max_diff`, and the Tier-0 black-box hinge screen.

### P2 — Strictly Proper Probabilistic & Timing Calibration (`P2_proper`)

Optional quantile metrics (`q_mat`, `q_ref`) and binary probability metrics (`p_pos`) are checked whenever supplied on `ForecastBundle`.

| Parameter | Default | Mode | Rule |
| :--- | :---: | :--- | :--- |
| `max_q_crossing` | `0.001` | both (if `q_mat`) | Quantile crossing rate $\le 0.001$ |
| `pi80_low`, `pi80_high` | `0.65`, `0.93` | both (if `q_mat` has 0.10, 0.90) | 80% PI empirical coverage in `[0.65, 0.93]` |
| `min_crps_skill` | `-0.02` | both (if `q_mat` and `q_ref`) | `CRPS Skill >= -0.02` |
| `min_cc_p` | `0.001` | both (if `q_mat` has 0.10, 0.90) | Phase-shifted Cauchy-combined `Christoffersen CCp >= 0.001` |
| `min_balanced_da` | `0.48` | both | `balanced_directional_accuracy >= 0.48` |
| *Sign-collapse guard* | `0.08`, `0.92` | both (when `0.25 <= actual_pos_rate <= 0.75`) | Rejects `pred_pos_rate < 0.08` or `> 0.92` |
| `max_mae_vs_zero_uncond` | `1.05` | `unconditional` | `MAE / MAE_zero <= 1.05` |
| `min_corr` | `0.02` | both | `corr > 0.02` |
| `max_cw_p_uncond` | `0.15` | `unconditional` | `cw_p < 0.15` **or** `crps_skill > 0.005` |
| `max_cw_p_actionable` | `0.20` | `actionable` | `cw_p < 0.20` **or** `crps_skill >= 0.0` |
| *Brier skill guard* | `0.0` | `actionable` (if `p_pos`) | `brier_skill > 0.0` |

### P3 — Zero-Parameter `DV` Decomposition & Excess-Shrinkage Guard (`P3_capture`)

Evaluated on shock events $|z_t| = |y_t| / \sigma_t \ge$ `event_tau` (default `1.0`).

| Parameter | Default | Mode | Rule |
| :--- | :---: | :--- | :--- |
| `event_tau` | `1.0` | both | Event shock threshold in $\sigma$ units |
| `big_tau` | `1.2` | both | Large-shock threshold for `legacy_tiny_false_hit` reporting |
| `max_dv_overshoot_share` | `0.30` | both | `dv_overshoot_share <= 0.30` |
| `uncond_min_mz_beta`, `uncond_max_mz_beta` | `0.35`, `2.20` | `unconditional` | `0.35 <= mz_beta <= 2.20` |
| `uncond_min_disp_per_corr` | `0.45` | `unconditional` | `dispersion_ratio >= 0.45 * max(corr, 0.04)` |
| `uncond_corr_floor` | `0.04` | `unconditional` | Floor on `corr` in excess-shrinkage guard |
| `max_dispersion_ratio` | `2.0` | `unconditional` | `dispersion_ratio <= 2.0` |
| `actionable_min_dv_capture_share` | `0.25` | `actionable` | `dv_capture_share >= 0.25` |
| `actionable_max_dv_tiny_share` | `0.65` | `actionable` | `dv_tiny_illusion_share <= 0.65` |
| `actionable_min_auc_cap` | `0.15` | `actionable` | `auc_cap >= 0.15` |

### P4 — Multi-Offset Post-Cost Utility & Overfitting Defense (`P4_utility`)

Evaluated across all $H$ non-overlapping phase-shifted schedules (`offset = 0 .. H-1`).

| Parameter | Default | Rule |
| :--- | :---: | :--- |
| `min_mean_net_sharpe` | `0.15` | `mean_net_sharpe >= 0.15` |
| `min_offset_net_sharpe` | `-0.25` | `min_offset_net_sharpe > -0.25` |
| *Two-half IC guard* | `> 0` | Spearman IC strictly positive in both chronological halves |
| `min_dsr` | `0.50` | `DSR >= 0.50` (checked when `n_trials > 1`) |
| `max_cscv_pbo` | `0.50` | `CSCV_PBO <= 0.50` (checked when `trial_returns_matrix` yields a finite value) |

## Legacy Comparison & Pillar Ablation

Use the built-in helpers to compare against 6 single-axis legacy protocols (`MSE_DM`, `MAE_DA`, `EEDF_DV`, `DispersionMatched_DM`, `NaiveCapture_Only`, `SingleOffset_Sharpe`) and perform leave-one-pillar-out ablations:

```python
from anti_tiny_eval import evaluate_legacy_protocols, run_protocol_ablation

legacy = evaluate_legacy_protocols(bundle)
for proto, info in legacy.items():
    print(f"{proto:22s}: {'PASS' if info['passed'] else 'FAIL'}")

ablation = run_protocol_ablation(bundle)
for label, res in ablation.items():
    print(f"{label:16s}: {'PASS' if res.passed else 'FAIL'}")
```
