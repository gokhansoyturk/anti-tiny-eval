# Quickstart

This walkthrough installs `anti-tiny-eval`, runs the zero-parameter `DV` decomposition, evaluates a model with the Four-Pillar Admissibility Protocol, and explains how to choose `target_mode`.

## 1. Install

=== "Core only (`numpy` + `scipy`)"

    ```bash
    pip install anti-tiny-eval
    ```

=== "With experiment & walk-forward extras"

    ```bash
    pip install "anti-tiny-eval[experiments]"
    ```

=== "From source (editable)"

    ```bash
    git clone https://github.com/gokhansoyturk/anti-tiny-eval.git
    cd anti-tiny-eval
    pip install -e ".[experiments,dev,docs]"
    ```

## 2. Expose the "Tiny-Forecast" Illusion

A forecast scaled down by $0.05\times$ preserves **100%** directional accuracy (`DA`) and **100%** Blaskowitz–Herwartz `DV`, yet captures less than 5% of realized magnitude:

```python
import numpy as np
from anti_tiny_eval import dv_decomposition_metrics

rng = np.random.default_rng(42)
y = rng.normal(0.0, 0.02, size=500)
yhat_tiny = 0.05 * y
sigma = np.full_like(y, 0.02)

dv = dv_decomposition_metrics(y, yhat_tiny, sigma=sigma, tau=1.0)
print(f"DA        : {dv['da']:.3f}")
print(f"DV_cap    : {dv['dv_capture_share']:.3f}")
print(f"DV_tiny   : {dv['dv_tiny_illusion_share']:.3f}")
print(f"DV_over   : {dv['dv_overshoot_share']:.3f}")
print(f"AUC_cap   : {dv['auc_cap']:.3f}")
print(f"Regime    : {dv['shrinkage_regime']}")
```

Notice that `dv_decomposition_metrics` returns both:

- Nested summaries under `dv["unconditional"]`, `dv["event"]` ($|z_t| \ge \tau$), and `dv["big"]` ($|z_t| \ge \tau_{\text{big}}$).
- Top-level convenience mirrors of the `event` subset (except `legacy_tiny_false_hit`, which mirrors `big`).

## 3. Run the Four-Pillar Protocol

Wrap realized returns, forecasts, causal volatility, and optional quantiles/leakage diagnostics inside `ForecastBundle`:

```python
from anti_tiny_eval import (
    ForecastBundle,
    ProtocolConfig,
    evaluate_four_pillar_protocol,
)

bundle = ForecastBundle(
    name="my_model",
    y=y,
    yhat=yhat_tiny,
    sigma=sigma,
    horizon=5,
    target_mode="unconditional",
    mutant_max_diff=0.0,  # populate from P1 leakage test in production
    batch_max_diff=0.0,   # populate from cross_window_perturbation_test
    n_trials=1,
    cost_bps=4.0,
)

result = evaluate_four_pillar_protocol(bundle, config=ProtocolConfig())
print("Admitted:", result.passed)
for pillar, ok in result.pillar_passed.items():
    print(f"  {pillar}: {'PASS' if ok else 'FAIL'} -> {result.pillar_reasons[pillar]}")
```

`ProtocolResult` exposes:

- `passed`: `True` only when every enabled pillar passes.
- `pillar_passed`: per-pillar boolean verdict dict (`P1_leakage`, `P2_proper`, `P3_capture`, `P4_utility`).
- `pillar_reasons`: human-readable failure messages for every tripped check.
- `metrics`: flat dict with all computed diagnostics across P1–P4.

## 4. Choosing `target_mode`

| Mode | Intended Forecast Object | What P3 Checks |
| :--- | :--- | :--- |
| `"unconditional"` *(default)* | Bayes conditional mean $\hat{\mu}_t = \mathbb{E}[y_t \mid \mathcal{F}_t]$ (e.g., MSE, Ridge, LightGBM) | Separates Type I (rational Bayes) from Type II (pathological) shrinkage via `corr`, `dispersion_ratio`, and Mincer–Zarnowitz `mz_beta`, plus `dv_overshoot_share <= 0.30`. |
| `"actionable"` | Two-Pillar conditional magnitude target $\hat{\theta}_t^+ / \hat{\theta}_t^-$ paired with `p_pos` | Enforces `dv_capture_share >= 0.25`, `dv_tiny_illusion_share <= 0.65`, `dv_overshoot_share <= 0.30`, and `auc_cap >= 0.15`, while P2 checks `brier_skill > 0.0`. |

!!! tip "Use the synthetic red-team suite to test your pipeline"
    Try running `simulate_red_team_dgp()` and `build_red_team_suite(dgp)` from `anti_tiny_eval.red_team` to inspect 12 reference bundles (10 adversarial + 2 honest) against both `evaluate_four_pillar_protocol` and `evaluate_legacy_protocols`.
