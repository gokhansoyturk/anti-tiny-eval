# Leakage Auditing

`anti_tiny_eval.leakage_audit` provides **white-box causal invariance tests** (used to populate `ForecastBundle.mutant_max_diff` and `batch_max_diff` for Pillar P1) plus a **Tier-0 black-box forensic screen** when model internals are unavailable.

## White-Box Tests (Required for P1)

### 1. Non-Monotonic Future-Corruption Mutant (Recommended)

`non_monotonic_future_corruption_test` inverts and permutes strictly future log-returns (`index > cutoff_idx`) for price series, or negates and permutes future entries for signed return series. Unlike positive affine shifts (`mutant_future_corruption_test`), it catches rank-only and sign-only lookahead channels.

```python
import numpy as np
from anti_tiny_eval import non_monotonic_future_corruption_test

def my_pipeline(prices: np.ndarray) -> np.ndarray:
    # Replace with your real feature + model pipeline
    rets = np.diff(np.log(np.maximum(prices, 1e-12)), prepend=np.log(prices[0]))
    return rets  # strictly causal

prices = 100.0 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 200)))
audit = non_monotonic_future_corruption_test(my_pipeline, prices, cutoff_idx=100, atol=1e-6)
print(audit)  # {'passed': True, 'max_abs_diff': 0.0, ...}
```

### 2. Targeted Cross-Window Batch Perturbation (Recommended)

`cross_window_perturbation_test` perturbs both an adjacent window (`W_1`) and a distant window (`W_{B-1}`) by `scale_mult=10.0` inside a **fixed-shape batch** and checks whether the prediction at `target_index=0` changes. Fixed-shape batching separates true cross-window coupling (e.g., `cross_learning=True` in time-series foundation models) from cuDNN fp32 batch-size reduction noise.

```python
import numpy as np
from anti_tiny_eval import cross_window_perturbation_test

windows = [np.random.default_rng(i).normal(0, 0.02, 32) for i in range(16)]

def clean_batch_fn(ws):
    return np.array([float(np.mean(w)) for w in ws])

audit = cross_window_perturbation_test(
    clean_batch_fn,
    windows,
    perturb_indices=(1, -1),
    target_index=0,
    scale_mult=10.0,
    atol=1e-5,
)
print(audit)
```

For simple environments without GPU reduction noise, `batch_independence_test` compares batched inference directly against `batch_size=1` inference per window.

## Tier-0 Black-Box Screen (`black_box_batch_hinge_test`)

When you only have historical predictions `(y, yhat, sigma)` without access to the model callable, `black_box_batch_hinge_test` scans candidate contiguous batch sizes $B$ (`(16, 32, 64, 128, 256)` by default) by projecting the zero-benchmark-centered normalized error

$$
d_t = \frac{|y_t - \hat{y}_t| - |y_t|}{\sigma_t}
$$

within each block of length $B$ onto:

- $g_1(j) = j / (B - 1)$ (nuisance linear staleness / drift), and
- $g_2(j) = \max(0, j - (B - 1 - H)) / H$ (local final-$H$ boundary cliff).

Orthogonality to $g_1$ suppresses false positives from periodic causal walk-forward retraining staleness. Statistical significance is calibrated across candidate $B$ values using a fold-wise cyclic-shift permutation max-$T$ test.

```python
from anti_tiny_eval import black_box_batch_hinge_test

screen = black_box_batch_hinge_test(
    y=y,
    yhat=yhat,
    sigma=sigma,
    horizon=5,
    candidate_batches=(16, 32, 64, 128, 256),
    n_perm=500,
    alpha=0.05,
    seed=42,
)
print(screen["flagged_leak"], screen["detected_batch_size"], screen["p_value"])
```

!!! warning "Scope of the black-box screen"
    `black_box_batch_hinge_test` is a **sufficient forensic screen** for contiguous chronological batching, **not** a necessary proof of causality. Shuffled batches or stride-1 sliding batches erase periodicity and require white-box P1 audits (`non_monotonic_future_corruption_test` and `cross_window_perturbation_test`).
