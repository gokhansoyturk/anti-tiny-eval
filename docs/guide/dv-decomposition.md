# DV Decomposition & Mathematical Foundations

This page summarizes the core identities implemented in `anti_tiny_eval.dv_decomposition` and `anti_tiny_eval.proper_scoring`.

## Exact Zero-Parameter 3-Way DV Decomposition (Proposition 3)

Define strict non-zero directional agreement $s_t = \mathbb{I}(\hat{y}_t y_t > 0)$, ratio $c_t = \hat{y}_t / y_t$ (for $|y_t| > 0$), and the bounded 1D capture index (symmetric IoU):

$$
X_t = \mathbb{I}(c_t > 0)\,\min\!\left(c_t, \frac{1}{c_t}\right)
    = \mathbb{I}(\hat{y}_t y_t > 0)\,\frac{\min(|\hat{y}_t|, |y_t|)}{\max(|\hat{y}_t|, |y_t|)}
    \in [0, 1].
$$

Every observation decomposes **pointwise and without remainders**:

$$
\underbrace{|y_t|\,\mathbb{I}(c_t > 0)}_{\mathrm{DV}_t}
= \underbrace{|y_t|\,X_t}_{\mathrm{DV}_{\mathrm{cap}}}
+ \underbrace{\mathbb{I}(0 < c_t < 1)(|y_t| - |\hat{y}_t|)}_{\mathrm{DV}_{\mathrm{tiny}}}
+ \underbrace{\mathbb{I}(c_t > 1)|y_t|\left(1 - \frac{|y_t|}{|\hat{y}_t|}\right)}_{\mathrm{DV}_{\mathrm{over}}}.
$$

In `pointwise_decomposition(y, yhat, sigma=...)`, the same exact identity also holds for:

- **Directional accuracy:** `same_sign == x_cap + d_tiny + d_over`.
- **Volatility-standardized DV** (when `sigma` is supplied): `dv_total_z == dv_cap_z + dv_tiny_z + dv_over_z`.
- **Harmonic smooth diagnostic:** $\phi_{\mathrm{harm}}(c_t) = \frac{2 \hat{y}_t y_t}{\hat{y}_t^2 + y_t^2}$, giving `cmdv = |y_t| * phi_harm`.

## Layer-Cake Capture Profile & `AUC_cap`

The threshold-free capture curve over shocks $|z_t| \ge \tau$ is:

$$
C(u \mid \tau) = \mathbb{P}\!\left(X_t \ge u \;\middle|\; |z_t| \ge \tau\right), \quad u \in [0, 1].
$$

By the Layer-Cake identity, the area under the curve equals the conditional mean capture index:

$$
\mathrm{AUC}_{\mathrm{cap}}(\tau) = \int_0^1 C(u \mid \tau)\,du = \mathbb{E}\!\left[X_t \;\middle|\; |z_t| \ge \tau\right].
$$

`capture_profile_curve(y, yhat, sigma=sigma, tau=1.0)` returns both `auc_layer_cake` (exact mean of $X_t$) and `auc_trapezoid` (numerical trapezoid rule over `u_grid`), alongside legacy comparison rates (`legacy_real_hit_40`, `legacy_tiny_false_hit`).

## Propositions 1 & 2: Analytical Gaussian Benchmarks

Under $y = \mu + \varepsilon$ with $\mu \perp \varepsilon$, $\mathrm{Var}(y) = \sigma_y^2$, and $\mathrm{Var}(\mu) = R^2 \sigma_y^2$, conditional on $y = z \sigma_y$:

- **Oracle Bayes-optimal mean (Proposition 1 — Oracle Shrinkage Trap):**
  $c^* = \mu / y \sim \mathcal{N}\!\left(R^2, \frac{R^2(1 - R^2)}{z^2}\right)$.
- **Zero-skill inflated noise (Proposition 2):**
  $c_{\mathrm{noise}} \sim \mathcal{N}\!\left(0, \frac{r^2}{z^2}\right)$ where $r = \sigma_{\hat{y}} / \sigma_y$.

```python
from anti_tiny_eval import theorem1_gaussian_analytical

ana = theorem1_gaussian_analytical(r2=0.04, z_abs=2.0, noise_dispersion_r=1.0)
print(
    f"Oracle E[X]={ana['oracle_expected_x']:.3f} vs "
    f"Noise E[X]={ana['noise_expected_x']:.3f}"
)
```

## Proposition 4: Power-Capture Optimal Scale

`power_capture_optimal_scale(p=1.0, dist="normal", df=5.0, tau=0.0)` solves for the Bayes-optimal constant scale $\kappa^*$ maximizing:

$$
\mathbb{E}\!\left[|Z|^p X(Z, \kappa) \;\middle|\; |Z| \ge \tau\right]
$$

under symmetric unit-variance Normal or Student-$t$ innovations (`df > max(p, 2.0)`), returning `kappa_star`, `hazard_at_opt` (uniqueness criterion $H_p > 1$), and the zero-SNR truncated excursion $\theta^+ = \mathbb{E}[Z \mid Z > 0]$.

## Proper Two-Pillar Hurdle Score

In `"actionable"` mode, `hurdle_two_pillar_score(y, p_pos, theta_pos, theta_neg, sigma_exog)` evaluates the strictly consistent indicator-localized score combining binary Brier loss with exogenous-volatility-normalized positive/negative excursion MSE.

!!! warning "Always supply an exogenous shared `sigma_exog`"
    Passing forecaster-issued volatility into the denominator breaks strict consistency because models can drive the excursion loss toward zero by sending $\sigma \to \infty$.

## Paired HAC Comparison Tests

To test whether Model B significantly improves over Model A across any DV component (`dv_total`, `dv_cap`, `dv_tiny`, `dv_over`, `cmdv`, `x_cap`):

```python
from anti_tiny_eval import dv_decomposition_hac_test

hac = dv_decomposition_hac_test(y, yhat_a, yhat_b, sigma=sigma, tau=1.0, nlags=4)
print(hac["dv_cap"])
```
