"""Closed-form convex piecewise-quadratic CZAR-style asymmetric objective.

Implements the five structural axioms of the Composite Zero-Agnostic Return
(CZAR) loss (Pfeffer, Kruijssen, Stecker & Longmore, 2026; arXiv:2609.36061):
  1. Strict convexity in ``z_pred`` for any fixed ``z_true`` (``hess > 0``).
  2. Direction-aligned asymmetry that vanishes smoothly at ``z_true == 0``.
  3. Near-linear (Pseudo-Huber) penalization in Region A (undershoot / wrong sign).
  4. Quadratic divergence floor ``eps_div`` preventing unbounded overshoot.
  5. Closed-form analytical gradient and Hessian for GBDT frameworks (LightGBM).
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
from scipy import integrate, stats


def czar_loss_and_derivatives(
    z_true: np.ndarray,
    z_pred: np.ndarray,
    beta: float = 3.0,
    delta: float = 1.5,
    eps_div: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Compute CZAR loss, first derivative (grad), and second derivative (hess).

    Inputs are volatility-standardized returns ``z_true = y / sigma`` and
    standardized predictions ``z_pred = y_hat / sigma``. Note that for
    ``beta * |z_true| > 0`` the loss is $C^{1,1}$ (piecewise-$C^2$):
    its first derivative is continuous at ``e = 0`` (``grad = 0``), while the
    branch Hessians are ``1 + eps_div`` for ``e <= 0`` vs.
    ``beta_eff * (1 + eps_div)`` for ``e > 0``.

    Parameters
    ----------
    z_true:
        Realized volatility-standardized returns $z_t = y_t / \sigma_t$.
    z_pred:
        Predicted volatility-standardized returns $\hat{z}_t = \hat{y}_t / \sigma_t$.
    beta:
        Asymmetry parameter controlling overshoot attenuation via
        $\beta_{\mathrm{eff}}(z) = 1 / (1 + \beta |z|)$. Clamped at ``>= 0``.
    delta:
        Pseudo-Huber transition scale for Region A (undershoot or wrong sign).
        Clamped at ``>= 1e-4``.
    eps_div:
        Positive quadratic divergence floor preventing unbounded overshoot.
        Clamped at ``>= 1e-6``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Elementwise arrays ``(loss, grad, hess)`` with the same shape as ``z_true``.
    """
    z = np.asarray(z_true, dtype=np.float64)
    zh = np.asarray(z_pred, dtype=np.float64)
    b = max(float(beta), 0.0)
    d = max(float(delta), 1e-4)
    ed = max(float(eps_div), 1e-6)

    loss = np.empty_like(z, dtype=np.float64)
    grad = np.empty_like(z, dtype=np.float64)
    hess = np.empty_like(z, dtype=np.float64)

    zero_mask = np.abs(z) <= 1e-12
    nz_mask = ~zero_mask

    # Exact symmetry at z_true == 0: Pseudo-Huber + divergence floor
    if np.any(zero_mask):
        z0 = zh[zero_mask]
        u0 = z0 / d
        sq0 = np.sqrt(1.0 + u0 * u0)
        loss[zero_mask] = (d * d) * (sq0 - 1.0) + 0.5 * ed * (z0 * z0)
        grad[zero_mask] = (z0 / sq0) + ed * z0
        hess[zero_mask] = (1.0 / (sq0 * sq0 * sq0)) + ed

    if np.any(nz_mask):
        zn = z[nz_mask]
        zhn = zh[nz_mask]
        s = np.where(zn > 0.0, 1.0, -1.0)
        e = s * (zhn - zn)
        beta_eff = 1.0 / (1.0 + b * np.abs(zn))

        reg_a = e <= 0.0  # Undershoot or wrong direction
        reg_b = ~reg_a  # Correct-direction overshoot

        l_n = np.empty_like(zn, dtype=np.float64)
        g_n = np.empty_like(zn, dtype=np.float64)
        h_n = np.empty_like(zn, dtype=np.float64)

        if np.any(reg_a):
            ea = e[reg_a]
            sa = s[reg_a]
            ua = ea / d
            sqa = np.sqrt(1.0 + ua * ua)
            l_n[reg_a] = (d * d) * (sqa - 1.0) + 0.5 * ed * (ea * ea)
            g_n[reg_a] = sa * ((ea / sqa) + ed * ea)
            h_n[reg_a] = (1.0 / (sqa * sqa * sqa)) + ed

        if np.any(reg_b):
            eb = e[reg_b]
            sb = s[reg_b]
            cb = beta_eff[reg_b] * (1.0 + ed)
            l_n[reg_b] = 0.5 * cb * (eb * eb)
            g_n[reg_b] = sb * cb * eb
            h_n[reg_b] = cb

        loss[nz_mask] = l_n
        grad[nz_mask] = g_n
        hess[nz_mask] = h_n

    return loss, grad, hess


def make_lgbm_czar_objective(
    beta: float = 3.0,
    delta: float = 1.5,
    eps_div: float = 0.05,
) -> Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Return a LightGBM 4.x custom objective callable ``obj(y_true, y_pred) -> (grad, hess)``.

    Parameters
    ----------
    beta:
        Asymmetry parameter passed to ``czar_loss_and_derivatives``.
    delta:
        Pseudo-Huber transition scale passed to ``czar_loss_and_derivatives``.
    eps_div:
        Quadratic divergence floor passed to ``czar_loss_and_derivatives``.

    Returns
    -------
    Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
        Objective function returning ``(grad, hess)`` with ``hess`` floored at ``1e-6``.
    """

    def _czar_obj(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, grad, hess = czar_loss_and_derivatives(
            y_true, y_pred, beta=beta, delta=delta, eps_div=eps_div
        )
        return grad, np.maximum(hess, 1e-6)

    return _czar_obj


def pksl_correlated_beta(alpha: float) -> float:
    r"""Return PKSL (Pfeffer et al., 2026) correlated asymmetry parameter ``beta*(alpha)``.

    Computes $\beta^*(\alpha) = 4.2 \alpha^{0.56} + 27.0 \alpha^{2.17}$.

    Parameters
    ----------
    alpha:
        Positive quadratic curvature parameter (clamped at ``>= 1e-6``).

    Returns
    -------
    float
        Correlated asymmetry parameter ``beta*(alpha)``.
    """
    a = max(float(alpha), 1e-6)
    return float(4.2 * (a ** 0.56) + 27.0 * (a ** 2.17))


def pksl_czar_loss_and_derivatives(
    z_true: np.ndarray,
    z_pred: np.ndarray,
    alpha: float = 1.0,
    beta: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Exact original kinked ($C^0$) PKSL CZAR loss and derivatives (arXiv:2609.36061).

    Region A (``s * z_pred <= |z_true|``, undershoot / wrong sign) includes the
    unsmoothed linear term ``(1 - b_eff) * |z_pred - z_true|`` creating a positive
    first-derivative jump ``1 - b_eff = beta * |z| / (1 + beta * |z|)`` at
    ``z_pred = z_true``.

    Parameters
    ----------
    z_true:
        Realized volatility-standardized returns.
    z_pred:
        Predicted volatility-standardized returns.
    alpha:
        Quadratic curvature parameter (clamped at ``>= 1e-6``).
    beta:
        Asymmetry parameter. If ``None``, uses ``pksl_correlated_beta(alpha)``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Elementwise arrays ``(loss, grad, hess)``. Uses the valid subgradient
        ``0.0`` at the exact kink ``|z_pred - z_true| <= 1e-12``.
    """
    z = np.asarray(z_true, dtype=np.float64)
    zh = np.asarray(z_pred, dtype=np.float64)
    a_par = max(float(alpha), 1e-6)
    b_par = pksl_correlated_beta(a_par) if beta is None else max(float(beta), 0.0)

    abs_z = np.abs(z)
    dz = np.abs(zh - z)
    s = np.where(z >= 0.0, 1.0, -1.0)
    u = s * zh
    b_eff = 1.0 / (1.0 + b_par * abs_z)

    reg_a = u <= abs_z
    loss = np.empty_like(z, dtype=np.float64)
    grad = np.empty_like(z, dtype=np.float64)
    hess = np.empty_like(z, dtype=np.float64)

    if np.any(reg_a):
        dza = dz[reg_a]
        ba = b_eff[reg_a]
        diff_a = zh[reg_a] - z[reg_a]
        loss[reg_a] = (1.0 - ba) * dza + 0.5 * a_par * (dza * dza)
        # Valid subgradient 0.0 at exact kink dz <= 1e-12
        sgn_a = np.where(dza <= 1e-12, 0.0, np.sign(diff_a))
        grad[reg_a] = ((1.0 - ba) + a_par * dza) * sgn_a
        hess[reg_a] = a_par

    reg_b = ~reg_a
    if np.any(reg_b):
        dzb = dz[reg_b]
        bb = b_eff[reg_b]
        diff_b = zh[reg_b] - z[reg_b]
        cb = bb * a_par
        loss[reg_b] = 0.5 * cb * (dzb * dzb)
        grad[reg_b] = cb * diff_b
        hess[reg_b] = cb

    return loss, grad, hess


def make_lgbm_pksl_czar_objective(
    alpha: float = 1.0,
    beta: float | None = None,
) -> Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Return a LightGBM 4.x custom objective for the exact kinked PKSL CZAR loss.

    Parameters
    ----------
    alpha:
        Quadratic curvature parameter passed to ``pksl_czar_loss_and_derivatives``.
    beta:
        Asymmetry parameter; if ``None``, uses ``pksl_correlated_beta(alpha)``.

    Returns
    -------
    Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
        Objective function returning ``(grad, hess)`` with ``hess`` floored at ``1e-6``.
    """

    def _pksl_obj(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, grad, hess = pksl_czar_loss_and_derivatives(
            y_true, y_pred, alpha=alpha, beta=beta
        )
        return grad, np.maximum(hess, 1e-6)

    return _pksl_obj


def pksl_initial_bayes_slope(alpha: float = 1.0, beta: float | None = None) -> float:
    r"""Exact local Bayes slope $d\hat{z}^*/d\mu\big|_{\mu=0}$ of PKSL CZAR under $\mathcal{N}(0, 1)$.

    Evaluates Proposition 5:

    $$
    \left.\frac{d\hat{z}^*}{d\mu}\right|_{\mu=0}
    = 1 + \frac{2}{\alpha}\int_0^\infty \frac{\beta z^2}{1 + \beta z}\phi(z)\,dz.
    $$

    Parameters
    ----------
    alpha:
        Quadratic curvature parameter (clamped at ``>= 1e-6``).
    beta:
        Asymmetry parameter. If ``None``, uses ``pksl_correlated_beta(alpha)``.

    Returns
    -------
    float
        Exact local Bayes slope at zero signal ($\mu = 0$). Returns ``1.0``
        when ``beta <= 0``.
    """
    a_par = max(float(alpha), 1e-6)
    b_par = pksl_correlated_beta(a_par) if beta is None else max(float(beta), 0.0)
    if b_par <= 0.0:
        return 1.0
    integral, _ = integrate.quad(
        lambda z: (b_par * z * z / (1.0 + b_par * z)) * float(stats.norm.pdf(z)),
        0.0,
        np.inf,
        epsabs=1e-11,
        epsrel=1e-9,
        limit=200,
    )
    return float(1.0 + (2.0 / a_par) * integral)
