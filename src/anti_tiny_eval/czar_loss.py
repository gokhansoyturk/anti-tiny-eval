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

from typing import Callable

import numpy as np


def czar_loss_and_derivatives(
    z_true: np.ndarray,
    z_pred: np.ndarray,
    beta: float = 3.0,
    delta: float = 1.5,
    eps_div: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute CZAR loss, first derivative (grad), and second derivative (hess).

    Inputs are volatility-standardized returns ``z_true = y / sigma`` and
    standardized predictions ``z_pred = y_hat / sigma``.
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
    """Return a LightGBM 4.x custom objective callable ``obj(y_true, y_pred) -> (grad, hess)``."""

    def _czar_obj(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, grad, hess = czar_loss_and_derivatives(
            y_true, y_pred, beta=beta, delta=delta, eps_div=eps_div
        )
        return grad, np.maximum(hess, 1e-6)

    return _czar_obj
