"""8-model objective suite and strictly purged expanding-origin walk-forward engine."""

from __future__ import annotations

import warnings
from typing import Any, Sequence

import numpy as np
import pandas as pd

# Preload lightgbm before sklearn/torch to prevent Windows OpenMP DLL load-order faults
try:
    import lightgbm as _lgb
except ImportError:  # pragma: no cover
    _lgb = None

from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.preprocessing import StandardScaler

from .czar_loss import make_lgbm_czar_objective
from .protocol import ForecastBundle

QUANTILES: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)

MODEL_NAMES: tuple[str, ...] = (
    "Zero_Baseline",
    "Ridge_MSE",
    "LGBM_MSE",
    "LGBM_MAE",
    "LGBM_CZAR",
    "LGBM_Pinball",
    "Neural_Pinball_CCC_MADL",
    "TwoPillar_Conditional",
)


def _lgbm_params(seed: int, n_estimators: int = 50) -> dict[str, Any]:
    return {
        "n_estimators": n_estimators,
        "max_depth": 3,
        "num_leaves": 7,
        "learning_rate": 0.05,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 5.0,
        "random_state": int(seed),
        "n_jobs": 4,
        "verbose": -1,
        "force_col_wise": True,
    }


def _apply_point_split_cqr(
    pred_cal: np.ndarray,
    y_cal: np.ndarray,
    sigma_cal: np.ndarray,
    pred_oos: np.ndarray,
    sigma_oos: np.ndarray,
    quantiles: tuple[float, ...] = QUANTILES,
) -> np.ndarray:
    r_cal = (y_cal - pred_cal) / np.maximum(sigma_cal, 1e-6)
    r_cal = r_cal[np.isfinite(r_cal)]
    if len(r_cal) < 10:
        q_resid = np.array([-1.28, -0.67, 0.0, 0.67, 1.28], dtype=np.float64)
    else:
        q_resid = np.quantile(r_cal, quantiles)
    q_mat = pred_oos[:, None] + np.maximum(sigma_oos, 1e-6)[:, None] * q_resid[None, :]
    return np.sort(q_mat, axis=1)


def _apply_quantile_split_cqr(
    q_cal: np.ndarray,
    y_cal: np.ndarray,
    sigma_cal: np.ndarray,
    q_oos: np.ndarray,
    sigma_oos: np.ndarray,
    alpha: float = 0.20,
) -> np.ndarray:
    q_cal_s = np.sort(q_cal, axis=1)
    sc_cal = np.maximum(sigma_cal, 1e-6)
    scores = np.maximum(q_cal_s[:, 0] - y_cal, y_cal - q_cal_s[:, -1]) / sc_cal
    scores = scores[np.isfinite(scores)]
    n_cal = len(scores)
    if n_cal < 10:
        q_adj = 0.0
    else:
        lvl = min(1.0, (1.0 - float(alpha)) * (1.0 + 1.0 / n_cal))
        q_adj = float(np.quantile(scores, lvl))

    out = np.sort(q_oos, axis=1).copy()
    sc_oos = np.maximum(sigma_oos, 1e-6)
    out[:, 0] -= q_adj * sc_oos
    out[:, -1] += q_adj * sc_oos
    return np.sort(out, axis=1)


def _fit_predict_neural_pinball_ccc_madl(
    x_tr: np.ndarray,
    z_tr: np.ndarray,
    x_cal: np.ndarray,
    x_oos: np.ndarray,
    *,
    seed: int,
    epochs: int = 35,
    hidden: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Train compact residual MLP with Pinball + (1 - Lin's CCC) + smooth MADL."""
    import torch
    import torch.nn as nn

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(min(2, max(1, prev_threads)))
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    try:
        in_dim = x_tr.shape[1]
        n_q = len(QUANTILES)

        class _ResQuantileMLP(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.in_proj = nn.Linear(in_dim, hidden)
                self.block = nn.Sequential(
                    nn.GELU(),
                    nn.Dropout(0.15),
                    nn.Linear(hidden, hidden),
                    nn.GELU(),
                    nn.Dropout(0.15),
                )
                self.head = nn.Linear(hidden, n_q)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.in_proj(x)
                h = h + self.block(h)
                return self.head(h)

        net = _ResQuantileMLP()
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

        xt = torch.tensor(x_tr, dtype=torch.float32)
        zt = torch.tensor(z_tr, dtype=torch.float32)
        q_t = torch.tensor(QUANTILES, dtype=torch.float32)

        net.train()
        for _ in range(epochs):
            opt.zero_grad()
            out = net(xt)  # (N, 5)
            err = zt.unsqueeze(-1) - out
            pb_loss = torch.maximum(q_t * err, (q_t - 1.0) * err).mean()

            med = out[:, 2]
            mx = med.mean()
            my = zt.mean()
            dx = med - mx
            dy = zt - my
            vx = (dx * dx).mean() + 1e-6
            vy = (dy * dy).mean() + 1e-6
            cov = (dx * dy).mean()
            ccc = (2.0 * cov) / (vx + vy + (mx - my) ** 2 + 1e-6)
            madl = -(torch.tanh(med) * zt).mean()

            loss = 0.67 * pb_loss + 0.25 * (1.0 - ccc) + 0.08 * madl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()

        net.eval()
        with torch.no_grad():
            q_cal_z = net(torch.tensor(x_cal, dtype=torch.float32)).numpy().astype(np.float64)
            q_oos_z = net(torch.tensor(x_oos, dtype=torch.float32)).numpy().astype(np.float64)
        return np.sort(q_cal_z, axis=1), np.sort(q_oos_z, axis=1)
    finally:
        if torch.get_num_threads() != prev_threads:
            torch.set_num_threads(prev_threads)


def _fit_predict_two_pillar(
    x_tr: np.ndarray,
    z_tr: np.ndarray,
    x_cal: np.ndarray,
    x_oos: np.ndarray,
) -> dict[str, np.ndarray]:
    """Fit Head 1 (Logistic P(y>0)) and Head 2 (conditional Ridge magnitudes)."""
    y_bin = (z_tr > 0.0).astype(np.int64)
    if len(np.unique(y_bin)) < 2:
        const_p = float(np.mean(y_bin))
        p_cal = np.full(len(x_cal), const_p, dtype=np.float64)
        p_oos = np.full(len(x_oos), const_p, dtype=np.float64)
    else:
        clf = LogisticRegression(C=0.2, max_iter=300)
        clf.fit(x_tr, y_bin)
        p_cal = clf.predict_proba(x_cal)[:, 1].astype(np.float64)
        p_oos = clf.predict_proba(x_oos)[:, 1].astype(np.float64)

    pos_mask = z_tr > 0.0
    neg_mask = ~pos_mask
    alphas = (5.0, 25.0, 100.0, 500.0)

    if int(np.sum(pos_mask)) >= 15:
        reg_pos = RidgeCV(alphas=alphas)
        reg_pos.fit(x_tr[pos_mask], z_tr[pos_mask])
        th_pos_cal = np.maximum(reg_pos.predict(x_cal), 0.15)
        th_pos_oos = np.maximum(reg_pos.predict(x_oos), 0.15)
    else:
        fb_pos = max(float(np.mean(z_tr[pos_mask])) if np.any(pos_mask) else 0.75, 0.15)
        th_pos_cal = np.full(len(x_cal), fb_pos, dtype=np.float64)
        th_pos_oos = np.full(len(x_oos), fb_pos, dtype=np.float64)

    if int(np.sum(neg_mask)) >= 15:
        reg_neg = RidgeCV(alphas=alphas)
        reg_neg.fit(x_tr[neg_mask], z_tr[neg_mask])
        th_neg_cal = np.minimum(reg_neg.predict(x_cal), -0.15)
        th_neg_oos = np.minimum(reg_neg.predict(x_oos), -0.15)
    else:
        fb_neg = min(float(np.mean(z_tr[neg_mask])) if np.any(neg_mask) else -0.75, -0.15)
        th_neg_cal = np.full(len(x_cal), fb_neg, dtype=np.float64)
        th_neg_oos = np.full(len(x_oos), fb_neg, dtype=np.float64)

    mu_cal_z = p_cal * th_pos_cal + (1.0 - p_cal) * th_neg_cal
    mu_oos_z = p_oos * th_pos_oos + (1.0 - p_oos) * th_neg_oos
    act_oos_z = np.where(p_oos >= 0.5, th_pos_oos, th_neg_oos)

    return {
        "p_pos_oos": np.clip(p_oos, 1e-6, 1.0 - 1e-6),
        "mu_cal_z": mu_cal_z,
        "mu_oos_z": mu_oos_z,
        "act_oos_z": act_oos_z,
    }


def run_purged_walk_forward(
    df_feat: pd.DataFrame,
    feature_cols: Sequence[str],
    horizon: int,
    *,
    model_names: Sequence[str] = MODEL_NAMES,
    min_train: int = 750,
    step: int = 125,
    cal_frac: float = 0.20,
    cost_bps: float = 4.0,
    annual_days: float = 252.0,
    seed: int = 42,
    asset_name: str = "",
) -> dict[str, ForecastBundle]:
    """Run strictly purged expanding-origin walk-forward across selected models.

    Requires optional ``[experiments]`` dependencies (``pandas``,
    ``scikit-learn``, ``lightgbm``, and ``torch`` when running
    ``Neural_Pinball_CCC_MADL``).

    At fold starting at ``fold_start`` predicting ``[fold_start, fold_end)``:

    - Purged training/calibration pool strictly ends at ``fold_start - horizon``
      (exclusive), ensuring zero unsettled targets enter scaling, fitting, or CQR.
    - An additional ``horizon``-bar purge gap separates inner-train and inner-cal.

    Parameters
    ----------
    df_feat:
        Feature DataFrame containing ``feature_cols``, ``sigma_h``, and ``y_h``
        (e.g., returned by ``build_causal_features``).
    feature_cols:
        Names of strictly causal feature columns used as model inputs.
    horizon:
        Forecast horizon ``H`` in bars (used for both purging gaps).
    model_names:
        Subset of ``MODEL_NAMES`` to train and evaluate.
    min_train:
        Starting index of the first out-of-sample evaluation fold.
    step:
        Number of bars per out-of-sample walk-forward fold.
    cal_frac:
        Fraction of the purged history reserved for split conformal calibration.
    cost_bps:
        One-way transaction cost in basis points stored on each returned bundle.
    annual_days:
        Trading days per year stored on each returned bundle.
    seed:
        Base random seed incremented across folds.
    asset_name:
        Optional label prefix prepended to each ``ForecastBundle.name``.

    Returns
    -------
    dict[str, ForecastBundle]
        Mapping from model name to concatenated out-of-sample ``ForecastBundle``.

    Raises
    ------
    ImportError
        If ``lightgbm`` is not installed.
    ValueError
        If fewer than ``min_train + 20`` valid rows remain or an unknown model
        name is requested.
    """
    if _lgb is None:  # pragma: no cover
        raise ImportError("lightgbm is required for run_purged_walk_forward")
    lgb = _lgb

    h = max(int(horizon), 1)
    cols = list(feature_cols)
    need_cols = cols + ["sigma_h", "y_h"]
    clean = df_feat[need_cols].replace([np.inf, -np.inf], np.nan).dropna().copy()
    n = len(clean)
    if n < min_train + 20:
        raise ValueError(f"Insufficient valid rows ({n}) for min_train={min_train}")

    x_all = clean[cols].to_numpy(dtype=np.float64)
    sigma_all = np.maximum(clean["sigma_h"].to_numpy(dtype=np.float64), 1e-6)
    y_all = clean["y_h"].to_numpy(dtype=np.float64)
    z_all = y_all / sigma_all

    active_models = list(model_names)
    buffers: dict[str, dict[str, list[np.ndarray]]] = {
        m: {"y": [], "yhat": [], "sigma": [], "q_mat": [], "q_ref": [], "p_pos": []}
        for m in active_models
    }

    czar_obj = make_lgbm_czar_objective(beta=3.0, delta=1.5, eps_div=0.05)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fold_idx = 0
        for fold_start in range(int(min_train), n, max(int(step), 1)):
            fold_end = min(fold_start + int(step), n)
            # Strict purge: t <= fold_start - horizon - 1 => settlement < fold_start
            avail_end = fold_start - h
            if avail_end < 120:
                continue
            cal_n = max(40, int(avail_end * float(cal_frac)))
            cal_start = avail_end - cal_n
            tr_end = cal_start - h
            if tr_end < 60 or cal_n < 30:
                continue

            scaler = StandardScaler()
            x_tr = np.clip(scaler.fit_transform(x_all[:tr_end]), -8.0, 8.0)
            x_cal = np.clip(scaler.transform(x_all[cal_start:avail_end]), -8.0, 8.0)
            x_oos = np.clip(scaler.transform(x_all[fold_start:fold_end]), -8.0, 8.0)

            z_tr = z_all[:tr_end]
            y_cal = y_all[cal_start:avail_end]
            sig_cal = sigma_all[cal_start:avail_end]
            y_oos = y_all[fold_start:fold_end]
            sig_oos = sigma_all[fold_start:fold_end]

            # Causal empirical reference quantiles shared identically across all models
            q_ref_z = np.quantile(z_all[:avail_end], QUANTILES)
            q_ref_oos = np.sort(sig_oos[:, None] * q_ref_z[None, :], axis=1)

            f_seed = int(seed) + fold_idx * 17
            # Clip extreme outlier z_tr only mildly for stable gradient/tree fitting
            z_tr_fit = np.clip(z_tr, -6.0, 6.0)

            for m in active_models:
                p_pos_oos: np.ndarray | None = None
                if m == "Zero_Baseline":
                    pred_cal = np.zeros(len(y_cal), dtype=np.float64)
                    pred_oos = np.zeros(len(y_oos), dtype=np.float64)
                    q_mat_oos = _apply_point_split_cqr(pred_cal, y_cal, sig_cal, pred_oos, sig_oos)

                elif m == "Ridge_MSE":
                    reg = RidgeCV(alphas=(1.0, 10.0, 50.0, 200.0, 1000.0))
                    reg.fit(x_tr, z_tr_fit)
                    pred_cal = reg.predict(x_cal) * sig_cal
                    pred_oos = reg.predict(x_oos) * sig_oos
                    q_mat_oos = _apply_point_split_cqr(pred_cal, y_cal, sig_cal, pred_oos, sig_oos)

                elif m == "LGBM_MSE":
                    reg = lgb.LGBMRegressor(objective="regression", **_lgbm_params(f_seed, 50))
                    reg.fit(x_tr, z_tr_fit)
                    pred_cal = reg.predict(x_cal) * sig_cal
                    pred_oos = reg.predict(x_oos) * sig_oos
                    q_mat_oos = _apply_point_split_cqr(pred_cal, y_cal, sig_cal, pred_oos, sig_oos)

                elif m == "LGBM_MAE":
                    reg = lgb.LGBMRegressor(objective="regression_l1", **_lgbm_params(f_seed, 50))
                    reg.fit(x_tr, z_tr_fit)
                    pred_cal = reg.predict(x_cal) * sig_cal
                    pred_oos = reg.predict(x_oos) * sig_oos
                    q_mat_oos = _apply_point_split_cqr(pred_cal, y_cal, sig_cal, pred_oos, sig_oos)

                elif m == "LGBM_CZAR":
                    reg = lgb.LGBMRegressor(objective=czar_obj, **_lgbm_params(f_seed, 50))
                    reg.fit(x_tr, z_tr_fit)
                    pred_cal = reg.predict(x_cal) * sig_cal
                    pred_oos = reg.predict(x_oos) * sig_oos
                    q_mat_oos = _apply_point_split_cqr(pred_cal, y_cal, sig_cal, pred_oos, sig_oos)

                elif m == "LGBM_Pinball":
                    q_cal_list = []
                    q_oos_list = []
                    for qv in QUANTILES:
                        reg = lgb.LGBMRegressor(
                            objective="quantile",
                            alpha=float(qv),
                            **_lgbm_params(f_seed + int(qv * 100), 40),
                        )
                        reg.fit(x_tr, z_tr_fit)
                        q_cal_list.append(reg.predict(x_cal) * sig_cal)
                        q_oos_list.append(reg.predict(x_oos) * sig_oos)
                    q_cal = np.sort(np.column_stack(q_cal_list), axis=1)
                    q_oos_raw = np.sort(np.column_stack(q_oos_list), axis=1)
                    q_mat_oos = _apply_quantile_split_cqr(q_cal, y_cal, sig_cal, q_oos_raw, sig_oos)
                    pred_oos = q_mat_oos[:, 2]

                elif m == "Neural_Pinball_CCC_MADL":
                    q_cal_z, q_oos_z = _fit_predict_neural_pinball_ccc_madl(
                        x_tr, z_tr_fit, x_cal, x_oos, seed=f_seed
                    )
                    q_cal = q_cal_z * sig_cal[:, None]
                    q_oos_raw = q_oos_z * sig_oos[:, None]
                    q_mat_oos = _apply_quantile_split_cqr(q_cal, y_cal, sig_cal, q_oos_raw, sig_oos)
                    pred_oos = q_mat_oos[:, 2]

                elif m == "TwoPillar_Conditional":
                    tp = _fit_predict_two_pillar(x_tr, z_tr_fit, x_cal, x_oos)
                    mu_cal = tp["mu_cal_z"] * sig_cal
                    mu_oos = tp["mu_oos_z"] * sig_oos
                    pred_oos = tp["act_oos_z"] * sig_oos
                    p_pos_oos = tp["p_pos_oos"]
                    q_mat_oos = _apply_point_split_cqr(mu_cal, y_cal, sig_cal, mu_oos, sig_oos)

                else:
                    raise ValueError(f"Unknown model name: {m}")

                buffers[m]["y"].append(y_oos)
                buffers[m]["yhat"].append(pred_oos)
                buffers[m]["sigma"].append(sig_oos)
                buffers[m]["q_mat"].append(q_mat_oos)
                buffers[m]["q_ref"].append(q_ref_oos)
                if p_pos_oos is not None:
                    buffers[m]["p_pos"].append(p_pos_oos)

            fold_idx += 1

    bundles: dict[str, ForecastBundle] = {}
    for m in active_models:
        if not buffers[m]["y"]:
            continue
        p_pos_arr = np.concatenate(buffers[m]["p_pos"]) if buffers[m]["p_pos"] else None
        bname = f"{asset_name}_{h}D_{m}" if asset_name else m
        bundles[m] = ForecastBundle(
            name=bname,
            y=np.concatenate(buffers[m]["y"]),
            yhat=np.concatenate(buffers[m]["yhat"]),
            sigma=np.concatenate(buffers[m]["sigma"]),
            horizon=h,
            q_mat=np.vstack(buffers[m]["q_mat"]),
            quantiles=QUANTILES,
            q_ref=np.vstack(buffers[m]["q_ref"]),
            p_pos=p_pos_arr,
            target_mode="actionable" if m == "TwoPillar_Conditional" else "unconditional",
            mutant_max_diff=0.0,
            batch_max_diff=0.0,
            n_trials=len(active_models),
            cost_bps=float(cost_bps),
            annualisation_days=float(annual_days),
        )
    return bundles
