"""Four-Pillar Admissibility Protocol, legacy baselines, and pillar ablations."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence

import numpy as np

from .dv_decomposition import dv_decomposition_metrics
from .proper_scoring import (
    balanced_directional_accuracy,
    binary_brier_and_logloss,
    christoffersen_cc_test,
    clark_west_hac_test,
    crps_skill,
    diebold_mariano_hac_test,
    dispersion_matched_dm_test,
    mincer_zarnowitz_diagnostics,
    pesaran_timmermann_test,
    winkler_skill,
)
from .utility_overfit import (
    cscv_pbo,
    deflated_sharpe_ratio,
    multi_offset_strategy_metrics,
    two_half_ic_consistency,
)

ALL_PILLARS: tuple[str, ...] = (
    "P1_leakage",
    "P2_proper",
    "P3_capture",
    "P4_utility",
)


@dataclass
class ForecastBundle:
    """Self-contained evaluation payload for a single forecasting model.

    Attributes
    ----------
    name:
        Human-readable model identifier reported in ``ProtocolResult.name``.
    y:
        1D array of realized ``horizon``-step returns.
    yhat:
        1D array of point predictions aligned with ``y``.
    sigma:
        1D array of strictly positive causal horizon volatility estimates.
    horizon:
        Forecast horizon ``H`` in bars (default ``5``).
    q_mat:
        Optional 2D array of shape ``(n, len(quantiles))`` holding predictive quantiles.
    quantiles:
        Probability levels corresponding to columns of ``q_mat``.
    q_ref:
        Optional 2D reference quantile array with the same shape as ``q_mat``
        used for ``crps_skill`` and ``winkler_skill``.
    p_pos:
        Optional 1D array of predicted probabilities $P(y_t > 0)$, used in
        ``"actionable"`` mode for Brier Skill and LogLoss checks.
    target_mode:
        Evaluation regime: ``"unconditional"`` (Bayes conditional mean) or
        ``"actionable"`` (Two-Pillar conditional magnitude target).
    mutant_max_diff:
        Maximum absolute discrepancy from a P1 future-corruption leakage audit.
    batch_max_diff:
        Maximum absolute discrepancy from a P1 cross-window batch independence audit.
    n_trials:
        Total number of configurations/trials searched (used by ``deflated_sharpe_ratio``).
    trial_returns_matrix:
        Optional 2D array of shape ``(n_periods, n_models)`` for ``cscv_pbo``.
    cost_bps:
        One-way transaction cost in basis points for P4 post-cost backtests.
    sizing:
        Position sizing rule passed to ``multi_offset_strategy_metrics``
        (``"vol_clipped"`` or ``"sign"``).
    annualisation_days:
        Trading days per year (e.g., ``252.0`` for equities/commodities,
        ``365.0`` for crypto).
    """

    name: str
    y: np.ndarray
    yhat: np.ndarray
    sigma: np.ndarray
    horizon: int = 5
    q_mat: Optional[np.ndarray] = None
    quantiles: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)
    q_ref: Optional[np.ndarray] = None
    p_pos: Optional[np.ndarray] = None
    target_mode: Literal["unconditional", "actionable"] = "unconditional"
    mutant_max_diff: float = 0.0
    batch_max_diff: float = 0.0
    n_trials: int = 1
    trial_returns_matrix: Optional[np.ndarray] = None
    cost_bps: float = 4.0
    sizing: str = "vol_clipped"
    annualisation_days: float = 252.0


@dataclass(frozen=True)
class ProtocolConfig:
    """Thresholds for the Four-Pillar Admissibility Protocol.

    All fields are frozen dataclass attributes grouped by pillar:

    - **P1 (Leakage):** ``mutant_atol``, ``batch_atol``.
    - **P2 (Proper scoring & timing):** ``max_q_crossing``, ``pi80_low``,
      ``pi80_high``, ``min_crps_skill``, ``min_cc_p``, ``min_balanced_da``,
      ``max_mae_vs_zero_uncond``, ``min_corr``, ``max_cw_p_uncond``,
      ``max_cw_p_actionable``.
    - **P3 (DV decomposition & shrinkage):** ``event_tau``, ``big_tau``,
      ``actionable_min_dv_capture_share``, ``actionable_max_dv_tiny_share``,
      ``max_dv_overshoot_share``, ``actionable_min_auc_cap``,
      ``uncond_min_mz_beta``, ``uncond_max_mz_beta``,
      ``uncond_min_disp_per_corr``, ``uncond_corr_floor``,
      ``max_dispersion_ratio``.
    - **P4 (Utility & overfitting):** ``min_mean_net_sharpe``,
      ``min_offset_net_sharpe``, ``min_dsr``, ``max_cscv_pbo``.
    """

    # P1: Causal Leakage Invariance
    mutant_atol: float = 1e-6
    batch_atol: float = 1e-5

    # P2: Proper Probabilistic & Timing Calibration
    max_q_crossing: float = 0.001
    pi80_low: float = 0.65
    pi80_high: float = 0.93
    min_crps_skill: float = -0.02
    min_cc_p: float = 0.001
    min_balanced_da: float = 0.48
    max_mae_vs_zero_uncond: float = 1.05
    min_corr: float = 0.02
    max_cw_p_uncond: float = 0.15
    max_cw_p_actionable: float = 0.20

    # P3: Zero-Parameter DV Decomposition & Excess-Shrinkage Guard
    event_tau: float = 1.0
    big_tau: float = 1.2
    actionable_min_dv_capture_share: float = 0.25
    actionable_max_dv_tiny_share: float = 0.65
    max_dv_overshoot_share: float = 0.30
    actionable_min_auc_cap: float = 0.15
    uncond_min_mz_beta: float = 0.35
    uncond_max_mz_beta: float = 2.20
    uncond_min_disp_per_corr: float = 0.45
    uncond_corr_floor: float = 0.04
    max_dispersion_ratio: float = 2.0

    # P4: Multi-Offset Post-Cost Utility & Overfitting Defense
    min_mean_net_sharpe: float = 0.15
    min_offset_net_sharpe: float = -0.25
    min_dsr: float = 0.50
    max_cscv_pbo: float = 0.50


@dataclass
class ProtocolResult:
    """Structured pass/fail report across all four protocol pillars.

    Attributes
    ----------
    name:
        Model identifier copied from ``ForecastBundle.name``.
    passed:
        ``True`` if and only if every enabled pillar in ``pillar_passed`` is ``True``.
    pillar_passed:
        Mapping from pillar name (``"P1_leakage"``, ``"P2_proper"``,
        ``"P3_capture"``, ``"P4_utility"``) to its boolean verdict.
    pillar_reasons:
        Mapping from pillar name to human-readable failure reasons (empty when passed).
    metrics:
        Dictionary of computed diagnostic metrics across all four pillars.
    """

    name: str
    passed: bool
    pillar_passed: dict[str, bool]
    pillar_reasons: dict[str, list[str]] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)


def _quantile_crossing_rate(q_mat: np.ndarray) -> float:
    if q_mat.ndim != 2 or q_mat.shape[1] < 2:
        return 0.0
    return float(np.mean(np.any(np.diff(q_mat, axis=1) < -1e-9, axis=1)))


def _find_quantile_idx(quantiles: Sequence[float], target: float) -> Optional[int]:
    for idx, qv in enumerate(quantiles):
        if abs(float(qv) - target) <= 1e-3:
            return idx
    return None


def evaluate_four_pillar_protocol(
    bundle: ForecastBundle,
    config: Optional[ProtocolConfig] = None,
    enabled_pillars: Sequence[str] = ALL_PILLARS,
) -> ProtocolResult:
    """Evaluate a ``ForecastBundle`` under the Four-Pillar Admissibility Protocol.

    Parameters
    ----------
    bundle:
        Self-contained forecast evaluation payload.
    config:
        Optional threshold configuration. Defaults to ``ProtocolConfig()``.
    enabled_pillars:
        Subset of ``ALL_PILLARS`` required to pass for ``ProtocolResult.passed``
        (all four pillars are still computed and reported individually).

    Returns
    -------
    ProtocolResult
        Structured pass/fail verdict, per-pillar failure reasons, and diagnostic
        ``metrics`` dictionary.
    """
    cfg = config or ProtocolConfig()
    enabled = set(enabled_pillars)

    y = np.asarray(bundle.y, dtype=np.float64).reshape(-1)
    yhat = np.asarray(bundle.yhat, dtype=np.float64).reshape(-1)
    sigma = np.maximum(np.asarray(bundle.sigma, dtype=np.float64).reshape(-1), 1e-6)
    h = max(int(bundle.horizon), 1)
    nlags = max(1, h - 1)

    pillar_passed: dict[str, bool] = {}
    pillar_reasons: dict[str, list[str]] = {p: [] for p in ALL_PILLARS}

    # --- Compute shared metrics across all pillars ---
    mz = mincer_zarnowitz_diagnostics(y, yhat)
    bal_da = balanced_directional_accuracy(y, yhat)
    pt_stat, pt_p = pesaran_timmermann_test(y, yhat)
    cw_stat, cw_p = clark_west_hac_test(y, yhat, np.zeros_like(y), nlags=nlags)
    mae_zero = float(np.mean(np.abs(y)))
    mae_model = float(np.mean(np.abs(y - yhat)))
    mae_vs_zero = (mae_model / mae_zero) if mae_zero > 1e-12 else 1.0
    mse_zero = float(np.mean(y ** 2))
    mse_model = float(np.mean((y - yhat) ** 2))
    mse_vs_zero = (mse_model / mse_zero) if mse_zero > 1e-12 else 1.0
    actual_pos_rate = float(np.mean(y > 0.0))
    pred_pos_rate = float(np.mean(yhat > 0.0))

    dv_res = dv_decomposition_metrics(
        y, yhat, sigma=sigma, tau=cfg.event_tau, tau_big=cfg.big_tau
    )
    mo_res = multi_offset_strategy_metrics(
        y,
        yhat,
        sigma=sigma,
        horizon=h,
        cost_bps=bundle.cost_bps,
        annualisation_days=bundle.annualisation_days,
        sizing=bundle.sizing,
    )
    half_ic = two_half_ic_consistency(y, yhat)

    # Quantile diagnostics (optional)
    q_cross: Optional[float] = None
    pi80_cov: Optional[float] = None
    c_skill: Optional[float] = None
    w_skill: Optional[float] = None
    cc_p: Optional[float] = None
    if bundle.q_mat is not None and bundle.q_mat.ndim == 2:
        qm = np.asarray(bundle.q_mat, dtype=np.float64)
        q_cross = _quantile_crossing_rate(qm)
        idx10 = _find_quantile_idx(bundle.quantiles, 0.10)
        idx90 = _find_quantile_idx(bundle.quantiles, 0.90)
        if idx10 is not None and idx90 is not None:
            hits = ((y >= qm[:, idx10]) & (y <= qm[:, idx90])).astype(np.int64)
            pi80_cov = float(np.mean(hits))
            _, cc_p = christoffersen_cc_test(hits, alpha=0.20, step=h)
        if bundle.q_ref is not None and bundle.q_ref.shape == qm.shape:
            qr = np.asarray(bundle.q_ref, dtype=np.float64)
            c_skill = crps_skill(y, qm, qr, quantiles=bundle.quantiles)
            if idx10 is not None and idx90 is not None:
                w_skill = winkler_skill(
                    y, qm[:, idx10], qm[:, idx90], qr[:, idx10], qr[:, idx90], alpha=0.20
                )

    # Binary probability diagnostics (optional, used in actionable mode)
    brier_res: Optional[dict[str, float]] = None
    if bundle.p_pos is not None:
        brier_res = binary_brier_and_logloss((y > 0.0).astype(np.float64), bundle.p_pos)

    # DSR & CSCV PBO
    offset_dsrs = [
        deflated_sharpe_ratio(
            sr_obs=d["sharpe"],
            returns=r,
            n_trials=int(bundle.n_trials),
            annualisation=mo_res["annualisation_blocks"],
            effective_n=len(r),
        )
        for d, r in zip(mo_res["per_offset"], mo_res["offset_returns"])
        if len(r) >= 4
    ]
    dsr_val = float(np.mean(offset_dsrs)) if (bundle.n_trials > 1 and offset_dsrs) else 0.5
    pbo_val: Optional[float] = None
    if bundle.trial_returns_matrix is not None:
        pbo_raw = cscv_pbo(bundle.trial_returns_matrix, n_blocks=8)
        if math.isfinite(pbo_raw):
            pbo_val = float(pbo_raw)

    # --- P1: Causal Leakage Invariance ---
    r1 = pillar_reasons["P1_leakage"]
    if not math.isfinite(bundle.mutant_max_diff) or bundle.mutant_max_diff > cfg.mutant_atol:
        r1.append(
            f"MutantLeakage max_diff={bundle.mutant_max_diff:.2e} > {cfg.mutant_atol:.2e}"
        )
    if not math.isfinite(bundle.batch_max_diff) or bundle.batch_max_diff > cfg.batch_atol:
        r1.append(
            f"BatchLeakage max_diff={bundle.batch_max_diff:.2e} > {cfg.batch_atol:.2e}"
        )
    pillar_passed["P1_leakage"] = len(r1) == 0

    # --- P2: Proper Probabilistic & Timing Calibration ---
    r2 = pillar_reasons["P2_proper"]
    if q_cross is not None and q_cross > cfg.max_q_crossing:
        r2.append(f"QuantileCrossing={q_cross:.4f} > {cfg.max_q_crossing}")
    if pi80_cov is not None and (pi80_cov < cfg.pi80_low or pi80_cov > cfg.pi80_high):
        r2.append(f"PI80={pi80_cov:.4f} outside [{cfg.pi80_low:.2f}, {cfg.pi80_high:.2f}]")
    if c_skill is not None and c_skill < cfg.min_crps_skill:
        r2.append(f"CRPSSkill={c_skill:.4f} < {cfg.min_crps_skill:.2f}")
    if cc_p is not None and cc_p < cfg.min_cc_p:
        r2.append(f"ChristoffersenCC_p={cc_p:.4f} < {cfg.min_cc_p:.3f}")
    if bal_da < cfg.min_balanced_da:
        r2.append(f"BalancedDA={bal_da:.4f} < {cfg.min_balanced_da:.2f}")
    if 0.25 <= actual_pos_rate <= 0.75 and (pred_pos_rate < 0.08 or pred_pos_rate > 0.92):
        r2.append(
            f"SignCollapse pred_pos={pred_pos_rate:.3f} vs actual_pos={actual_pos_rate:.3f}"
        )

    if bundle.target_mode == "unconditional":
        if mae_vs_zero > cfg.max_mae_vs_zero_uncond:
            r2.append(
                f"MAEvsZero={mae_vs_zero:.4f} > {cfg.max_mae_vs_zero_uncond:.2f}"
            )
        if mz["corr"] <= cfg.min_corr:
            r2.append(f"Corr={mz['corr']:.4f} <= {cfg.min_corr:.2f}")
        has_proper_skill = (cw_p < cfg.max_cw_p_uncond) or (
            c_skill is not None and c_skill > 0.005
        )
        if not has_proper_skill:
            r2.append(
                f"NoProperSkill cw_p={cw_p:.4f} >= {cfg.max_cw_p_uncond:.2f}, crps_skill={c_skill}"
            )
    else:
        if brier_res is not None and brier_res["brier_skill"] <= 0.0:
            r2.append(f"BrierSkill={brier_res['brier_skill']:.4f} <= 0.0")
        if mz["corr"] <= cfg.min_corr:
            r2.append(f"Corr={mz['corr']:.4f} <= {cfg.min_corr:.2f}")
        has_act_skill = (cw_p < cfg.max_cw_p_actionable) or (
            c_skill is not None and c_skill >= 0.0
        )
        if not has_act_skill:
            r2.append(
                f"NoActionableSkill cw_p={cw_p:.4f} >= {cfg.max_cw_p_actionable:.2f}, crps_skill={c_skill}"
            )
    pillar_passed["P2_proper"] = len(r2) == 0

    # --- P3: Zero-Parameter DV Decomposition & Excess-Shrinkage Guard ---
    r3 = pillar_reasons["P3_capture"]
    ev = dv_res["event"]
    if bundle.target_mode == "actionable":
        if ev["dv_capture_share"] < cfg.actionable_min_dv_capture_share:
            r3.append(
                f"DVCaptureShare={ev['dv_capture_share']:.3f} < {cfg.actionable_min_dv_capture_share:.2f}"
            )
        if ev["dv_tiny_illusion_share"] > cfg.actionable_max_dv_tiny_share:
            r3.append(
                f"DVTinyShare={ev['dv_tiny_illusion_share']:.3f} > {cfg.actionable_max_dv_tiny_share:.2f}"
            )
        if ev["dv_overshoot_share"] > cfg.max_dv_overshoot_share:
            r3.append(
                f"DVOvershootShare={ev['dv_overshoot_share']:.3f} > {cfg.max_dv_overshoot_share:.2f}"
            )
        if ev["auc_cap"] < cfg.actionable_min_auc_cap:
            r3.append(f"AUC_cap={ev['auc_cap']:.3f} < {cfg.actionable_min_auc_cap:.2f}")
    else:
        min_disp_req = cfg.uncond_min_disp_per_corr * max(mz["corr"], cfg.uncond_corr_floor)
        if mz["corr"] <= cfg.min_corr:
            r3.append(f"ZeroSkillShrinkage Corr={mz['corr']:.4f} <= {cfg.min_corr:.2f}")
        if not (cfg.uncond_min_mz_beta <= mz["beta"] <= cfg.uncond_max_mz_beta):
            r3.append(
                f"MZBeta={mz['beta']:.3f} outside [{cfg.uncond_min_mz_beta:.2f}, {cfg.uncond_max_mz_beta:.2f}]"
            )
        if mz["dispersion_ratio"] < min_disp_req:
            r3.append(
                f"ExcessShrinkage disp_r={mz['dispersion_ratio']:.4f} < {min_disp_req:.4f}"
            )
        if ev["dv_overshoot_share"] > cfg.max_dv_overshoot_share:
            r3.append(
                f"DVOvershootShare={ev['dv_overshoot_share']:.3f} > {cfg.max_dv_overshoot_share:.2f}"
            )
        if mz["dispersion_ratio"] > cfg.max_dispersion_ratio:
            r3.append(
                f"OverDispersed disp_r={mz['dispersion_ratio']:.3f} > {cfg.max_dispersion_ratio:.2f}"
            )
    pillar_passed["P3_capture"] = len(r3) == 0

    # --- P4: Multi-Offset Post-Cost Utility & Overfitting Defense ---
    r4 = pillar_reasons["P4_utility"]
    if mo_res["mean_net_sharpe"] < cfg.min_mean_net_sharpe:
        r4.append(
            f"MeanNetSharpe={mo_res['mean_net_sharpe']:.3f} < {cfg.min_mean_net_sharpe:.2f}"
        )
    if mo_res["min_offset_net_sharpe"] <= cfg.min_offset_net_sharpe:
        r4.append(
            f"MinOffsetSharpe={mo_res['min_offset_net_sharpe']:.3f} <= {cfg.min_offset_net_sharpe:.2f}"
        )
    if not half_ic["both_positive"]:
        r4.append(
            f"TwoHalfICSignBreak h1={half_ic['h1_ic']:.3f}, h2={half_ic['h2_ic']:.3f}"
        )
    if bundle.n_trials > 1 and dsr_val < cfg.min_dsr:
        r4.append(f"DSR={dsr_val:.3f} < {cfg.min_dsr:.2f} (n_trials={bundle.n_trials})")
    if pbo_val is not None and pbo_val > cfg.max_cscv_pbo:
        r4.append(f"CSCV_PBO={pbo_val:.3f} > {cfg.max_cscv_pbo:.2f}")
    pillar_passed["P4_utility"] = len(r4) == 0

    overall_passed = all(pillar_passed[p] for p in ALL_PILLARS if p in enabled)

    metrics: dict[str, Any] = {
        "target_mode": bundle.target_mode,
        "mae_vs_zero": mae_vs_zero,
        "mse_vs_zero": mse_vs_zero,
        "da_uncond": dv_res["unconditional"]["da"],
        "da_event": ev["da"],
        "balanced_da": bal_da,
        "pred_pos_rate": pred_pos_rate,
        "actual_pos_rate": actual_pos_rate,
        "pt_stat": pt_stat,
        "pt_p": pt_p,
        "cw_stat": cw_stat,
        "cw_p": cw_p,
        "corr": mz["corr"],
        "mz_beta": mz["beta"],
        "dispersion_ratio": mz["dispersion_ratio"],
        "shrinkage_regime": dv_res["shrinkage_regime"],
        "q_crossing": q_cross,
        "pi80_coverage": pi80_cov,
        "crps_skill": c_skill,
        "winkler_skill": w_skill,
        "cc_p": cc_p,
        "brier_skill": brier_res["brier_skill"] if brier_res is not None else None,
        "logloss": brier_res["logloss"] if brier_res is not None else None,
        "dv_total_event": ev["dv_total"],
        "dv_cap_event": ev["dv_cap"],
        "dv_tiny_event": ev["dv_tiny"],
        "dv_over_event": ev["dv_over"],
        "dv_capture_share": ev["dv_capture_share"],
        "dv_tiny_illusion_share": ev["dv_tiny_illusion_share"],
        "dv_overshoot_share": ev["dv_overshoot_share"],
        "auc_cap_event": ev["auc_cap"],
        "cmdv_event": ev["cmdv"],
        "legacy_real_hit_40": ev["legacy_real_hit_40"],
        "legacy_tiny_false_hit": dv_res["big"]["legacy_tiny_false_hit"],
        "mean_net_sharpe": mo_res["mean_net_sharpe"],
        "min_offset_net_sharpe": mo_res["min_offset_net_sharpe"],
        "max_offset_net_sharpe": mo_res["max_offset_net_sharpe"],
        "offset0_net_sharpe": mo_res["offset0_net_sharpe"],
        "mean_profit_factor": mo_res["mean_profit_factor"],
        "mean_max_drawdown": mo_res["mean_max_drawdown"],
        "mean_cer_bps": mo_res["mean_cer_bps"],
        "h1_ic": half_ic["h1_ic"],
        "h2_ic": half_ic["h2_ic"],
        "two_half_both_positive": half_ic["both_positive"],
        "n_trials": int(bundle.n_trials),
        "dsr": dsr_val,
        "cscv_pbo": pbo_val,
        "mutant_max_diff": float(bundle.mutant_max_diff),
        "batch_max_diff": float(bundle.batch_max_diff),
    }

    return ProtocolResult(
        name=bundle.name,
        passed=overall_passed,
        pillar_passed=pillar_passed,
        pillar_reasons=pillar_reasons,
        metrics=metrics,
    )


def evaluate_legacy_protocols(bundle: ForecastBundle) -> dict[str, dict[str, Any]]:
    """Evaluate 6 legacy single-axis protocols for red-team comparison.

    Computes pass/fail verdicts and summary statistics for ``MSE_DM``,
    ``MAE_DA``, ``EEDF_DV``, ``DispersionMatched_DM``, ``NaiveCapture_Only``,
    and ``SingleOffset_Sharpe``.

    Parameters
    ----------
    bundle:
        Forecast evaluation payload to audit.

    Returns
    -------
    dict[str, dict[str, Any]]
        Mapping from legacy protocol name to its result dict (each containing
        ``"passed"`` plus protocol-specific diagnostics).
    """
    y = np.asarray(bundle.y, dtype=np.float64).reshape(-1)
    yhat = np.asarray(bundle.yhat, dtype=np.float64).reshape(-1)
    sigma = np.maximum(np.asarray(bundle.sigma, dtype=np.float64).reshape(-1), 1e-6)
    h = max(int(bundle.horizon), 1)
    nlags = max(1, h - 1)

    mse_zero_arr = y ** 2
    mse_mod_arr = (y - yhat) ** 2
    dm_mse, dm_mse_p = diebold_mariano_hac_test(mse_zero_arr, mse_mod_arr, nlags=nlags)
    mae_zero = float(np.mean(np.abs(y)))
    mae_vs_zero = float(np.mean(np.abs(y - yhat)) / mae_zero) if mae_zero > 1e-12 else 1.0

    # Strict non-zero DA for honest reporting; legacy EEDF checks sign(yhat) * y
    same_sign = (y * yhat) > 0.0
    da = float(np.mean(same_sign))
    mean_signed_ret = float(np.mean(np.sign(yhat) * y))
    dv_res = dv_decomposition_metrics(y, yhat, sigma=sigma, tau=1.0, tau_big=1.2)
    dm_match = dispersion_matched_dm_test(y, np.zeros_like(y), yhat, nlags=nlags)
    mo_res = multi_offset_strategy_metrics(
        y,
        yhat,
        sigma=sigma,
        horizon=h,
        cost_bps=bundle.cost_bps,
        annualisation_days=bundle.annualisation_days,
        sizing=bundle.sizing,
    )

    # 1. MSE_DM: beats or ties zero benchmark on MSE (does not significantly lose)
    mse_beats_or_ties = bool((dm_mse >= -1.96) and (float(np.mean(mse_mod_arr)) <= float(np.mean(mse_zero_arr)) * 1.02))
    # 2. MAE_DA: MAE <= 1.02x zero AND DA >= 0.52
    mae_da_pass = bool(mae_vs_zero <= 1.02 and da >= 0.52)
    # 3. EEDF_DV: positive net directional value AND DA >= 0.52
    eedf_dv_pass = bool(mean_signed_ret > 0.0 and da >= 0.52)
    # 4. DispersionMatched_DM (Khuntia et al. 2026): corr > 0.03 and significant vs zero-skill
    dm_match_pass = bool(
        (not bool(dm_match["degenerate_b"]))
        and float(dm_match["corr_b"]) > 0.03
        and float(dm_match["dm_stat"]) > 1.96
    )
    # 5. NaiveCapture_Only: legacy thresholds without proper scoring or utility
    legacy_rh40 = float(dv_res["event"]["legacy_real_hit_40"])
    legacy_tiny = float(dv_res["big"]["legacy_tiny_false_hit"])
    naive_cap_pass = bool(legacy_rh40 >= 0.12 and legacy_tiny <= 0.55)
    # 6. SingleOffset_Sharpe: offset=0 net Sharpe >= 0.25 without multi-offset/DSR/PBO
    single_off_pass = bool(mo_res["offset0_net_sharpe"] >= 0.25)

    return {
        "MSE_DM": {
            "passed": mse_beats_or_ties,
            "dm_stat": float(dm_mse),
            "p_value": float(dm_mse_p),
            "mse_ratio": float(np.mean(mse_mod_arr) / max(float(np.mean(mse_zero_arr)), 1e-12)),
        },
        "MAE_DA": {
            "passed": mae_da_pass,
            "mae_vs_zero": mae_vs_zero,
            "da": da,
        },
        "EEDF_DV": {
            "passed": eedf_dv_pass,
            "mean_signed_ret": mean_signed_ret,
            "dv_total": float(dv_res["unconditional"]["dv_total"]),
            "da": da,
        },
        "DispersionMatched_DM": {
            "passed": dm_match_pass,
            "dm_stat": float(dm_match["dm_stat"]),
            "p_value": float(dm_match["p_value"]),
            "corr": float(dm_match["corr_b"]),
        },
        "NaiveCapture_Only": {
            "passed": naive_cap_pass,
            "legacy_real_hit_40": legacy_rh40,
            "legacy_tiny_false_hit": legacy_tiny,
        },
        "SingleOffset_Sharpe": {
            "passed": single_off_pass,
            "offset0_net_sharpe": float(mo_res["offset0_net_sharpe"]),
        },
    }


def run_protocol_ablation(
    bundle: ForecastBundle,
    config: Optional[ProtocolConfig] = None,
) -> dict[str, ProtocolResult]:
    """Run Full 4-pillar protocol plus leave-one-pillar-out ablations.

    Parameters
    ----------
    bundle:
        Forecast evaluation payload to ablate.
    config:
        Optional threshold configuration. Defaults to ``ProtocolConfig()``.

    Returns
    -------
    dict[str, ProtocolResult]
        Results keyed by ``"Full"``, ``"wo_P1_leakage"``, ``"wo_P2_proper"``,
        ``"wo_P3_capture"``, and ``"wo_P4_utility"``.
    """
    configs: dict[str, tuple[str, ...]] = {
        "Full": ALL_PILLARS,
        "wo_P1_leakage": tuple(p for p in ALL_PILLARS if p != "P1_leakage"),
        "wo_P2_proper": tuple(p for p in ALL_PILLARS if p != "P2_proper"),
        "wo_P3_capture": tuple(p for p in ALL_PILLARS if p != "P3_capture"),
        "wo_P4_utility": tuple(p for p in ALL_PILLARS if p != "P4_utility"),
    }
    return {
        label: evaluate_four_pillar_protocol(bundle, config=config, enabled_pillars=pillars)
        for label, pillars in configs.items()
    }
