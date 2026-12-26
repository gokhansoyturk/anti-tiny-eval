"""Standalone Four-Pillar Financial Forecast Evaluation Protocol library."""

from .benchmark_models import (
    MODEL_NAMES,
    run_purged_walk_forward,
)
from .czar_loss import (
    czar_loss_and_derivatives,
    make_lgbm_czar_objective,
)
from .dv_decomposition import (
    capture_profile_curve,
    dv_decomposition_hac_test,
    dv_decomposition_metrics,
    pointwise_decomposition,
    theorem1_gaussian_analytical,
)
from .leakage_audit import (
    batch_independence_test,
    cross_window_perturbation_test,
    mutant_future_corruption_test,
    non_monotonic_future_corruption_test,
)
from .market_features import (
    ASSET_PANEL,
    FEATURE_COLS,
    build_causal_features,
    download_or_load_asset,
)
from .proper_scoring import (
    balanced_directional_accuracy,
    binary_brier_and_logloss,
    christoffersen_cc_test,
    clark_west_hac_test,
    crps_from_quantiles,
    crps_skill,
    diebold_mariano_hac_test,
    dispersion_matched_dm_test,
    fz0_loss,
    lins_concordance_correlation,
    mincer_zarnowitz_diagnostics,
    newey_west_variance,
    pesaran_timmermann_test,
    winkler_interval_score,
    winkler_skill,
)
from .protocol import (
    ALL_PILLARS,
    ForecastBundle,
    ProtocolConfig,
    ProtocolResult,
    evaluate_four_pillar_protocol,
    evaluate_legacy_protocols,
    run_protocol_ablation,
)
from .red_team import (
    DEFAULT_QUANTILES,
    build_red_team_suite,
    simulate_garch_student_t_multistep_dgp,
    simulate_gaussian_signal_dgp,
    simulate_red_team_dgp,
)
from .utility_overfit import (
    certainty_equivalent_return_bps,
    cscv_pbo,
    deflated_sharpe_ratio,
    multi_offset_strategy_metrics,
    two_half_ic_consistency,
)
from .volatility import (
    causal_ewma_horizon_vol,
    causal_settled_horizon_vol,
    standardize_by_vol,
)

__all__ = [
    "ALL_PILLARS",
    "ASSET_PANEL",
    "DEFAULT_QUANTILES",
    "FEATURE_COLS",
    "MODEL_NAMES",
    "ForecastBundle",
    "ProtocolConfig",
    "ProtocolResult",
    "balanced_directional_accuracy",
    "batch_independence_test",
    "binary_brier_and_logloss",
    "build_causal_features",
    "build_red_team_suite",
    "capture_profile_curve",
    "causal_ewma_horizon_vol",
    "causal_settled_horizon_vol",
    "certainty_equivalent_return_bps",
    "christoffersen_cc_test",
    "clark_west_hac_test",
    "crps_from_quantiles",
    "crps_skill",
    "cross_window_perturbation_test",
    "cscv_pbo",
    "czar_loss_and_derivatives",
    "deflated_sharpe_ratio",
    "diebold_mariano_hac_test",
    "dispersion_matched_dm_test",
    "download_or_load_asset",
    "dv_decomposition_hac_test",
    "dv_decomposition_metrics",
    "evaluate_four_pillar_protocol",
    "evaluate_legacy_protocols",
    "fz0_loss",
    "lins_concordance_correlation",
    "make_lgbm_czar_objective",
    "mincer_zarnowitz_diagnostics",
    "multi_offset_strategy_metrics",
    "mutant_future_corruption_test",
    "newey_west_variance",
    "non_monotonic_future_corruption_test",
    "pesaran_timmermann_test",
    "pointwise_decomposition",
    "run_protocol_ablation",
    "run_purged_walk_forward",
    "simulate_garch_student_t_multistep_dgp",
    "simulate_gaussian_signal_dgp",
    "simulate_red_team_dgp",
    "standardize_by_vol",
    "theorem1_gaussian_analytical",
    "two_half_ic_consistency",
    "winkler_interval_score",
    "winkler_skill",
]
