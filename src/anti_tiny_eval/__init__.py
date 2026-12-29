"""Standalone Four-Pillar Financial Forecast Evaluation Protocol library."""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "1.1.0"

from .czar_loss import (
    czar_loss_and_derivatives,
    make_lgbm_czar_objective,
    make_lgbm_pksl_czar_objective,
    pksl_correlated_beta,
    pksl_czar_loss_and_derivatives,
    pksl_initial_bayes_slope,
)
from .dv_decomposition import (
    capture_profile_curve,
    dv_decomposition_hac_test,
    dv_decomposition_metrics,
    pointwise_decomposition,
    power_capture_optimal_scale,
    theorem1_gaussian_analytical,
)
from .leakage_audit import (
    batch_independence_test,
    black_box_batch_hinge_test,
    cross_window_perturbation_test,
    mutant_future_corruption_test,
    non_monotonic_future_corruption_test,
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
    hurdle_two_pillar_score,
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

# Optional experiment/data-loading helpers depend on packages in [experiments]
# (pandas, scikit-learn, etc.). Load lazily via PEP 562 so core numpy+scipy
# installs can import anti_tiny_eval without extra dependencies.
_OPTIONAL_EXPORTS: dict[str, tuple[str, str]] = {
    "MODEL_NAMES": (".benchmark_models", "MODEL_NAMES"),
    "run_purged_walk_forward": (".benchmark_models", "run_purged_walk_forward"),
    "ASSET_PANEL": (".market_features", "ASSET_PANEL"),
    "FEATURE_COLS": (".market_features", "FEATURE_COLS"),
    "build_causal_features": (".market_features", "build_causal_features"),
    "download_or_load_asset": (".market_features", "download_or_load_asset"),
}


def __getattr__(name: str) -> Any:
    if name in _OPTIONAL_EXPORTS:
        mod_name, attr_name = _OPTIONAL_EXPORTS[name]
        try:
            module = importlib.import_module(mod_name, __name__)
        except ModuleNotFoundError as exc:
            raise ImportError(
                f"'{name}' requires optional experiment dependencies. "
                'Install with: pip install "anti-tiny-eval[experiments]"'
            ) from exc
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_OPTIONAL_EXPORTS))


__all__ = [
    "__version__",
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
    "black_box_batch_hinge_test",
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
    "hurdle_two_pillar_score",
    "lins_concordance_correlation",
    "make_lgbm_czar_objective",
    "make_lgbm_pksl_czar_objective",
    "mincer_zarnowitz_diagnostics",
    "multi_offset_strategy_metrics",
    "mutant_future_corruption_test",
    "newey_west_variance",
    "non_monotonic_future_corruption_test",
    "pesaran_timmermann_test",
    "pksl_correlated_beta",
    "pksl_czar_loss_and_derivatives",
    "pksl_initial_bayes_slope",
    "pointwise_decomposition",
    "power_capture_optimal_scale",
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
