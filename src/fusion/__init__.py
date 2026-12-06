"""Core GF-Ridge decomposition, base selection, guided filtering, and Ridge regression."""

from .base_selection import ALPHAS, FIXED_ALPHA, ifs_base_layer, intuitionistic, local_variance_wxw, select_ablation_base, similarity_map
from .gf_ridge import AblationRunner, FusionPair, GFRidgeModel, build_frozen_runners, compute_ablation_detail, guided_filter_fusion
from .guided_filter import guided_denoise, guided_filter_2d, max_abs_detail
from .noise_estimation import EPS, MAD_NORMAL_SCALE, NOISE_FLOOR, estimate_noise_mad, extract_strided_features, mad_noise
from .ridge_regression import (
    FEATURE_NAMES_11,
    FROZEN_CONFIG_SHA256,
    FROZEN_PHASE1_9_CONFIG,
    L2_REG,
    fit_ridge_subset,
    frozen_config_sha256,
    load_frozen_config,
    modality_feature_vector,
    predict_linear,
    regression_eval,
    verify_frozen_config_parity,
)

__all__ = [
    "ALPHAS",
    "EPS",
    "FEATURE_NAMES_11",
    "FIXED_ALPHA",
    "FROZEN_CONFIG_SHA256",
    "FROZEN_PHASE1_9_CONFIG",
    "L2_REG",
    "MAD_NORMAL_SCALE",
    "NOISE_FLOOR",
    "AblationRunner",
    "FusionPair",
    "GFRidgeModel",
    "build_frozen_runners",
    "compute_ablation_detail",
    "estimate_noise_mad",
    "extract_strided_features",
    "fit_ridge_subset",
    "frozen_config_sha256",
    "guided_denoise",
    "guided_filter_2d",
    "guided_filter_fusion",
    "ifs_base_layer",
    "intuitionistic",
    "load_frozen_config",
    "local_variance_wxw",
    "mad_noise",
    "max_abs_detail",
    "modality_feature_vector",
    "predict_linear",
    "regression_eval",
    "select_ablation_base",
    "similarity_map",
    "verify_frozen_config_parity",
]
