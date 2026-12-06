"""Preprocessing: intensity normalization, 3D registration, noise simulation, and cohort extraction."""

from __future__ import annotations

from .noise_simulation import (
    SEED_BASE_EXTERNAL,
    SEED_BASE_INTERNAL,
    corrupt_ct_compound,
    corrupt_gaussian,
    corrupt_modality,
    corrupt_rician,
    generate_external_corrupted_pair,
    get_external_noise_conditions,
)
from .normalization import fit_slice_256, normalize_intensity
from .registration import align_and_extract_subject, foreground_mask, mask_dice, resample_moving_to_ref
from .slice_extraction import (
    IXI_BASE,
    IXI_T1_URL,
    IXI_T2_URL,
    ZENODO_API_URL,
    HttpRangeZipReader,
    prepare_ct_mri_cohort,
    prepare_ixi_cohort,
    scan_tar_entries_range,
)

__all__ = [
    "HttpRangeZipReader",
    "IXI_BASE",
    "IXI_T1_URL",
    "IXI_T2_URL",
    "SEED_BASE_EXTERNAL",
    "SEED_BASE_INTERNAL",
    "ZENODO_API_URL",
    "align_and_extract_subject",
    "corrupt_ct_compound",
    "corrupt_gaussian",
    "corrupt_modality",
    "corrupt_rician",
    "fit_slice_256",
    "foreground_mask",
    "generate_external_corrupted_pair",
    "get_external_noise_conditions",
    "mask_dice",
    "normalize_intensity",
    "prepare_ct_mri_cohort",
    "prepare_ixi_cohort",
    "resample_moving_to_ref",
    "scan_tar_entries_range",
]
