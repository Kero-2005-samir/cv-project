"""3D canonical reorientation, NIfTI/SimpleITK registration, and foreground Dice QC."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform, binary_fill_holes

from src.evaluation.metrics import nmi
from src.preprocessing.normalization import fit_slice_256, normalize_intensity


def foreground_mask(arr: np.ndarray, mode: str) -> np.ndarray:
    """Compute binary head foreground mask with slice-wise hole filling."""
    if mode == "ct_hu":
        m = arr > -200.0
    else:
        pos = arr[arr > 0]
        if pos.size < 100:
            return np.zeros_like(arr, dtype=bool)
        thresh = max(1e-6, 0.08 * float(np.percentile(pos, 99.0)))
        m = arr > thresh
    out = np.empty_like(m, dtype=bool)
    for z in range(m.shape[2]):
        out[:, :, z] = binary_fill_holes(m[:, :, z])
    return out


def mask_dice(m1: np.ndarray, m2: np.ndarray) -> float:
    """Compute volumetric foreground overlap Dice coefficient."""
    inter = int(np.sum(m1 & m2))
    total = int(np.sum(m1) + np.sum(m2))
    return float(2.0 * inter / total) if total > 0 else 0.0


def resample_moving_to_ref(
    ref_img: nib.Nifti1Image,
    mov_img: nib.Nifti1Image,
    use_sitk: bool = True,
) -> tuple[np.ndarray, str]:
    """Resample moving canonical RAS image to ref voxel grid and refine rigidly with SimpleITK if present."""
    ref_arr = ref_img.get_fdata(dtype=np.float64)
    mov_arr = mov_img.get_fdata(dtype=np.float64)

    mapping = np.linalg.inv(mov_img.affine) @ ref_img.affine
    mov_affine_aligned = affine_transform(
        mov_arr,
        matrix=mapping[:3, :3],
        offset=mapping[:3, 3],
        output_shape=ref_arr.shape,
        order=1,
        mode="constant",
        cval=float(np.min(mov_arr)),
    )
    method_used = "nibabel_world_affine"
    if not use_sitk:
        return mov_affine_aligned, method_used

    try:
        import SimpleITK as sitk
    except ImportError:
        return mov_affine_aligned, method_used

    try:
        ref_sitk = sitk.GetImageFromArray(np.transpose(ref_arr.astype(np.float32), (2, 1, 0)))
        mov_sitk = sitk.GetImageFromArray(np.transpose(mov_affine_aligned.astype(np.float32), (2, 1, 0)))
        spacing = tuple(float(x) for x in ref_img.header.get_zooms()[:3])
        ref_sitk.SetSpacing(spacing)
        mov_sitk.SetSpacing(spacing)

        reg = sitk.ImageRegistrationMethod()
        reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
        reg.SetMetricSamplingStrategy(reg.RANDOM)
        reg.SetMetricSamplingPercentage(0.15, 20261201)
        reg.SetInterpolator(sitk.sitkLinear)
        reg.SetOptimizerAsRegularStepGradientDescent(
            learningRate=1.0,
            minStep=1e-3,
            numberOfIterations=60,
            relaxationFactor=0.5,
        )
        reg.SetOptimizerScalesFromPhysicalShift()
        reg.SetInitialTransform(sitk.Euler3DTransform(), inPlace=False)
        reg.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2, 1])
        reg.SetSmoothingSigmasPerLevel(smoothingSigmas=[2, 1, 0])
        reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

        final_tx = reg.Execute(ref_sitk, mov_sitk)
        out_sitk = sitk.Resample(
            mov_sitk,
            ref_sitk,
            final_tx,
            sitk.sitkLinear,
            float(np.min(mov_affine_aligned)),
            sitk.sitkFloat32,
        )
        mov_rigid = np.transpose(sitk.GetArrayFromImage(out_sitk).astype(np.float64), (2, 1, 0))
        return mov_rigid, "nibabel_affine+SimpleITK_Euler3D_MI"
    except Exception:
        return mov_affine_aligned, "nibabel_world_affine_fallback"


def align_and_extract_subject(
    ref_path: Path,
    mov_path: Path,
    ref_mode: str,
    mov_mode: str,
    case_id: str,
    uid: int,
    out_npz: Path,
    min_dice: float = 0.75,
    output_swap: bool = False,
    use_sitk: bool = True,
) -> dict[str, Any]:
    """Align 3D pair, enforce Dice and slice overlap QC, and save (3, 2, 256, 256) NPZ."""
    ref_can = nib.as_closest_canonical(nib.load(str(ref_path)))
    mov_can = nib.as_closest_canonical(nib.load(str(mov_path)))
    ref_arr = ref_can.get_fdata(dtype=np.float64)
    if ref_arr.ndim != 3 or mov_can.ndim != 3:
        return {"case_id": case_id, "status": "excluded", "reason": f"Non-3D shape {ref_arr.shape}"}

    mov_aligned, reg_method = resample_moving_to_ref(ref_can, mov_can, use_sitk=use_sitk)
    mask_ref = foreground_mask(ref_arr, ref_mode)
    mask_mov = foreground_mask(mov_aligned, mov_mode)
    dice = mask_dice(mask_ref, mask_mov)
    overlap_per_z = np.sum(mask_ref & mask_mov, axis=(0, 1))
    valid_z = np.where(overlap_per_z > 200)[0]
    if valid_z.size < 20:
        return {"case_id": case_id, "status": "excluded", "reason": f"Insufficient overlap ({int(valid_z.size)})", "post_reg_dice": round(dice, 4)}
    if dice < min_dice:
        return {"case_id": case_id, "status": "excluded", "reason": f"Dice {dice:.3f} < {min_dice:.2f}", "post_reg_dice": round(dice, 4)}

    norm_ref = normalize_intensity(ref_arr, ref_mode)
    norm_mov = normalize_intensity(mov_aligned, mov_mode)
    ch0_vol, ch1_vol = (norm_mov, norm_ref) if output_swap else (norm_ref, norm_mov)
    z0, z1 = int(valid_z.min()), int(valid_z.max())
    slices = [int(round(z0 + f * (z1 - z0))) for f in (0.35, 0.50, 0.65)]
    mid_nmi = float(nmi(fit_slice_256(np.rot90(ch0_vol[:, :, slices[1]])), fit_slice_256(np.rot90(ch1_vol[:, :, slices[1]]))))

    pairs = np.stack(
        [
            np.stack([fit_slice_256(np.rot90(ch0_vol[:, :, z])), fit_slice_256(np.rot90(ch1_vol[:, :, z]))], axis=0)
            for z in slices
        ],
        axis=0,
    ).astype(np.float32)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, pairs=pairs, slices=np.array(slices, dtype=np.int32))
    return {
        "case_id": case_id,
        "uid": int(uid),
        "status": "included",
        "npz_path": str(out_npz),
        "reg_method": reg_method,
        "post_reg_dice": round(dice, 4),
        "mid_slice_nmi": round(mid_nmi, 4),
        "slices": slices,
        "ref_shape": list(ref_arr.shape),
        "mov_shape": list(mov_can.shape),
    }
