"""Independent equation-level implementation of Patel et al. (2025), Eqs. 4-16.

DOI: 10.1038/s41598-025-07831-8. NOT the authors' implementation.
Explicit choices where unspecified: Gaussian sigma=1, radius=2, reflect padding;
2x2 nonoverlapping blocks; equal detail magnitudes averaged; final clipping [0, 1].
Eq. 6 is deliberately implemented as printed (inverse min-max).
"""

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, sobel, uniform_filter

ALPHAS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
MAD_NORMAL_SCALE = 0.6744897501960817
EPS = 1e-12


def _max_abs_detail(da: np.ndarray, db: np.ndarray) -> np.ndarray:
    """Select maximum-absolute detail coefficient, averaging exact ties."""
    abs_a = np.abs(da)
    abs_b = np.abs(db)
    return np.where(abs_a > abs_b, da, np.where(abs_b > abs_a, db, 0.5 * (da + db)))


def _mad_noise(highpass_values: np.ndarray) -> float:
    """Compute Gaussian-calibrated MAD noise proxy from high-pass coefficients."""
    median_val = np.median(highpass_values)
    mad = np.median(np.abs(highpass_values - median_val))
    return float(mad / MAD_NORMAL_SCALE)


def intuitionistic(base: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute IFS membership, non-membership, and hesitancy (Eqs. 6-9)."""
    if not 0.0 <= alpha <= 2.5:
        raise ValueError("Pilot alpha range is [0, 2.5]")

    lo = base.min()
    hi = base.max()
    mu = (hi - base) / (hi - lo) if hi > lo else np.full_like(base, 0.5)

    membership = (1.0 + alpha) * mu / (1.0 + alpha * mu)
    nonmembership = (1.0 - mu) / (1.0 + (3.0 * alpha + alpha * alpha + 1.0) * mu)
    hesitancy = 1.0 - membership - nonmembership
    return membership, nonmembership, hesitancy


def similarity_map(base: np.ndarray, alpha: float) -> np.ndarray:
    """Compute pixelwise IFS similarity to the crisp target C=(1, 0, 0) (Eqs. 10-11)."""
    membership, nonmembership, hesitancy = intuitionistic(base, alpha)
    result = np.zeros_like(base)

    for delta in (1.0 - membership, nonmembership, hesitancy):
        dmin = delta.min()
        dmax = delta.max()
        result += (2.0 - delta - dmax) / (2.0 + dmin - dmax) * (1.0 - delta)

    return result / 3.0


def guided_denoise(detail: np.ndarray, eps: float, size: int = 5) -> np.ndarray:
    """Apply O(N) self-guided box filter (Li et al., 2013) to preserve edges while smoothing noise."""
    if eps <= EPS:
        return detail

    mean_i = uniform_filter(detail, size=size, mode="reflect")
    corr_i = uniform_filter(detail * detail, size=size, mode="reflect")
    var_i = np.maximum(corr_i - mean_i * mean_i, 0.0)

    a = var_i / (var_i + eps)
    b = mean_i - a * mean_i
    mean_a = uniform_filter(a, size=size, mode="reflect")
    mean_b = uniform_filter(b, size=size, mode="reflect")
    return mean_a * detail + mean_b


class FusionPair:
    """Pre-decomposed image pair supporting repeated base selection and detail denoising."""

    def __init__(self, a: np.ndarray, b: np.ndarray, sigma: float = 1.0) -> None:
        self.a = np.asarray(a, dtype=np.float64)
        self.b = np.asarray(b, dtype=np.float64)

        if self.a.shape != self.b.shape or self.a.ndim != 2:
            raise ValueError("Matched 2D images required")
        if any(dim % 2 for dim in self.a.shape):
            raise ValueError("Even image dimensions required for 2x2 blocks")
        if not np.isfinite(self.a).all() or not np.isfinite(self.b).all():
            raise ValueError("Nonfinite input")

        self.ba = gaussian_filter(self.a, sigma=sigma, radius=2, mode="reflect")
        self.bb = gaussian_filter(self.b, sigma=sigma, radius=2, mode="reflect")
        self.da = self.a - self.ba
        self.db = self.b - self.bb
        self.detail = _max_abs_detail(self.da, self.db)

    def fast_features(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Extract strided 2x noise, contrast, and detail descriptors reusing base/detail layers."""
        descriptors = []
        for img, smooth, det in ((self.a, self.ba, self.da), (self.b, self.bb, self.db)):
            sub = smooth[::2, ::2]
            mask = (
                (sub[1:-1, 1:-1] > 0.05)
                & (sub[:-2, 1:-1] > 0.05)
                & (sub[2:, 1:-1] > 0.05)
                & (sub[1:-1, :-2] > 0.05)
                & (sub[1:-1, 2:] > 0.05)
            )
            height, width = mask.shape
            img_crop = img[2 : 2 + 2 * height : 2, 2 : 2 + 2 * width : 2]
            det_crop = det[2 : 2 + 2 * height : 2, 2 : 2 + 2 * width : 2]

            if mask.sum() < 50:
                mask = np.ones((height, width), dtype=bool)

            p10, p90 = np.percentile(img_crop[mask], [10, 90])
            hh = 0.5 * (img[:-1:2, :-1:2] - img[1::2, :-1:2] - img[:-1:2, 1::2] + img[1::2, 1::2])
            noise = _mad_noise(hh[1 : 1 + height, 1 : 1 + width][mask])
            contrast = float(p90 - p10)
            detail_energy = float(np.mean(np.abs(det_crop[mask])))
            descriptors.append((noise, contrast, detail_energy))

        return descriptors[0], descriptors[1]

    def base_layer(self, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        """Compute IFS 2x2 block-selected base layer and selection map."""
        sa = similarity_map(self.ba, float(alpha))
        sb = similarity_map(self.bb, float(alpha))
        height, width = self.a.shape

        diff = (
            sa.reshape(height // 2, 2, width // 2, 2).sum(axis=(1, 3))
            - sb.reshape(height // 2, 2, width // 2, 2).sum(axis=(1, 3))
        )
        selection = np.sign(diff).repeat(2, axis=0).repeat(2, axis=1)
        base = np.where(selection > 0, self.ba, np.where(selection < 0, self.bb, 0.5 * (self.ba + self.bb)))
        return base, selection

    def fuse(
        self,
        alpha: float,
        return_selection: bool = False,
        eps_a: float = 0.0,
        eps_b: float = 0.0,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Fuse base layers by 2x2 block similarity and combine with (optionally denoised) details."""
        base, selection = self.base_layer(alpha)

        if eps_a > 0.0 or eps_b > 0.0:
            da_clean = guided_denoise(self.da, eps_a) if eps_a > 0.0 else self.da
            db_clean = guided_denoise(self.db, eps_b) if eps_b > 0.0 else self.db
            detail = _max_abs_detail(da_clean, db_clean)
        else:
            detail = self.detail

        fused = np.clip(base + detail, 0.0, 1.0)
        return (fused, selection) if return_selection else fused


def modality_feature_vector(
    fi: tuple[float, float, float],
    fj: tuple[float, float, float],
) -> np.ndarray:
    """Build symmetric-ready 11-element descriptor vector for modality i given counterpart j."""
    ni, ci, di = fi
    nj, cj, dj = fj
    return np.array(
        [
            ni,
            nj,
            ci,
            cj,
            di,
            dj,
            ni ** 2,
            ni * ci,
            ci / (ni + 1e-3),
            np.log1p(ni * 100.0),
            ni - nj,
        ],
        dtype=np.float64,
    )


def predict_linear(model: dict, x: np.ndarray) -> float:
    """Evaluate a standardized linear (OLS or Ridge) model and clip output to bounds."""
    cols = model.get("columns")
    arr = np.asarray(x)[cols] if cols is not None else np.asarray(x)
    z = (arr - np.array(model["feature_mean"])) / np.array(model["feature_scale"])
    raw = model["intercept"] + z @ np.array(model["coefficients"])
    return float(np.clip(raw, *model["clip"]))


def guided_filter_fusion(
    a: np.ndarray,
    b: np.ndarray,
    model: dict,
    alpha: float = 0.0,
    sigma: float = 1.0,
    return_details: bool = False,
):
    """Run one-pass fusion using Ridge-predicted per-modality Guided Filter regularization."""
    pair = FusionPair(a, b, sigma)
    f1, f2 = pair.fast_features()
    floor = float(model.get("noise_floor", 0.0))

    e1 = max(0.0, f1[0] - floor)
    e2 = max(0.0, f2[0] - floor)
    k1 = predict_linear(model, modality_feature_vector(f1, f2)) if e1 > 0.0 else 0.0
    k2 = predict_linear(model, modality_feature_vector(f2, f1)) if e2 > 0.0 else 0.0

    fused = pair.fuse(alpha, eps_a=(k1 * e1) ** 2, eps_b=(k2 * e2) ** 2)
    return (fused, k1, k2, f1, f2) if return_details else fused


def fusion(a: np.ndarray, b: np.ndarray, alpha: float = 2.0, sigma: float = 1.0) -> np.ndarray:
    """Run baseline Patel et al. (2025) fusion without detail denoising."""
    return FusionPair(a, b, sigma).fuse(alpha)


def features(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Extract four input-only descriptors: two MAD noise proxies and two IQR contrasts.

    The MAD/0.67449 estimator is a Gaussian-calibrated proxy, NOT an unbiased
    Rician MRI noise estimator. Used as a learned feature only.
    """
    noise = []
    contrast = []
    for image in (a, b):
        arr = np.asarray(image)
        smooth = gaussian_filter(arr, 1)
        mask = binary_erosion(smooth > 0.05, iterations=2)
        if mask.sum() < 100:
            mask = np.ones(arr.shape, dtype=bool)

        p10, p90 = np.percentile(arr[mask], [10, 90])
        contrast.append(p90 - p10)

        hh = 0.5 * (arr[:-1, :-1] - arr[1:, :-1] - arr[:-1, 1:] + arr[1:, 1:])
        valid = mask[:-1, :-1] & mask[1:, 1:]
        noise.append(_mad_noise(hh[valid]))

    return np.array(noise + contrast)


def corrupt(image: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Apply image-domain Rician noise stress test on already reconstructed magnitude images."""
    if sigma == 0.0:
        return image.copy()
    real = image + rng.normal(0.0, sigma, image.shape)
    imag = rng.normal(0.0, sigma, image.shape)
    return np.sqrt(real ** 2 + imag ** 2)


def edges(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute Sobel gradient magnitude and orientation with reflect boundaries."""
    gx = sobel(image, axis=1, mode="reflect")
    gy = sobel(image, axis=0, mode="reflect")
    return np.hypot(gx, gy), np.arctan2(gy, gx)


class EdgeMetric:
    """Xydeas-Petrovic Q_AB/F with edge weights L=1 and modulo-pi orientation agreement."""

    def __init__(self, a: np.ndarray, b: np.ndarray) -> None:
        self.sources = [edges(a), edges(b)]

    def __call__(self, fused: np.ndarray) -> float:
        gf, af = edges(fused)
        numerator = 0.0
        denominator = 0.0

        for gs, as_ in self.sources:
            max_g = np.maximum(gs, gf)
            ratio = np.divide(np.minimum(gs, gf), max_g, out=np.ones_like(gs), where=max_g > EPS)
            angle = np.abs((as_ - af + np.pi / 2.0) % np.pi - np.pi / 2.0)
            angle_agreement = 1.0 - angle / (np.pi / 2.0)

            qg = 0.9994 / (1.0 + np.exp(-15.0 * (ratio - 0.5)))
            qa = 0.9879 / (1.0 + np.exp(-22.0 * (angle_agreement - 0.8)))
            numerator += np.sum(qg * qa * gs)
            denominator += gs.sum()

        return float(numerator / denominator) if denominator > EPS else 1.0


def nmi(a: np.ndarray, b: np.ndarray, bins: int = 64) -> float:
    """Compute global intensity normalized mutual information (NOT FMI)."""
    joint = np.histogram2d(
        np.clip(a.ravel(), 0.0, 1.0),
        np.clip(b.ravel(), 0.0, 1.0),
        bins=bins,
        range=((0.0, 1.0), (0.0, 1.0)),
    )[0]
    joint /= joint.sum()
    pa = joint.sum(axis=1)
    pb = joint.sum(axis=0)
    den = pa[:, None] * pb[None, :]

    nz = joint > 0
    mi = np.sum(joint[nz] * np.log(joint[nz] / den[nz]))
    ha = -np.sum(pa[pa > 0] * np.log(pa[pa > 0]))
    hb = -np.sum(pb[pb > 0] * np.log(pb[pb > 0]))
    return float(2.0 * mi / (ha + hb)) if (ha + hb) > EPS else 1.0
