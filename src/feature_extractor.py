"""Dermatoglyphic and morphological feature extraction from digitized fingerprints.

Extracts:
  1. Dermatoglyphic pattern attributes (whorl, loop, arch scores, Poincare core/delta
     indices, Pattern Intensity Index, orientation coherence & curvature).
  2. Ridge counts (horizontal, vertical, diagonal, radial max/mean ridge counts).
  3. Morphological ridge attributes (2D FFT dominant ridge frequency/wavelength,
     ridge-to-valley area & thickness ratios via distance transform, zonal ridge density).
  4. Minutiae attributes (Rutovitz crossing-number ridge endings and bifurcations).
  5. Directional Gabor energy responses & intensity entropy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.signal import find_peaks
from skimage.morphology import skeletonize


FEATURE_COLUMNS: List[str] = [
    # Dermatoglyphic pattern & orientation fields
    "whorl_score",
    "loop_score",
    "arch_score",
    "pattern_intensity_index",
    "poincare_core_score",
    "poincare_delta_score",
    "orientation_coherence",
    "orientation_coherence_std",
    "orientation_curvature",
    "orientation_entropy",
    # Ridge counts
    "ridge_count_horizontal",
    "ridge_count_vertical",
    "ridge_count_diag_pos",
    "ridge_count_diag_neg",
    "ridge_count_mean",
    "ridge_count_max",
    # Morphological & FFT ridge geometry
    "ridge_frequency",
    "ridge_wavelength_px",
    "fft_spectral_purity",
    "ridge_area_ratio",
    "mean_ridge_half_width_px",
    "mean_valley_half_width_px",
    "ridge_to_valley_width_ratio",
    "ridge_density_upper",
    "ridge_density_lower",
    "ridge_density_mean",
    # Minutiae (skeleton crossing number)
    "ridge_endings_density",
    "bifurcations_density",
    "total_minutiae_density",
    "bifurcation_to_ending_ratio",
    # Gabor directional energies & contrast
    "gabor_energy_0",
    "gabor_energy_45",
    "gabor_energy_90",
    "gabor_energy_135",
    "gabor_anisotropy",
    "intensity_std",
    "image_entropy",
]


def _build_gabor_bank() -> List[np.ndarray]:
    """Pre-build 4-orientation Gabor kernels tuned for fingerprint ridge spacing."""
    kernels = []
    for theta in (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0):
        k = cv2.getGaborKernel(
            ksize=(15, 15),
            sigma=3.5,
            theta=theta,
            lambd=8.5,
            gamma=0.65,
            psi=0.0,
            ktype=cv2.CV_32F,
        )
        k -= k.mean()
        kernels.append(k)
    return kernels


_GABOR_KERNELS = _build_gabor_bank()


def _create_roi_mask(h: int, w: int, scale: float = 0.78) -> np.ndarray:
    """Central elliptical fingertip ROI mask excluding outer boundary roll-off."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    nx = (x - w * 0.5) / (w * 0.5 * scale)
    ny = (y - h * 0.5) / (h * 0.5 * scale)
    return (nx ** 2 + ny ** 2) <= 1.0


def _count_ridges_1d(profile: np.ndarray) -> int:
    """Count dark ridge valleys (inverted as positive peaks) along a 1D scan line."""
    # Invert so dark ridges (low intensity) become peaks
    inv = 255.0 - profile.astype(np.float64)
    # Remove low-frequency illumination trend
    trend = gaussian_filter(inv, sigma=9.0)
    detrended = gaussian_filter(inv - trend, sigma=1.1)
    peaks, _ = find_peaks(detrended, distance=4, prominence=6.0)
    return int(len(peaks))


def _compute_poincare_scores(
    doubled_cos: np.ndarray,
    doubled_sin: np.ndarray,
    roi_mask: np.ndarray,
    block_size: int = 8,
) -> Tuple[float, float]:
    """Compute Poincare index core and delta strengths on block orientation field."""
    h, w = doubled_cos.shape
    bh, bw = h // block_size, w // block_size
    if bh < 4 or bw < 4:
        return 0.0, 0.0

    # Downsample doubled orientation vectors by block averaging
    c_blk = doubled_cos[: bh * block_size, : bw * block_size].reshape(bh, block_size, bw, block_size).mean(axis=(1, 3))
    s_blk = doubled_sin[: bh * block_size, : bw * block_size].reshape(bh, block_size, bw, block_size).mean(axis=(1, 3))
    m_blk = roi_mask[: bh * block_size, : bw * block_size].reshape(bh, block_size, bw, block_size).mean(axis=(1, 3)) > 0.7

    theta = 0.5 * np.arctan2(s_blk, c_blk)  # in [-pi/2, pi/2]

    # 8-neighbor clockwise offsets around each interior cell
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    core_strength = 0.0
    delta_strength = 0.0

    for r in range(1, bh - 1):
        for c in range(1, bw - 1):
            if not m_blk[r, c]:
                continue
            vals = [theta[r + dr, c + dc] for dr, dc in offsets]
            p_sum = 0.0
            for k in range(8):
                diff = vals[(k + 1) % 8] - vals[k]
                # Wrap to [-pi/2, pi/2]
                if diff > np.pi / 2.0:
                    diff -= np.pi
                elif diff < -np.pi / 2.0:
                    diff += np.pi
                p_sum += diff
            idx = p_sum / (2.0 * np.pi)
            if idx > 0.35:
                core_strength += idx
            elif idx < -0.35:
                delta_strength += abs(idx)

    return float(core_strength), float(delta_strength)


def _compute_fft_ridge_features(gray_f: np.ndarray) -> Tuple[float, float, float]:
    """Estimate dominant ridge frequency, wavelength (px), and spectral purity via 2D FFT."""
    h, w = gray_f.shape
    crop_s = min(h, w, 96)
    y0 = (h - crop_s) // 2
    x0 = (w - crop_s) // 2
    patch = gray_f[y0 : y0 + crop_s, x0 : x0 + crop_s]
    patch = patch - patch.mean()

    win = np.outer(np.hanning(crop_s), np.hanning(crop_s))
    spec = np.abs(np.fft.fftshift(np.fft.fft2(patch * win))) ** 2

    cy, cx = crop_s // 2, crop_s // 2
    yy, xx = np.mgrid[0:crop_s, 0:crop_s]
    freq_grid = np.hypot(xx - cx, yy - cy) / float(crop_s)  # cycles per pixel

    # Physical fingerprint ridge wavelength range: ~5.5 to 15 pixels -> freq in [0.065, 0.185]
    valid = (freq_grid >= 0.065) & (freq_grid <= 0.185)
    bins = np.linspace(0.065, 0.185, 36)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    radial_power = np.zeros(len(bin_centers), dtype=np.float64)

    freqs_v = freq_grid[valid]
    spec_v = spec[valid]
    bin_idx = np.clip(np.digitize(freqs_v, bins) - 1, 0, len(bin_centers) - 1)
    np.add.at(radial_power, bin_idx, spec_v)

    total_power = float(radial_power.sum()) + 1e-9
    peak_i = int(np.argmax(radial_power))

    # Parabolic sub-bin interpolation around peak for continuous frequency estimate
    if 0 < peak_i < len(radial_power) - 1:
        y_l, y_c, y_r = radial_power[peak_i - 1], radial_power[peak_i], radial_power[peak_i + 1]
        denom = y_l - 2.0 * y_c + y_r
        shift = 0.5 * (y_l - y_r) / denom if abs(denom) > 1e-12 else 0.0
        shift = float(np.clip(shift, -0.5, 0.5))
        step = bin_centers[1] - bin_centers[0]
        peak_freq = float(bin_centers[peak_i] + shift * step)
    else:
        peak_freq = float(bin_centers[peak_i])

    wavelength = 1.0 / max(peak_freq, 1e-4)
    # Spectral purity: fraction of radial power concentrated near peak +/- 1 bin
    lo = max(0, peak_i - 1)
    hi = min(len(radial_power), peak_i + 2)
    spectral_purity = float(radial_power[lo:hi].sum() / total_power)

    return peak_freq, wavelength, spectral_purity


def _compute_minutiae_features(ridge_mask: np.ndarray, roi_mask: np.ndarray) -> Tuple[float, float, float, float]:
    """Compute skeletonized ridge endings & bifurcations using Rutovitz crossing number."""
    skel = skeletonize(ridge_mask).astype(np.uint8)
    # Trim border of ROI to prevent artificial boundary endings
    h, w = skel.shape
    inner_roi = _create_roi_mask(h, w, scale=0.68) & roi_mask
    roi_area = float(inner_roi.sum()) + 1e-6

    # 8 clockwise neighbors around every pixel
    p = [
        skel[:-2, :-2],
        skel[:-2, 1:-1],
        skel[:-2, 2:],
        skel[1:-1, 2:],
        skel[2:, 2:],
        skel[2:, 1:-1],
        skel[2:, :-2],
        skel[1:-1, :-2],
    ]
    cn = np.zeros_like(skel[1:-1, 1:-1], dtype=np.int16)
    for k in range(8):
        cn += np.abs(p[k].astype(np.int16) - p[(k + 1) % 8].astype(np.int16))
    cn = cn // 2

    center_skel = (skel[1:-1, 1:-1] == 1) & inner_roi[1:-1, 1:-1]
    endings = int(((cn == 1) & center_skel).sum())
    bifurcations = int(((cn == 3) & center_skel).sum())

    # Normalize per 1,000 ROI pixels
    scale_factor = 1000.0 / roi_area
    endings_density = endings * scale_factor
    bifurcations_density = bifurcations * scale_factor
    total_density = (endings + bifurcations) * scale_factor
    bif_to_end = bifurcations / float(endings + 1.0)

    return float(endings_density), float(bifurcations_density), float(total_density), float(bif_to_end)


def extract_features_from_array(img_gray: np.ndarray) -> Dict[str, float]:
    """Extract all 37 dermatoglyphic & morphological features from a 2D uint8 grayscale image."""
    if img_gray.ndim == 3:
        img_gray = cv2.cvtColor(img_gray, cv2.COLOR_BGR2GRAY)

    h, w = img_gray.shape
    gray_f = img_gray.astype(np.float64)
    roi_mask = _create_roi_mask(h, w, scale=0.78)
    roi_pixels = gray_f[roi_mask]

    # 1. Structure tensor & orientation field
    gx = cv2.Sobel(gray_f, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_64F, 0, 1, ksize=3)

    jxx = gaussian_filter(gx * gx, sigma=3.0)
    jyy = gaussian_filter(gy * gy, sigma=3.0)
    jxy = gaussian_filter(gx * gy, sigma=3.0)

    diff_j = jxx - jyy
    sum_j = jxx + jyy + 1e-8
    coh_num = np.hypot(diff_j, 2.0 * jxy)
    coherence_map = coh_num / sum_j

    doubled_cos = diff_j / (coh_num + 1e-8)
    doubled_sin = (2.0 * jxy) / (coh_num + 1e-8)

    orientation_coherence = float(coherence_map[roi_mask].mean())
    orientation_coherence_std = float(coherence_map[roi_mask].std())

    # Curvature: gradient magnitude of doubled orientation field
    dc_y, dc_x = np.gradient(doubled_cos)
    ds_y, ds_x = np.gradient(doubled_sin)
    curvature_map = np.sqrt(dc_x ** 2 + dc_y ** 2 + ds_x ** 2 + ds_y ** 2)
    orientation_curvature = float(curvature_map[roi_mask].mean())

    # Orientation entropy across 18 bins in [0, pi)
    theta_map = 0.5 * np.arctan2(doubled_sin, doubled_cos) + np.pi / 2.0
    hist_ori, _ = np.histogram(theta_map[roi_mask], bins=18, range=(0.0, np.pi), density=False)
    p_ori = hist_ori.astype(np.float64) / (hist_ori.sum() + 1e-9)
    p_ori = p_ori[p_ori > 0]
    orientation_entropy = float(-np.sum(p_ori * np.log2(p_ori)))

    # Poincare singularities
    poincare_core_score, poincare_delta_score = _compute_poincare_scores(
        doubled_cos, doubled_sin, roi_mask, block_size=8
    )

    # 2. Gabor directional filter bank
    img_norm_f32 = ((255.0 - gray_f) / 255.0).astype(np.float32)
    gabor_energies = []
    for k in _GABOR_KERNELS:
        resp = cv2.filter2D(img_norm_f32, cv2.CV_32F, k)
        gabor_energies.append(float(np.abs(resp[roi_mask]).mean()))

    gabor_mean = float(np.mean(gabor_energies)) + 1e-8
    gabor_anisotropy = float(np.std(gabor_energies) / gabor_mean)

    # Dermatoglyphic continuous pattern scores (whorl, loop, arch)
    # Whorls: isotropic directional energy (low anisotropy), higher core strength & curvature
    # Loops: moderate anisotropy, single core + delta asymmetry, vertical/diagonal recurve
    # Arches: strong horizontal ridge flow (high gabor_90 / horizontal gradient), low core/curvature
    g0, g45, g90, g135 = gabor_energies
    horiz_dominance = g90 / (g0 + g90 + 1e-8)

    raw_whorl = (
        1.6 * max(0.0, 0.32 - gabor_anisotropy) * 3.0
        + 0.45 * min(poincare_core_score, 2.0)
        + 1.8 * max(0.0, orientation_curvature - 0.16)
    )
    raw_loop = (
        1.2 * min(poincare_core_score + poincare_delta_score, 2.0) * 0.5
        + 1.4 * gabor_anisotropy * 2.0
        + 0.8 * (1.0 - abs(horiz_dominance - 0.52))
    )
    raw_arch = (
        2.2 * max(0.0, horiz_dominance - 0.50) * 2.5
        + 1.5 * max(0.0, orientation_coherence - 0.72) * 2.0
        + 0.8 * max(0.0, 0.35 - poincare_core_score)
    )
    exp_scores = np.exp(np.clip([raw_whorl, raw_loop, raw_arch], -10.0, 10.0))
    prob_scores = exp_scores / exp_scores.sum()
    whorl_score, loop_score, arch_score = [float(v) for v in prob_scores]
    pattern_intensity_index = 2.0 * whorl_score + 1.0 * loop_score

    # 3. Ridge counts along principal dermatoglyphic axes inside central ROI
    cy, cx = h // 2, w // 2
    margin = int(h * 0.14)
    # Multiple parallel scan lines averaged/maxed for stability
    h_counts = [_count_ridges_1d(gray_f[cy + off, margin : w - margin]) for off in (-12, 0, 12)]
    v_counts = [_count_ridges_1d(gray_f[margin : h - margin, cx + off]) for off in (-12, 0, 12)]

    diag_pos = np.diag(gray_f)[margin : h - margin]
    diag_neg = np.diag(np.fliplr(gray_f))[margin : h - margin]

    rc_h = float(np.mean(h_counts))
    rc_v = float(np.mean(v_counts))
    rc_dp = float(_count_ridges_1d(diag_pos))
    rc_dn = float(_count_ridges_1d(diag_neg))
    rc_all = [rc_h, rc_v, rc_dp, rc_dn]
    rc_mean = float(np.mean(rc_all))
    rc_max = float(np.max(rc_all))

    # 4. 2D FFT ridge frequency & wavelength
    ridge_frequency, ridge_wavelength_px, fft_spectral_purity = _compute_fft_ridge_features(gray_f)

    # 5. Ridge segmentation & morphological widths (duty cycle, ridge/valley ratio)
    local_mean = gaussian_filter(gray_f, sigma=6.0)
    # Dark pixels below local background are ridges
    ridge_mask = (gray_f < (local_mean - 2.0)) & roi_mask
    valley_mask = (~ridge_mask) & roi_mask

    ridge_area_ratio = float(ridge_mask[roi_mask].mean())

    dist_ridge = distance_transform_edt(ridge_mask)
    dist_valley = distance_transform_edt(valley_mask)
    mean_ridge_half_width = float(dist_ridge[ridge_mask].mean()) if ridge_mask.any() else 0.0
    mean_valley_half_width = float(dist_valley[valley_mask].mean()) if valley_mask.any() else 0.0
    ridge_to_valley_width = mean_ridge_half_width / max(mean_valley_half_width, 1e-4)

    # Zonal ridge density (skeleton pixels per 100 ROI pixels in upper vs lower half)
    skel = skeletonize(ridge_mask)
    upper_mask = roi_mask.copy()
    upper_mask[cy:, :] = False
    lower_mask = roi_mask.copy()
    lower_mask[:cy, :] = False

    rd_upper = float(skel[upper_mask].mean() * 100.0) if upper_mask.any() else 0.0
    rd_lower = float(skel[lower_mask].mean() * 100.0) if lower_mask.any() else 0.0
    rd_mean = float(skel[roi_mask].mean() * 100.0)

    # 6. Minutiae features
    end_dens, bif_dens, tot_min_dens, bif_end_ratio = _compute_minutiae_features(ridge_mask, roi_mask)

    # 7. Intensity statistics & Shannon entropy
    intensity_std = float(roi_pixels.std())
    hist_int, _ = np.histogram(roi_pixels, bins=32, range=(0.0, 255.0))
    p_int = hist_int.astype(np.float64) / (hist_int.sum() + 1e-9)
    p_int = p_int[p_int > 0]
    image_entropy = float(-np.sum(p_int * np.log2(p_int)))

    return {
        "whorl_score": whorl_score,
        "loop_score": loop_score,
        "arch_score": arch_score,
        "pattern_intensity_index": pattern_intensity_index,
        "poincare_core_score": poincare_core_score,
        "poincare_delta_score": poincare_delta_score,
        "orientation_coherence": orientation_coherence,
        "orientation_coherence_std": orientation_coherence_std,
        "orientation_curvature": orientation_curvature,
        "orientation_entropy": orientation_entropy,
        "ridge_count_horizontal": rc_h,
        "ridge_count_vertical": rc_v,
        "ridge_count_diag_pos": rc_dp,
        "ridge_count_diag_neg": rc_dn,
        "ridge_count_mean": rc_mean,
        "ridge_count_max": rc_max,
        "ridge_frequency": ridge_frequency,
        "ridge_wavelength_px": ridge_wavelength_px,
        "fft_spectral_purity": fft_spectral_purity,
        "ridge_area_ratio": ridge_area_ratio,
        "mean_ridge_half_width_px": mean_ridge_half_width,
        "mean_valley_half_width_px": mean_valley_half_width,
        "ridge_to_valley_width_ratio": ridge_to_valley_width,
        "ridge_density_upper": rd_upper,
        "ridge_density_lower": rd_lower,
        "ridge_density_mean": rd_mean,
        "ridge_endings_density": end_dens,
        "bifurcations_density": bif_dens,
        "total_minutiae_density": tot_min_dens,
        "bifurcation_to_ending_ratio": bif_end_ratio,
        "gabor_energy_0": g0,
        "gabor_energy_45": g45,
        "gabor_energy_90": g90,
        "gabor_energy_135": g135,
        "gabor_anisotropy": gabor_anisotropy,
        "intensity_std": intensity_std,
        "image_entropy": image_entropy,
    }


def extract_features_from_image(image_path: str | Path) -> Dict[str, float]:
    """Load a digitized fingerprint image file and extract dermatoglyphic features."""
    img = Image.open(image_path).convert("L")
    return extract_features_from_array(np.asarray(img, dtype=np.uint8))


def extract_dataset_features(data_dir: str | Path) -> pd.DataFrame:
    """Extract dermatoglyphic & morphological features for all samples in metadata.csv."""
    data_path = Path(data_dir)
    meta_df = pd.read_csv(data_path / "metadata.csv")

    rows: List[Dict[str, object]] = []
    for _, row in meta_df.iterrows():
        img_path = data_path / str(row["image_path"])
        feats = extract_features_from_image(img_path)
        rows.append(
            {
                "sample_id": row["sample_id"],
                "image_path": row["image_path"],
                "blood_group": row["blood_group"],
                "abo_group": row["abo_group"],
                "rh_factor": row["rh_factor"],
                "true_pattern_type": row["true_pattern_type"],
                **feats,
            }
        )

    feat_df = pd.DataFrame(rows)
    out_csv = data_path / "extracted_features.csv"
    feat_df.to_csv(out_csv, index=False)
    return feat_df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    df_feats = extract_dataset_features(data_dir)
    print(f"Extracted {len(FEATURE_COLUMNS)} features for {len(df_feats)} fingerprints -> {data_dir / 'extracted_features.csv'}")
