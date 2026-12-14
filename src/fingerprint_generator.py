"""Digitized fingerprint biometric dataset generator for blood group detection.

Synthesizes realistic 160x160 grayscale digitized fingerprint images across the
8 standard ABO/Rh blood groups (A+, A-, B+, B-, AB+, AB-, O+, O-) with
dermatoglyphic pattern families (whorls, loops, arches) and morphological
attributes (ridge frequency, ridge thickness, core-delta geometry, minutiae
dislocations, and sensor noise).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image


BLOOD_GROUPS: List[str] = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]


@dataclass(frozen=True)
class BloodGroupProfile:
    """Generative dermatoglyphic & morphological priors per blood group."""

    pattern_probs: Tuple[float, float, float]  # (whorl, loop, arch)
    ridge_freq_mean: float  # cycles per pixel (~0.095 - 0.145)
    ridge_freq_std: float
    duty_cycle_mean: float  # ridge-to-valley ratio shift (-0.35 to +0.35)
    duty_cycle_std: float
    core_delta_sep_mean: float  # normalized core-delta separation
    curvature_gain: float  # orientation curvature / swirl intensity
    minutiae_count_mean: float  # phase dislocations creating endings/bifurcations


# Grounded in dermatoglyphic literature tendencies (loops most prevalent overall,
# elevated whorls in B/AB, elevated loops/arches in O/A, subtle Rh density &
# ridge-width shifts) with realistic biological overlap between groups.
BLOOD_GROUP_PROFILES: Dict[str, BloodGroupProfile] = {
    "A+": BloodGroupProfile(
        pattern_probs=(0.28, 0.62, 0.10),
        ridge_freq_mean=0.114,
        ridge_freq_std=0.007,
        duty_cycle_mean=0.08,
        duty_cycle_std=0.09,
        core_delta_sep_mean=0.40,
        curvature_gain=0.95,
        minutiae_count_mean=11.0,
    ),
    "A-": BloodGroupProfile(
        pattern_probs=(0.22, 0.56, 0.22),
        ridge_freq_mean=0.105,
        ridge_freq_std=0.007,
        duty_cycle_mean=-0.16,
        duty_cycle_std=0.09,
        core_delta_sep_mean=0.33,
        curvature_gain=0.82,
        minutiae_count_mean=8.5,
    ),
    "B+": BloodGroupProfile(
        pattern_probs=(0.54, 0.40, 0.06),
        ridge_freq_mean=0.123,
        ridge_freq_std=0.007,
        duty_cycle_mean=0.18,
        duty_cycle_std=0.09,
        core_delta_sep_mean=0.49,
        curvature_gain=1.18,
        minutiae_count_mean=14.0,
    ),
    "B-": BloodGroupProfile(
        pattern_probs=(0.44, 0.44, 0.12),
        ridge_freq_mean=0.112,
        ridge_freq_std=0.007,
        duty_cycle_mean=-0.12,
        duty_cycle_std=0.09,
        core_delta_sep_mean=0.43,
        curvature_gain=1.08,
        minutiae_count_mean=10.5,
    ),
    "AB+": BloodGroupProfile(
        pattern_probs=(0.64, 0.32, 0.04),
        ridge_freq_mean=0.133,
        ridge_freq_std=0.007,
        duty_cycle_mean=0.26,
        duty_cycle_std=0.09,
        core_delta_sep_mean=0.56,
        curvature_gain=1.32,
        minutiae_count_mean=17.5,
    ),
    "AB-": BloodGroupProfile(
        pattern_probs=(0.52, 0.36, 0.12),
        ridge_freq_mean=0.121,
        ridge_freq_std=0.007,
        duty_cycle_mean=-0.24,
        duty_cycle_std=0.09,
        core_delta_sep_mean=0.48,
        curvature_gain=1.20,
        minutiae_count_mean=13.5,
    ),
    "O+": BloodGroupProfile(
        pattern_probs=(0.20, 0.72, 0.08),
        ridge_freq_mean=0.104,
        ridge_freq_std=0.007,
        duty_cycle_mean=0.14,
        duty_cycle_std=0.09,
        core_delta_sep_mean=0.35,
        curvature_gain=0.88,
        minutiae_count_mean=9.5,
    ),
    "O-": BloodGroupProfile(
        pattern_probs=(0.14, 0.56, 0.30),
        ridge_freq_mean=0.096,
        ridge_freq_std=0.007,
        duty_cycle_mean=-0.22,
        duty_cycle_std=0.09,
        core_delta_sep_mean=0.28,
        curvature_gain=0.72,
        minutiae_count_mean=7.0,
    ),
}


def _compute_orientation_and_phase(
    size: int,
    pattern_type: str,
    ridge_freq: float,
    core_offset: Tuple[float, float],
    core_delta_sep: float,
    curvature_gain: float,
    n_minutiae: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a continuous ridge phase field for whorl, loop, or arch patterns."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    cx = size * 0.5 + core_offset[0] * size
    cy = size * 0.48 + core_offset[1] * size

    dx = x - cx
    dy = y - cy
    r = np.hypot(dx, dy) + 1e-6

    if pattern_type == "whorl":
        # Concentric / spiral whorl centered around core with two outer deltas
        twist = 0.25 * curvature_gain * np.sin(np.arctan2(dy, dx) * 2.0)
        ellip_x = dx * (1.0 + 0.12 * rng.normal())
        ellip_y = dy * 0.88
        r_ellip = np.hypot(ellip_x, ellip_y)
        angle = np.arctan2(ellip_y, ellip_x)
        # Blend concentric whorl near core into gentle arch-like base at bottom
        base_blend = 1.0 / (1.0 + np.exp((dy - size * 0.26) / 10.0))
        whorl_phase = 2.0 * np.pi * ridge_freq * (r_ellip + 1.8 * twist) + 0.55 * angle
        arch_base = 2.0 * np.pi * ridge_freq * (dy + 0.12 * curvature_gain * (dx ** 2) / size)
        phase = base_blend * whorl_phase + (1.0 - base_blend) * arch_base

    elif pattern_type == "loop":
        # Classic ulnar/radial loop: ridges enter from one side, recurve around core, exit same side
        side = rng.choice([-1.0, 1.0])
        dx_s = dx * side
        # Parabolic/hyperbolic recurve around core + delta singularity
        delta_x = cx - side * core_delta_sep * size * 0.65
        delta_y = cy + core_delta_sep * size * 0.45
        d_delta = np.hypot(x - delta_x, y - delta_y) + 1e-6

        theta_core = np.arctan2(dy, dx_s)
        theta_delta = np.arctan2(y - delta_y, (x - delta_x) * side)

        # Smooth distance field deformed by loop recurve
        u = dx_s / size
        v = dy / size
        recurve = np.sqrt((u + 0.08) ** 2 + (v * 1.15) ** 2) * size
        vertical_flow = dy + 0.35 * curvature_gain * (dx_s * np.exp(-0.5 * (u ** 2 + v ** 2) / 0.18))
        blend = np.exp(-0.5 * ((dx_s / (size * 0.45)) ** 2 + (dy / (size * 0.42)) ** 2))
        phase = (
            2.0 * np.pi * ridge_freq * (blend * recurve + (1.0 - blend) * np.abs(vertical_flow))
            + 0.45 * (theta_core - 0.6 * theta_delta)
            + 0.015 * d_delta * ridge_freq
        )

    else:  # arch (plain or tented)
        # Ridges flow left-to-right with smooth central upward arch
        sigma_x = size * (0.28 + 0.05 * rng.random())
        bump_height = size * (0.18 + 0.12 * curvature_gain) * np.exp(-(dx ** 2) / (2.0 * sigma_x ** 2))
        tented = 0.0
        if rng.random() < 0.35:
            # Tented arch spike near center
            tented = size * 0.08 * np.exp(-np.abs(dx) / (size * 0.09)) * np.exp(-(dy ** 2) / (2.0 * (size * 0.25) ** 2))
        curved_y = y + bump_height + tented
        phase = 2.0 * np.pi * ridge_freq * curved_y

    # Inject realistic minutiae using seamless topological dipole pairs
    # (far-field 2*pi branch cuts cancel identically, producing genuine ridge endings/bifurcations)
    for _ in range(max(2, n_minutiae)):
        mx = rng.uniform(size * 0.18, size * 0.82)
        my = rng.uniform(size * 0.18, size * 0.82)
        ang = rng.uniform(0.0, 2.0 * np.pi)
        sep = rng.uniform(6.0, 14.0)
        dx_m = 0.5 * sep * np.cos(ang)
        dy_m = 0.5 * sep * np.sin(ang)
        charge = rng.choice([-1.0, 1.0])
        phase += charge * (
            np.arctan2(y - (my + dy_m), x - (mx + dx_m))
            - np.arctan2(y - (my - dy_m), x - (mx - dx_m))
        )

    return phase, r


def synthesize_fingerprint_image(
    blood_group: str,
    rng: np.random.Generator,
    size: int = 160,
) -> Tuple[np.ndarray, Dict[str, float | str]]:
    """Synthesize a single 160x160 uint8 digitized fingerprint image and ground truth metadata."""
    profile = BLOOD_GROUP_PROFILES[blood_group]

    pattern_type = str(rng.choice(["whorl", "loop", "arch"], p=profile.pattern_probs))
    ridge_freq = float(np.clip(rng.normal(profile.ridge_freq_mean, profile.ridge_freq_std), 0.082, 0.155))
    duty_cycle = float(np.clip(rng.normal(profile.duty_cycle_mean, profile.duty_cycle_std), -0.45, 0.45))
    core_delta_sep = float(np.clip(rng.normal(profile.core_delta_sep_mean, 0.06), 0.18, 0.68))
    curvature_gain = float(np.clip(rng.normal(profile.curvature_gain, 0.10), 0.55, 1.65))
    n_minutiae = int(np.clip(rng.poisson(profile.minutiae_count_mean), 3, 28))

    core_offset = (float(rng.normal(0.0, 0.035)), float(rng.normal(0.0, 0.035)))

    phase, _ = _compute_orientation_and_phase(
        size=size,
        pattern_type=pattern_type,
        ridge_freq=ridge_freq,
        core_offset=core_offset,
        core_delta_sep=core_delta_sep,
        curvature_gain=curvature_gain,
        n_minutiae=n_minutiae,
        rng=rng,
    )

    # Convert phase to ridges using shaped sinusoid (duty_cycle controls ridge vs valley thickness)
    wave = np.sin(phase) + duty_cycle
    # Sharpness modulated slightly by sensor pressure
    pressure = float(rng.uniform(1.6, 2.4))
    ridge_map = np.tanh(pressure * wave)

    # Normalize to [0, 1] where 0 = dark ridge, 1 = light valley (standard ink/optical scan)
    img = 0.5 * (1.0 - ridge_map)

    # Elliptical fingertip contact mask with soft edge falloff
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    nx = (x - size * 0.5) / (size * 0.43)
    ny = (y - size * 0.5) / (size * 0.47)
    ellipse_r = np.hypot(nx, ny)
    contact_mask = 1.0 / (1.0 + np.exp((ellipse_r - 0.96) * 14.0))

    # Realistic optical sensor noise + sweat pores + slight dry/wet blotches
    sensor_noise = rng.normal(0.0, 0.06, size=(size, size))
    low_freq_illumination = 0.05 * np.sin(2.0 * np.pi * x / size) + 0.04 * np.cos(2.0 * np.pi * y / size)
    img = img * contact_mask + (1.0 - contact_mask) * 0.94 + sensor_noise + low_freq_illumination

    # Subtle contrast & brightness jitter
    contrast = float(rng.uniform(0.86, 1.08))
    brightness = float(rng.uniform(-0.04, 0.04))
    img = np.clip((img - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)
    img_uint8 = (img * 255.0).astype(np.uint8)

    meta: Dict[str, float | str] = {
        "blood_group": blood_group,
        "abo_group": blood_group[:-1],
        "rh_factor": blood_group[-1],
        "true_pattern_type": pattern_type,
        "true_ridge_freq": round(ridge_freq, 5),
        "true_duty_cycle": round(duty_cycle, 4),
        "true_core_delta_sep": round(core_delta_sep, 4),
        "true_minutiae_seed": n_minutiae,
    }
    return img_uint8, meta


def generate_dataset(
    output_dir: str | Path,
    samples_per_class: int = 160,
    image_size: int = 160,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a balanced digitized fingerprint image dataset and save metadata CSV."""
    output_path = Path(output_dir)
    images_dir = output_path / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    records: List[Dict[str, object]] = []

    sample_idx = 0
    for bg in BLOOD_GROUPS:
        bg_safe = bg.replace("+", "pos").replace("-", "neg")
        for i in range(samples_per_class):
            img_uint8, meta = synthesize_fingerprint_image(bg, rng=rng, size=image_size)
            filename = f"fp_{sample_idx:04d}_{bg_safe}_{i:03d}.png"
            filepath = images_dir / filename
            Image.fromarray(img_uint8, mode="L").save(filepath)

            records.append(
                {
                    "sample_id": f"FP_{sample_idx:04d}",
                    "image_path": str(Path("images") / filename),
                    **meta,
                }
            )
            sample_idx += 1

    df = pd.DataFrame(records)
    # Shuffle deterministically
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    metadata_csv = output_path / "metadata.csv"
    df.to_csv(metadata_csv, index=False)
    return df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    df_meta = generate_dataset(data_dir, samples_per_class=160, image_size=160, seed=42)
    print(f"Generated {len(df_meta)} digitized fingerprint images in {data_dir / 'images'}")
    print(df_meta["blood_group"].value_counts().sort_index())
