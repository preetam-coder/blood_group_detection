"""CLI for rapid non-invasive blood group prediction from a digitized fingerprint."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np

from src.emergency_triage import assess_triage_sample
from src.feature_extractor import FEATURE_COLUMNS, extract_features_from_image
from src.fingerprint_generator import BLOOD_GROUPS, synthesize_fingerprint_image


def predict_from_image(image_path: str | Path, project_root: str | Path) -> Dict[str, Any]:
    """Extract dermatoglyphic features from an image and run the trained classifier."""
    root = Path(project_root)
    model = joblib.load(root / "models" / "best_model.joblib")
    le = joblib.load(root / "models" / "label_encoder.joblib")

    t0 = time.perf_counter()
    feats = extract_features_from_image(image_path)
    feat_extract_ms = (time.perf_counter() - t0) * 1000.0

    X = np.array([[feats[col] for col in FEATURE_COLUMNS]], dtype=np.float64)

    t1 = time.perf_counter()
    if hasattr(model, "predict_proba"):
        proba_vec = model.predict_proba(X)[0]
    else:
        scores = model.decision_function(X)[0]
        exp_s = np.exp(scores - np.max(scores))
        proba_vec = exp_s / exp_s.sum()
    infer_ms = (time.perf_counter() - t1) * 1000.0

    probs = {str(cls): float(p) for cls, p in zip(le.classes_, proba_vec)}
    triage = assess_triage_sample(probs)

    pattern_scores = {
        "whorl": feats["whorl_score"],
        "loop": feats["loop_score"],
        "arch": feats["arch_score"],
    }
    dominant_pattern = max(pattern_scores, key=pattern_scores.get)

    return {
        "image_path": str(image_path),
        "dermatoglyphic_summary": {
            "dominant_pattern": dominant_pattern,
            "whorl_score": round(feats["whorl_score"], 3),
            "loop_score": round(feats["loop_score"], 3),
            "arch_score": round(feats["arch_score"], 3),
            "pattern_intensity_index": round(feats["pattern_intensity_index"], 3),
            "ridge_count_mean": round(feats["ridge_count_mean"], 2),
            "ridge_count_max": round(feats["ridge_count_max"], 2),
            "ridge_frequency_cycles_px": round(feats["ridge_frequency"], 4),
            "ridge_to_valley_ratio": round(feats["ridge_to_valley_width_ratio"], 3),
            "minutiae_density_per_1k_px": round(feats["total_minutiae_density"], 3),
        },
        "latency_ms": {
            "feature_extraction_ms": round(feat_extract_ms, 2),
            "model_inference_ms": round(infer_ms, 2),
            "total_ms": round(feat_extract_ms + infer_ms, 2),
        },
        "triage_result": triage,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict Blood Group from Digitized Fingerprint Image")
    parser.add_argument("--image", type=str, default=None, help="Path to digitized grayscale fingerprint PNG")
    parser.add_argument("--demo-group", type=str, default="AB+", choices=BLOOD_GROUPS, help="Synthesize demo sample if --image omitted")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent

    if args.image is None:
        from PIL import Image

        rng = np.random.default_rng(2026)
        img_arr, meta = synthesize_fingerprint_image(args.demo_group, rng=rng)
        demo_path = project_root / "data" / "demo_query_fingerprint.png"
        demo_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img_arr, mode="L").save(demo_path)
        image_path = demo_path
        print(f"[Demo Mode] Synthesized query fingerprint for ground-truth {args.demo_group} (true pattern: {meta['true_pattern_type']})")
    else:
        image_path = Path(args.image)

    result = predict_from_image(image_path, project_root)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
