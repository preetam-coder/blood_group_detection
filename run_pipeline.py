"""End-to-end pipeline runner for Blood Group Detection."""

from __future__ import annotations

from pathlib import Path

from src.emergency_triage import evaluate_emergency_triage
from src.feature_extractor import extract_dataset_features
from src.fingerprint_generator import generate_dataset
from src.predict import predict_from_image
from src.train_models import train_and_evaluate


def main() -> None:
    project_root = Path(__file__).resolve().parent
    data_dir = project_root / "data"

    print("1/4 Generating digitized fingerprint biometric dataset (1,280 samples, 8 blood groups)...")
    meta_df = generate_dataset(data_dir, samples_per_class=160, image_size=160, seed=42)
    print(f"    Saved {len(meta_df)} PNG images and metadata.csv")

    print("2/4 Extracting dermatoglyphic & morphological features from fingerprint images...")
    feat_df = extract_dataset_features(data_dir)
    print(f"    Extracted {len(feat_df)} feature vectors -> data/extracted_features.csv")

    print("3/4 Training & evaluating KNN, Random Forest, and SVM (OvO & OvR) classifiers...")
    summary = train_and_evaluate(project_root)
    print(f"    Best Classifier: {summary['best_model']}")
    for m in summary["models"]:
        print(
            f"    - {m['model']:14s} | Test Acc: {m['test_accuracy']*100:5.2f}% | "
            f"Top-2: {m['top2_accuracy']*100:5.2f}% | ABO: {m['abo_group_accuracy']*100:5.2f}% | "
            f"Rh: {m['rh_factor_accuracy']*100:5.2f}% | Macro F1: {m['macro_f1']:.3f} | "
            f"Latency: {m['inference_ms_per_sample']:.3f} ms"
        )

    print("4/4 Evaluating rapid emergency triage confidence-gated protocol...")
    triage = evaluate_emergency_triage(project_root)
    rec = next(r for r in triage["threshold_sweep"] if r["confidence_threshold"] == 0.65)
    print(
        f"    Recommended gate tau=0.65 -> Coverage: {rec['rapid_triage_coverage']*100:.1f}%, "
        f"Gated Accuracy: {rec['gated_accuracy']*100:.1f}%, "
        f"Overall Mismatch Risk: {rec['overall_protocol_mismatch_rate']*100:.1f}%"
    )

    sample_img = data_dir / str(meta_df.iloc[0]["image_path"])
    sample_pred = predict_from_image(sample_img, project_root)
    print(
        f"\nSample Inference Check ({meta_df.iloc[0]['blood_group']}): "
        f"Predicted={sample_pred['triage_result']['predicted_blood_group']} "
        f"(Conf={sample_pred['triage_result']['confidence']*100:.1f}%, "
        f"Total Latency={sample_pred['latency_ms']['total_ms']:.2f} ms)"
    )


if __name__ == "__main__":
    main()
