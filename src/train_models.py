"""Supervised multi-class training & evaluation for Blood Group Detection.

Implements and compares scikit-learn multi-class classifiers referencing:
https://scikit-learn.org/stable/modules/multiclass.html
  - K-Nearest Neighbors (KNN) - native multi-class
  - Random Forest (RF) - native multi-class ensemble
  - Support Vector Machine (SVM) - native One-vs-One (OvO) & One-vs-Rest (OvR)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    top_k_accuracy_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.svm import SVC

from src.feature_extractor import FEATURE_COLUMNS
from src.fingerprint_generator import BLOOD_GROUPS


def _abo_from_label(labels: np.ndarray) -> np.ndarray:
    return np.array([lbl[:-1] for lbl in labels])


def _rh_from_label(labels: np.ndarray) -> np.ndarray:
    return np.array([lbl[-1] for lbl in labels])


def _get_predict_proba_safe(estimator: Any, X: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)
    scores = estimator.decision_function(X)
    exp_s = np.exp(scores - np.max(scores, axis=1, keepdims=True))
    return exp_s / exp_s.sum(axis=1, keepdims=True)


def evaluate_classifier(
    name: str,
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    label_encoder: LabelEncoder,
    cv: StratifiedKFold,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Run CV, measure inference latency, and compute 8-class + ABO/Rh diagnostics."""
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)

    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    y_proba = _get_predict_proba_safe(model, X_test)
    infer_ms_per_sample = ((time.perf_counter() - t0) / len(X_test)) * 1000.0

    y_test_str = label_encoder.inverse_transform(y_test)
    y_pred_str = label_encoder.inverse_transform(y_pred)

    abo_acc = accuracy_score(_abo_from_label(y_test_str), _abo_from_label(y_pred_str))
    rh_acc = accuracy_score(_rh_from_label(y_test_str), _rh_from_label(y_pred_str))

    n_classes = len(label_encoder.classes_)
    y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))
    roc_auc_ovr = roc_auc_score(y_test_bin, y_proba, average="macro", multi_class="ovr")

    report = classification_report(
        y_test,
        y_pred,
        target_names=list(label_encoder.classes_),
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "model": name,
        "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
        "cv_accuracy_std": round(float(cv_scores.std()), 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "top2_accuracy": round(float(top_k_accuracy_score(y_test, y_proba, k=2)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_test, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "roc_auc_ovr_macro": round(float(roc_auc_ovr), 4),
        "abo_group_accuracy": round(float(abo_acc), 4),
        "rh_factor_accuracy": round(float(rh_acc), 4),
        "inference_ms_per_sample": round(float(infer_ms_per_sample), 4),
        "classification_report": report,
    }
    return metrics, y_pred, y_proba


def _plot_sample_fingerprints(df: pd.DataFrame, data_dir: Path, reports_dir: Path) -> None:
    """Visualize sample digitized fingerprint images across blood groups."""
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.8))
    fig.suptitle("Digitized Fingerprint Biometric Patterns Across Blood Groups", fontsize=14, fontweight="bold")

    for ax, bg in zip(axes.flat, BLOOD_GROUPS):
        row = df[df["blood_group"] == bg].iloc[0]
        img = Image.open(data_dir / row["image_path"])
        ax.imshow(img, cmap="gray")
        ax.set_title(
            f"Blood Group: {bg}\nPattern: {row['true_pattern_type'].title()} | RC: {row['ridge_count_mean']:.1f}",
            fontsize=9.5,
        )
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(reports_dir / "sample_fingerprints.png", dpi=160)
    plt.close(fig)


def _plot_dermatoglyphic_analysis(df: pd.DataFrame, reports_dir: Path) -> None:
    """Plot dermatoglyphic pattern proportions and morphological distributions by blood group."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Dermatoglyphic & Morphological Signatures by Blood Group", fontsize=14, fontweight="bold")

    # 1. Pattern proportions (whorl / loop / arch) per blood group
    ct = pd.crosstab(df["blood_group"], df["true_pattern_type"], normalize="index").reindex(BLOOD_GROUPS)
    ct[["whorl", "loop", "arch"]].plot(
        kind="bar",
        stacked=True,
        ax=axes[0, 0],
        color=["#2b5c8f", "#4ca3dd", "#f29e4c"],
        edgecolor="white",
    )
    axes[0, 0].set_title("Fingerprint Pattern Distribution (Whorl / Loop / Arch)")
    axes[0, 0].set_ylabel("Proportion")
    axes[0, 0].set_xlabel("Blood Group")
    axes[0, 0].legend(title="Pattern", loc="upper right")
    axes[0, 0].tick_params(axis="x", rotation=0)

    # 2. Mean Ridge Count by blood group
    data_rc = [df[df["blood_group"] == bg]["ridge_count_mean"].values for bg in BLOOD_GROUPS]
    axes[0, 1].boxplot(data_rc, tick_labels=BLOOD_GROUPS, patch_artist=True)
    axes[0, 1].set_title("Mean Ridge Count Across Blood Groups")
    axes[0, 1].set_ylabel("Ridge Count (scan-line peaks)")
    axes[0, 1].set_xlabel("Blood Group")
    axes[0, 1].grid(axis="y", alpha=0.3)

    # 3. FFT Ridge Frequency (cycles/px) by blood group
    data_rf = [df[df["blood_group"] == bg]["ridge_frequency"].values for bg in BLOOD_GROUPS]
    axes[1, 0].boxplot(data_rf, tick_labels=BLOOD_GROUPS, patch_artist=True)
    axes[1, 0].set_title("Dominant Ridge Frequency (2D FFT) by Blood Group")
    axes[1, 0].set_ylabel("Spatial Frequency (cycles/px)")
    axes[1, 0].set_xlabel("Blood Group")
    axes[1, 0].grid(axis="y", alpha=0.3)

    # 4. Ridge-to-Valley Width Ratio (Rh+ vs Rh- & ABO differentiation)
    data_rv = [df[df["blood_group"] == bg]["ridge_to_valley_width_ratio"].values for bg in BLOOD_GROUPS]
    axes[1, 1].boxplot(data_rv, tick_labels=BLOOD_GROUPS, patch_artist=True)
    axes[1, 1].set_title("Ridge-to-Valley Thickness Ratio (Morphology)")
    axes[1, 1].set_ylabel("Ridge / Valley Width Ratio")
    axes[1, 1].set_xlabel("Blood Group")
    axes[1, 1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(reports_dir / "dermatoglyphic_analysis.png", dpi=160)
    plt.close(fig)


def _plot_model_comparison(results: List[Dict[str, Any]], reports_dir: Path) -> None:
    """Bar chart comparing KNN, Random Forest, SVM (OvO), and SVM (OvR)."""
    names = [r["model"] for r in results]
    acc_8 = [r["test_accuracy"] * 100 for r in results]
    acc_top2 = [r["top2_accuracy"] * 100 for r in results]
    acc_abo = [r["abo_group_accuracy"] * 100 for r in results]
    acc_rh = [r["rh_factor_accuracy"] * 100 for r in results]

    x = np.arange(len(names))
    w = 0.2

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [2.2, 1]})
    fig.suptitle("Multi-Class Classifier Diagnostic Performance & Latency", fontsize=14, fontweight="bold")

    ax1.bar(x - 1.5 * w, acc_8, w, label="8-Class Blood Group Acc", color="#1f4e78")
    ax1.bar(x - 0.5 * w, acc_top2, w, label="Top-2 Accuracy", color="#3a7ca5")
    ax1.bar(x + 0.5 * w, acc_abo, w, label="ABO Group Acc (4-class)", color="#52b788")
    ax1.bar(x + 1.5 * w, acc_rh, w, label="Rh Factor Acc (2-class)", color="#f4a261")

    for idx, val in enumerate(acc_8):
        ax1.text(idx - 1.5 * w, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=12, ha="right")
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Diagnostic Accuracy Breakdown")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(axis="y", alpha=0.3)

    latencies = [r["inference_ms_per_sample"] for r in results]
    bars = ax2.barh(names, latencies, color=["#6c757d", "#2a9d8f", "#264653", "#e76f51"])
    for bar, lat in zip(bars, latencies):
        ax2.text(lat + max(latencies) * 0.03, bar.get_y() + bar.get_height() / 2, f"{lat:.3f} ms", va="center", fontsize=9)
    ax2.set_xlabel("Inference Time (ms / sample)")
    ax2.set_title("Rapid Triage Inference Latency")
    ax2.set_xlim(0, max(latencies) * 1.32)
    ax2.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(reports_dir / "model_comparison.png", dpi=160)
    plt.close(fig)


def _plot_confusion_matrices(
    predictions: Dict[str, np.ndarray],
    y_test: np.ndarray,
    class_names: List[str],
    reports_dir: Path,
) -> None:
    """Plot confusion matrices for each multi-class classifier."""
    n = len(predictions)
    cols = 2
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(13, 5.5 * rows))
    fig.suptitle("Multi-Class Confusion Matrices (8 ABO/Rh Blood Groups)", fontsize=14, fontweight="bold")

    for ax, (name, y_pred) in zip(axes.flat, predictions.items()):
        cm = confusion_matrix(y_test, y_pred)
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(f"{name} (Acc: {accuracy_score(y_test, y_pred)*100:.1f}%)")
        tick_marks = np.arange(len(class_names))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(class_names)
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Predicted Blood Group")
        ax.set_ylabel("True Blood Group")

        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=8.5,
                )

    plt.tight_layout()
    plt.savefig(reports_dir / "confusion_matrices.png", dpi=160)
    plt.close(fig)


def _plot_feature_importance_and_roc(
    rf_model: RandomForestClassifier,
    best_name: str,
    best_proba: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    reports_dir: Path,
) -> None:
    """Plot top Random Forest feature importances and OvR ROC curves for the best classifier."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Feature Importance & Multi-Class One-vs-Rest ROC Curves", fontsize=14, fontweight="bold")

    # Left: Random Forest top 15 feature importances
    importances = rf_model.feature_importances_
    top_idx = np.argsort(importances)[-15:]
    ax1.barh([FEATURE_COLUMNS[i] for i in top_idx], importances[top_idx], color="#2a9d8f")
    ax1.set_title("Top 15 Dermatoglyphic & Morphological Features (RF)")
    ax1.set_xlabel("Gini Importance")
    ax1.grid(axis="x", alpha=0.3)

    # Right: Multi-class OvR ROC curves for best model
    y_bin = label_binarize(y_test, classes=list(range(len(class_names))))
    for i, cname in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_bin[:, i], best_proba[:, i])
        auc_i = roc_auc_score(y_bin[:, i], best_proba[:, i])
        ax2.plot(fpr, tpr, lw=1.8, label=f"{cname} (AUC={auc_i:.3f})")

    ax2.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    ax2.set_title(f"One-vs-Rest ROC Curves — Best Model: {best_name}")
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(reports_dir / "feature_importance_and_roc.png", dpi=160)
    plt.close(fig)


def train_and_evaluate(project_root: str | Path) -> Dict[str, Any]:
    """Train KNN, Random Forest, and SVM (OvO & OvR) classifiers and save artifacts."""
    root = Path(project_root)
    data_dir = root / "data"
    models_dir = root / "models"
    reports_dir = root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_dir / "extracted_features.csv")
    X = df[FEATURE_COLUMNS].values.astype(np.float64)

    le = LabelEncoder()
    le.fit(BLOOD_GROUPS)
    y = le.transform(df["blood_group"].values)

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, np.arange(len(df)), test_size=0.20, stratify=y, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 1. K-Nearest Neighbors (KNN)
    knn_pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])
    knn_search = GridSearchCV(
        knn_pipe,
        param_grid={
            "knn__n_neighbors": [5, 7, 11, 15],
            "knn__weights": ["uniform", "distance"],
            "knn__metric": ["euclidean", "manhattan"],
        },
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
    )
    knn_search.fit(X_train, y_train)
    best_knn = knn_search.best_estimator_

    # 2. Random Forest (RF)
    rf_search = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        param_grid={
            "n_estimators": [200, 350],
            "max_depth": [None, 14, 22],
            "min_samples_split": [2, 5],
            "class_weight": ["balanced", None],
        },
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
    )
    rf_search.fit(X_train, y_train)
    best_rf = rf_search.best_estimator_

    # 3. Support Vector Machine — Native One-vs-One (OvO) via SVC
    svm_ovo_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42)),
        ]
    )
    svm_ovo_search = GridSearchCV(
        svm_ovo_pipe,
        param_grid={"svm__C": [0.5, 1.0, 2.5, 5.0, 10.0], "svm__gamma": ["scale", 0.02, 0.05]},
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
    )
    svm_ovo_search.fit(X_train, y_train)
    best_svm_ovo = svm_ovo_search.best_estimator_

    # 4. Support Vector Machine — One-vs-Rest (OvR) wrapper (sklearn.multiclass)
    svm_ovr_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "ovr_svm",
                OneVsRestClassifier(
                    SVC(
                        kernel="rbf",
                        C=svm_ovo_search.best_params_["svm__C"],
                        gamma=svm_ovo_search.best_params_["svm__gamma"],
                        probability=True,
                        class_weight="balanced",
                        random_state=42,
                    ),
                    n_jobs=-1,
                ),
            ),
        ]
    )
    svm_ovr_pipe.fit(X_train, y_train)

    candidates = [
        ("KNN", best_knn, knn_search.best_params_),
        ("Random Forest", best_rf, rf_search.best_params_),
        ("SVM (RBF OvO)", best_svm_ovo, svm_ovo_search.best_params_),
        ("SVM (RBF OvR)", svm_ovr_pipe, {"inherited_from_svm_search": svm_ovo_search.best_params_}),
    ]

    results: List[Dict[str, Any]] = []
    predictions: Dict[str, np.ndarray] = {}
    probas: Dict[str, np.ndarray] = {}

    for name, est, best_params in candidates:
        metrics, y_pred, y_proba = evaluate_classifier(name, est, X_train, y_train, X_test, y_test, le, cv)
        metrics["best_params"] = best_params
        results.append(metrics)
        predictions[name] = y_pred
        probas[name] = y_proba

    # Determine best classifier by held-out test accuracy (tie-break by macro_f1)
    best_entry = max(results, key=lambda r: (r["test_accuracy"], r["macro_f1"]))
    best_model_name = best_entry["model"]
    best_estimator = dict((n, e) for n, e, _ in candidates)[best_model_name]

    # Persist models & label encoder
    joblib.dump(le, models_dir / "label_encoder.joblib")
    joblib.dump(best_knn, models_dir / "knn_model.joblib")
    joblib.dump(best_rf, models_dir / "random_forest_model.joblib")
    joblib.dump(best_svm_ovo, models_dir / "svm_ovo_model.joblib")
    joblib.dump(svm_ovr_pipe, models_dir / "svm_ovr_model.joblib")
    joblib.dump(best_estimator, models_dir / "best_model.joblib")

    # Save test split predictions for downstream emergency triage analysis
    test_df = df.iloc[idx_test].copy().reset_index(drop=True)
    test_df["predicted_blood_group"] = le.inverse_transform(predictions[best_model_name])
    best_p = probas[best_model_name]
    for ci, cname in enumerate(le.classes_):
        test_df[f"prob_{cname}"] = best_p[:, ci]
    test_df.to_csv(reports_dir / "test_predictions.csv", index=False)

    # Save comparison JSON
    summary = {
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "num_features": len(FEATURE_COLUMNS),
        "classes": list(le.classes_),
        "best_model": best_model_name,
        "models": results,
    }
    with open(reports_dir / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Generate diagnostic visualizations
    _plot_sample_fingerprints(df, data_dir, reports_dir)
    _plot_dermatoglyphic_analysis(df, reports_dir)
    _plot_model_comparison(results, reports_dir)
    _plot_confusion_matrices(predictions, y_test, list(le.classes_), reports_dir)
    _plot_feature_importance_and_roc(
        best_rf, best_model_name, probas[best_model_name], y_test, list(le.classes_), reports_dir
    )

    return summary


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    summary = train_and_evaluate(project_root)
    print(f"Best model: {summary['best_model']}")
    for m in summary["models"]:
        print(
            f"  {m['model']:15s} | Acc={m['test_accuracy']*100:5.2f}% | Top2={m['top2_accuracy']*100:5.2f}% "
            f"| ABO={m['abo_group_accuracy']*100:5.2f}% | Rh={m['rh_factor_accuracy']*100:5.2f}% "
            f"| F1={m['macro_f1']:.3f} | {m['inference_ms_per_sample']:.3f} ms/sample"
        )
