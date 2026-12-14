"""Emergency triage decision support & safety-gated biometric evaluation.

Explores how rapid, non-invasive fingerprint-based blood group prediction can
assist emergency triage and pre-hospital screening while guarding against
critical transfusion mismatches via confidence gating and O-negative fallback.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.fingerprint_generator import BLOOD_GROUPS


# Medically compatible RBC donors for a recipient of each blood group
COMPATIBLE_RBC_DONORS: Dict[str, List[str]] = {
    "O-": ["O-"],
    "O+": ["O-", "O+"],
    "A-": ["O-", "A-"],
    "A+": ["O-", "O+", "A-", "A+"],
    "B-": ["O-", "B-"],
    "B+": ["O-", "O+", "B-", "B+"],
    "AB-": ["O-", "A-", "B-", "AB-"],
    "AB+": ["O-", "O+", "A-", "A+", "B-", "B+", "AB-", "AB+"],
}


def is_rbc_transfusion_compatible(donor: str, recipient: str) -> bool:
    """Return True if donor RBCs are safe for recipient."""
    return donor in COMPATIBLE_RBC_DONORS[recipient]


def assess_triage_sample(
    probs: Dict[str, float],
    high_conf_threshold: float = 0.65,
    borderline_threshold: float = 0.35,
) -> Dict[str, Any]:
    """Produce an emergency triage recommendation from class probabilities."""
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top1_group, top1_prob = ranked[0]
    top2_group, top2_prob = ranked[1]

    if top1_prob >= high_conf_threshold:
        tier = "HIGH_CONFIDENCE_RAPID_TRIAGE"
        recommended_rbc = COMPATIBLE_RBC_DONORS[top1_group]
        action = (
            f"Rapid pre-screen indicates {top1_group} ({top1_prob*100:.1f}% confidence). "
            "Proceed with rapid triage routing; confirm via bedside agglutination before non-emergent transfusion."
        )
    elif top1_prob >= borderline_threshold:
        tier = "MODERATE_CONFIDENCE_VERIFY_SEROLOGY"
        # Safe intersection of compatible donors for top-2 candidates
        recommended_rbc = [
            d for d in COMPATIBLE_RBC_DONORS[top1_group] if d in COMPATIBLE_RBC_DONORS[top2_group]
        ]
        action = (
            f"Borderline biometric signal ({top1_group}: {top1_prob*100:.1f}%, {top2_group}: {top2_prob*100:.1f}%). "
            f"Perform rapid card serology; interim safe RBC intersection: {recommended_rbc}."
        )
    else:
        tier = "LOW_CONFIDENCE_FALLBACK_O_NEG"
        recommended_rbc = ["O-"]
        action = (
            f"Low biometric confidence ({top1_prob*100:.1f}%). "
            "Default to universal O-negative RBC protocol pending laboratory crossmatch."
        )

    return {
        "predicted_blood_group": top1_group,
        "confidence": round(float(top1_prob), 4),
        "top3_candidates": [(g, round(float(p), 4)) for g, p in ranked[:3]],
        "triage_tier": tier,
        "safe_interim_rbc_donors": recommended_rbc,
        "recommendation": action,
    }


def evaluate_emergency_triage(project_root: str | Path) -> Dict[str, Any]:
    """Analyze confidence-gated triage accuracy, coverage, and mismatch risk on test set."""
    root = Path(project_root)
    reports_dir = root / "reports"
    df = pd.read_csv(reports_dir / "test_predictions.csv")

    prob_cols = [f"prob_{bg}" for bg in BLOOD_GROUPS]
    probs_mat = df[prob_cols].values
    max_probs = probs_mat.max(axis=1)
    pred_idx = probs_mat.argmax(axis=1)
    y_pred = np.array([BLOOD_GROUPS[i] for i in pred_idx])
    y_true = df["blood_group"].values

    thresholds = [0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80]
    sweep: List[Dict[str, Any]] = []

    for tau in thresholds:
        accepted = max_probs >= tau
        n_acc = int(accepted.sum())
        coverage = n_acc / len(df)
        if n_acc > 0:
            gated_acc = float((y_pred[accepted] == y_true[accepted]).mean())
            # Transfusion mismatch if we transfused predicted type into true recipient
            incompatible = sum(
                not is_rbc_transfusion_compatible(donor=y_pred[i], recipient=y_true[i])
                for i in np.where(accepted)[0]
            )
            mismatch_rate_within_gated = incompatible / n_acc
            overall_mismatch_rate = incompatible / len(df)
        else:
            gated_acc = 0.0
            mismatch_rate_within_gated = 0.0
            overall_mismatch_rate = 0.0

        sweep.append(
            {
                "confidence_threshold": tau,
                "rapid_triage_coverage": round(float(coverage), 4),
                "gated_accuracy": round(float(gated_acc), 4),
                "gated_mismatch_rate": round(float(mismatch_rate_within_gated), 4),
                "overall_protocol_mismatch_rate": round(float(overall_mismatch_rate), 4),
                "fallback_to_serology_or_oneg_rate": round(float(1.0 - coverage), 4),
            }
        )

    # Plot triage tradeoff curve
    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    taus = [s["confidence_threshold"] for s in sweep]
    covs = [s["rapid_triage_coverage"] * 100 for s in sweep]
    accs = [s["gated_accuracy"] * 100 for s in sweep]
    mismatches = [s["overall_protocol_mismatch_rate"] * 100 for s in sweep]

    ax1.plot(taus, accs, "o-", color="#1f4e78", lw=2.2, label="Gated Diagnostic Accuracy (%)")
    ax1.plot(taus, covs, "s--", color="#2a9d8f", lw=2.0, label="Rapid Biometric Triage Coverage (%)")
    ax1.plot(taus, mismatches, "^:", color="#d62828", lw=2.2, label="Overall Protocol Mismatch Risk (%)")
    ax1.axvline(0.65, color="#6c757d", linestyle="-.", alpha=0.7, label="Recommended Triage Gate (0.65)")

    ax1.set_title("Emergency Triage Confidence-Gated Protocol: Accuracy vs. Mismatch Risk", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Minimum Biometric Confidence Threshold")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(0, 105)
    ax1.grid(alpha=0.3)
    ax1.legend(loc="center left", fontsize=9)

    plt.tight_layout()
    plt.savefig(reports_dir / "emergency_triage_tradeoff.png", dpi=160)
    plt.close(fig)

    out = {
        "test_samples": int(len(df)),
        "recommended_threshold": 0.65,
        "threshold_sweep": sweep,
    }
    with open(reports_dir / "emergency_triage_analysis.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    res = evaluate_emergency_triage(project_root)
    print("Emergency Triage Confidence Sweep:")
    for row in res["threshold_sweep"]:
        print(
            f"  tau={row['confidence_threshold']:.2f} | Coverage={row['rapid_triage_coverage']*100:5.1f}% "
            f"| Gated Acc={row['gated_accuracy']*100:5.1f}% | Overall Mismatch Risk={row['overall_protocol_mismatch_rate']*100:4.1f}%"
        )
