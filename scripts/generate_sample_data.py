from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "sample"
LABELS = ["support", "partial_support", "not_support"]
VIEWS = ["base", "legal", "engineering"]


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / e.sum()


def make_scores(label_idx: int, view_bias: float, rng: np.random.Generator) -> np.ndarray:
    logits = rng.normal(0, 0.42, size=3)
    logits[label_idx] += view_bias
    if rng.random() < 0.16:
        logits[(label_idx + 1) % 3] += rng.uniform(0.4, 1.1)
    return softmax(logits)


def case_text(i: int, label: str) -> str:
    base = [
        "The contractor submitted extension-of-time materials based on design changes, late drawings, and site coordination delay.",
        "The file contains pre-decision facts, correspondence, meeting minutes, supervision records, and schedule impact descriptions.",
        "The dispute concerns whether the delay claim should be supported, partly supported, or rejected under the available evidence.",
    ]
    if label == "support":
        base.append("Notice was timely, documentary evidence was sufficient, and owner-related events affected the critical schedule path.")
    elif label == "partial_support":
        base.append("Entitlement is partly established, but notice compliance, causality, or schedule-impact evidence remains incomplete.")
    else:
        base.append("The claimant lacks clear notice, causality, and schedule-impact proof, and part of the delay appears contractor-related.")
    return f"Case {i}. " + " ".join(base)


def generate_predictions() -> pd.DataFrame:
    rng = np.random.default_rng(20260625)
    split_sizes = {"weight_tuning": 180, "calibration": 120, "test": 150}
    label_probs = np.array([0.28, 0.18, 0.54])
    rows = []
    case_counter = 1
    for split, n in split_sizes.items():
        for _ in range(n):
            label_idx = int(rng.choice(np.arange(3), p=label_probs))
            label = LABELS[label_idx]
            row = {
                "case_id": f"{split[:3].upper()}-{case_counter:04d}",
                "split": split,
                "true_label": label,
                "y_true": label,
                "case_facts": case_text(case_counter, label),
            }
            biases = {
                "base": 1.15,
                "legal": 1.05 if label != "partial_support" else 0.9,
                "engineering": 1.2 if label == "partial_support" else 0.95,
            }
            for view in VIEWS:
                scores = make_scores(label_idx, biases[view], rng)
                for lab, score in zip(LABELS, scores):
                    row[f"{view}_{lab}"] = float(score)
            rows.append(row)
            case_counter += 1
    return pd.DataFrame(rows)


def generate_evidence_repository() -> list[dict]:
    blocks = [
        {
            "case_id": "EV-001",
            "span_id": "entitlement-01",
            "role": "entitlement",
            "source_type": "pre_decision_fact",
            "text": "Owner-issued design changes and delayed drawing delivery are recorded as the claimed delay events.",
        },
        {
            "case_id": "EV-002",
            "span_id": "notice-01",
            "role": "notice",
            "source_type": "correspondence",
            "text": "The contractor submitted written notice and extension-of-time application after receiving the variation instruction.",
        },
        {
            "case_id": "EV-003",
            "span_id": "documentation-01",
            "role": "documentation",
            "source_type": "site_record",
            "text": "Meeting minutes, supervision records, and schedule updates are available to support the delay narrative.",
        },
        {
            "case_id": "EV-004",
            "span_id": "causality-01",
            "role": "causality",
            "source_type": "pre_decision_fact",
            "text": "The delay event is linked to the postponed completion milestone through the construction progress records.",
        },
        {
            "case_id": "EV-005",
            "span_id": "schedule-01",
            "role": "schedule_impact",
            "source_type": "schedule_record",
            "text": "Critical-path activities were affected, but the available progress plan does not fully quantify all delay days.",
        },
        {
            "case_id": "EV-006",
            "span_id": "responsibility-01",
            "role": "responsibility",
            "source_type": "pre_decision_fact",
            "text": "The record indicates mixed responsibility, including owner coordination problems and contractor site organization issues.",
        },
    ]
    return blocks


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pred_path = DATA_DIR / "sample_predictions.csv"
    evidence_path = DATA_DIR / "evidence_repository.json"
    update_log_path = DATA_DIR / "update_log.json"
    if not pred_path.exists():
        generate_predictions().to_csv(pred_path, index=False)
    if not evidence_path.exists():
        evidence_path.write_text(json.dumps(generate_evidence_repository(), indent=2), encoding="utf-8")
    if not update_log_path.exists():
        update_log = [
            {
                "version": "calibration_v1",
                "date": "2026-06-25",
                "event": "Initial sample calibration package generated.",
                "verified_cases_added": 0,
                "policy": "Only expert-confirmed or final-adjudicated labels enter the verified case pool.",
            }
        ]
        update_log_path.write_text(json.dumps(update_log, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
