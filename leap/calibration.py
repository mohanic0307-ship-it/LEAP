from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Iterable

import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LABELS = ["support", "partial_support", "not_support"]
VIEWS = ["base", "legal", "engineering"]


@dataclass(frozen=True)
class CalibrationResult:
    weights: dict[str, float]
    threshold: float
    calibration_overall_accuracy: float
    selected_coverage: float
    selected_selective_accuracy: float
    selected_wilson_lcb: float


def label_columns(view: str) -> list[str]:
    return [f"{view}_{label}" for label in LABELS]


def ensure_probability_rows(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for view in VIEWS:
        cols = label_columns(view)
        values = out[cols].to_numpy(dtype=float)
        row_sum = values.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        out[cols] = values / row_sum
    return out


def simplex_grid(step: float = 0.01) -> Iterable[dict[str, float]]:
    ticks = int(round(1.0 / step))
    for i in range(ticks + 1):
        for j in range(ticks + 1 - i):
            k = ticks - i - j
            weights = {
                "base": i / ticks,
                "legal": j / ticks,
                "engineering": k / ticks,
            }
            yield weights


def stratified_folds(y: np.ndarray, n_splits: int = 5, seed: int = 2026) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    fold_indices = [[] for _ in range(n_splits)]
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        rng.shuffle(idx)
        for pos, row_idx in enumerate(idx):
            fold_indices[pos % n_splits].append(int(row_idx))
    return [np.array(sorted(fold), dtype=int) for fold in fold_indices]


def fuse_scores(df: pd.DataFrame, weights: dict[str, float]) -> np.ndarray:
    fused = np.zeros((len(df), len(LABELS)), dtype=float)
    for view, weight in weights.items():
        fused += float(weight) * df[label_columns(view)].to_numpy(dtype=float)
    row_sum = fused.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return fused / row_sum


def predict_from_scores(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.argmax(scores, axis=1)
    labels = np.array([LABELS[i] for i in idx], dtype=object)
    confidence = scores[np.arange(len(scores)), idx]
    return labels, confidence


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1_values = []
    for label in LABELS:
        tp = np.sum((y_true == label) & (y_pred == label))
        fp = np.sum((y_true != label) & (y_pred == label))
        fn = np.sum((y_true == label) & (y_pred != label))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
    return float(np.mean(f1_values))


def weighted_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    values = []
    weights = []
    for label in LABELS:
        support = np.sum(y_true == label)
        if support == 0:
            continue
        tp = np.sum((y_true == label) & (y_pred == label))
        fp = np.sum((y_true != label) & (y_pred == label))
        fn = np.sum((y_true == label) & (y_pred != label))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        values.append(f1)
        weights.append(support)
    return float(np.average(values, weights=weights)) if values else 0.0


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(np.mean(y_true == y_pred)) if len(y_true) else 0.0,
        "macro_f1": macro_f1(y_true, y_pred),
        "weighted_f1": weighted_f1(y_true, y_pred),
    }


def fit_simplex_cv_weights(
    tuning_df: pd.DataFrame,
    step: float = 0.01,
    n_splits: int = 5,
    seed: int = 2026,
) -> tuple[dict[str, float], pd.DataFrame]:
    tuning_df = ensure_probability_rows(tuning_df)
    y = tuning_df["y_true"].to_numpy(dtype=object)
    folds = stratified_folds(y, n_splits=n_splits, seed=seed)
    all_indices = np.arange(len(tuning_df))
    records = []
    best_record = None
    best_weights = None

    for weights in simplex_grid(step=step):
        fold_acc = []
        fold_macro = []
        for valid_idx in folds:
            train_idx = np.setdiff1d(all_indices, valid_idx)
            if len(train_idx) == 0 or len(valid_idx) == 0:
                continue
            valid_df = tuning_df.iloc[valid_idx]
            scores = fuse_scores(valid_df, weights)
            pred, _ = predict_from_scores(scores)
            metrics = evaluate_predictions(valid_df["y_true"].to_numpy(dtype=object), pred)
            fold_acc.append(metrics["accuracy"])
            fold_macro.append(metrics["macro_f1"])
        record = {
            **{f"weight_{k}": v for k, v in weights.items()},
            "cv_accuracy": float(np.mean(fold_acc)) if fold_acc else 0.0,
            "cv_macro_f1": float(np.mean(fold_macro)) if fold_macro else 0.0,
        }
        records.append(record)
        key = (record["cv_accuracy"], record["cv_macro_f1"], weights["base"])
        if best_record is None or key > best_record:
            best_record = key
            best_weights = weights

    assert best_weights is not None
    return best_weights, pd.DataFrame(records)


def wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float:
    if total <= 0:
        return 0.0
    phat = successes / total
    denom = 1 + z * z / total
    centre = phat + z * z / (2 * total)
    margin = z * math.sqrt((phat * (1 - phat) + z * z / (4 * total)) / total)
    return float((centre - margin) / denom)


def select_confidence_threshold(calib_df: pd.DataFrame, weights: dict[str, float]) -> tuple[dict, pd.DataFrame]:
    calib_df = ensure_probability_rows(calib_df)
    y_true = calib_df["y_true"].to_numpy(dtype=object)
    scores = fuse_scores(calib_df, weights)
    y_pred, confidence = predict_from_scores(scores)
    correct = y_true == y_pred
    overall_acc = float(np.mean(correct)) if len(correct) else 0.0

    candidates = sorted(np.unique(confidence))
    records = []
    selected = None
    for tau in candidates:
        accepted = confidence >= tau
        accepted_n = int(np.sum(accepted))
        correct_n = int(np.sum(correct & accepted))
        coverage = accepted_n / len(confidence) if len(confidence) else 0.0
        selective_acc = correct_n / accepted_n if accepted_n else 0.0
        lcb = wilson_lower_bound(correct_n, accepted_n)
        feasible = bool(accepted_n > 0 and lcb >= overall_acc)
        record = {
            "threshold": float(tau),
            "accepted_n": accepted_n,
            "correct_n": correct_n,
            "coverage": float(coverage),
            "selective_accuracy": float(selective_acc),
            "wilson_lcb_95": float(lcb),
            "calibration_overall_accuracy": overall_acc,
            "feasible": feasible,
        }
        records.append(record)
        key = (coverage, selective_acc, -float(tau))
        if feasible and (selected is None or key > selected[0]):
            selected = (key, record)

    if selected is None:
        # Conservative fallback: choose the candidate with the best Wilson LCB.
        selected_record = max(records, key=lambda r: (r["wilson_lcb_95"], r["selective_accuracy"], -r["threshold"]))
        selected_record = {**selected_record, "selection_warning": "no_candidate_met_wilson_constraint"}
    else:
        selected_record = selected[1]
        selected_record = {**selected_record, "selection_warning": ""}
    return selected_record, pd.DataFrame(records)


def apply_fusion_and_threshold(df: pd.DataFrame, weights: dict[str, float], threshold: float) -> pd.DataFrame:
    df = ensure_probability_rows(df)
    scores = fuse_scores(df, weights)
    pred, confidence = predict_from_scores(scores)
    out = df.copy()
    for i, label in enumerate(LABELS):
        out[f"fused_{label}"] = scores[:, i]
    out["pred_label"] = pred
    out["confidence"] = confidence
    out["triage_decision"] = np.where(confidence >= threshold, "preliminary_screening", "expert_review")
    out["correct"] = out["pred_label"] == out["y_true"]
    return out


def final_report(test_df: pd.DataFrame, threshold: float, weights: dict[str, float], calibration: dict) -> dict:
    y_true = test_df["y_true"].to_numpy(dtype=object)
    y_pred = test_df["pred_label"].to_numpy(dtype=object)
    metrics = evaluate_predictions(y_true, y_pred)
    accepted = test_df["triage_decision"] == "preliminary_screening"
    accepted_n = int(accepted.sum())
    correct_n = int((test_df["correct"] & accepted).sum())
    selective_accuracy = correct_n / accepted_n if accepted_n else 0.0
    report = {
        "version": "calibration_v1",
        "labels": LABELS,
        "views": VIEWS,
        "weights": weights,
        "threshold": float(threshold),
        "calibration": calibration,
        "test": {
            "n": int(len(test_df)),
            **metrics,
            "coverage": float(accepted.mean()) if len(test_df) else 0.0,
            "review_rate": float(1 - accepted.mean()) if len(test_df) else 0.0,
            "accepted_n": accepted_n,
            "accepted_correct_n": correct_n,
            "selective_accuracy": float(selective_accuracy),
            "selective_accuracy_wilson_lcb_95": wilson_lower_bound(correct_n, accepted_n),
        },
    }
    return report


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def plot_fusion_weights(weights: dict[str, float], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    colors = ["#2f80c2", "#86bde6", "#d9822b"]
    names = ["Base LoRA", "Legal View", "Engineering View"]
    values = [weights["base"], weights["legal"], weights["engineering"]]
    ax.barh(names, values, color=colors, edgecolor="none")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Simplex-constrained global weight")
    ax.set_title("LEAP fusion weights")
    for y, value in enumerate(values):
        ax.text(value + 0.015, y, f"{value:.3f}", va="center", fontsize=10)
    ax.grid(axis="x", color="#d8e4ee", linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_threshold_curve(candidates: pd.DataFrame, selected_threshold: float, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.plot(candidates["threshold"], candidates["coverage"], color="#2f80c2", label="Coverage", linewidth=2.2)
    ax.plot(candidates["threshold"], candidates["selective_accuracy"], color="#74aa89", label="Selective accuracy", linewidth=2.2)
    ax.plot(candidates["threshold"], candidates["wilson_lcb_95"], color="#d9822b", label="95% Wilson LCB", linewidth=2.2)
    ax.axvline(selected_threshold, color="#c94a3a", linestyle="--", linewidth=1.5, label=f"Selected tau={selected_threshold:.3f}")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Confidence threshold")
    ax.set_ylabel("Metric value")
    ax.set_title("Coverage, selective accuracy, and Wilson lower bound")
    ax.grid(color="#d8e4ee", linewidth=0.8)
    ax.legend(frameon=False, loc="best")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_confidence_distribution(test_df: pd.DataFrame, threshold: float, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    bins = np.linspace(0, 1, 18)
    correct = test_df[test_df["correct"]]["confidence"]
    incorrect = test_df[~test_df["correct"]]["confidence"]
    ax.hist(correct, bins=bins, color="#2f80c2", alpha=0.72, label="Correct")
    ax.hist(incorrect, bins=bins, color="#c94a3a", alpha=0.58, label="Incorrect")
    ax.axvline(threshold, color="#d9822b", linestyle="--", linewidth=1.8, label=f"tau={threshold:.3f}")
    ax.set_xlabel("Fused confidence")
    ax.set_ylabel("Number of cases")
    ax.set_title("Confidence distribution on the test set")
    ax.grid(axis="y", color="#d8e4ee", linewidth=0.8)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def run_full_calibration(input_csv: Path, output_dir: Path) -> CalibrationResult:
    df = pd.read_csv(input_csv)
    required_splits = {"weight_tuning", "calibration", "test"}
    observed_splits = set(df["split"].unique())
    missing = required_splits - observed_splits
    if missing:
        raise ValueError(f"Missing required splits: {sorted(missing)}")

    tuning_df = df[df["split"] == "weight_tuning"].reset_index(drop=True)
    calib_df = df[df["split"] == "calibration"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    weights, weight_candidates = fit_simplex_cv_weights(tuning_df)
    selected, threshold_candidates = select_confidence_threshold(calib_df, weights)
    threshold = float(selected["threshold"])
    test_predictions = apply_fusion_and_threshold(test_df, weights, threshold)
    report = final_report(test_predictions, threshold, weights, selected)

    write_json(output_dir / "best_weights.json", {
        "version": "calibration_v1",
        "method": "simplex_constrained_cross_validated_stacking",
        "source_split": "development/weight_tuning",
        "views": VIEWS,
        "labels": LABELS,
        "weights": weights,
    })
    write_json(output_dir / "selected_threshold.json", {
        "version": "calibration_v1",
        "method": "development_calibrated_confidence_triage",
        "source_split": "calibration",
        **selected,
    })
    threshold_candidates.to_csv(output_dir / "threshold_candidates.csv", index=False)
    weight_candidates.to_csv(output_dir / "weight_candidates.csv", index=False)
    test_predictions.to_csv(output_dir / "test_predictions_with_confidence.csv", index=False)
    write_json(output_dir / "final_test_report.json", report)
    plot_fusion_weights(weights, output_dir / "fusion_weights.png")
    plot_threshold_curve(threshold_candidates, threshold, output_dir / "coverage_selective_accuracy_lcb.png")
    plot_confidence_distribution(test_predictions, threshold, output_dir / "confidence_distribution.png")

    return CalibrationResult(
        weights=weights,
        threshold=threshold,
        calibration_overall_accuracy=float(selected["calibration_overall_accuracy"]),
        selected_coverage=float(selected["coverage"]),
        selected_selective_accuracy=float(selected["selective_accuracy"]),
        selected_wilson_lcb=float(selected["wilson_lcb_95"]),
    )

