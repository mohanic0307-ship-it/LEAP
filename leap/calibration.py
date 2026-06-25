from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, train_test_split


LABELS = ["support", "partial_support", "not_support"]
VIEWS = ["base", "legal", "engineering"]
WILSON_Z = 1.959963984540054
EPSILON = 1e-12
RANDOM_STATE = 42


@dataclass(frozen=True)
class CalibrationResult:
    weights: dict[str, float]
    threshold: float | None
    calibration_overall_accuracy: float
    selected_coverage: float
    selected_selective_accuracy: float
    selected_wilson_lcb: float
    feasible_threshold: bool


def label_columns(view: str) -> list[str]:
    return [f"{view}_{label}" for label in LABELS]


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "true_label" not in out.columns and "y_true" in out.columns:
        out["true_label"] = out["y_true"]
    if "y_true" not in out.columns and "true_label" in out.columns:
        out["y_true"] = out["true_label"]
    required = {"case_id", "split", "true_label"}
    for view in VIEWS:
        required.update(label_columns(view))
    missing = sorted(required - set(out.columns))
    if missing:
        raise ValueError(f"prediction file missing required columns: {missing}")
    invalid = set(out["true_label"].astype(str)) - set(LABELS)
    if invalid:
        raise ValueError(f"labels outside fixed label space: {sorted(invalid)}")
    return out


def row_softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values, axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum(axis=1, keepdims=True)


def normalize_score_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = df.copy()
    actions: dict[str, Any] = {"method": "row_wise_softmax_if_invalid", "views": {}}
    for view in VIEWS:
        cols = label_columns(view)
        values = out[cols].to_numpy(dtype=float)
        row_sums = values.sum(axis=1)
        has_negative = bool(np.any(values < 0))
        row_sum_invalid = bool(np.any(~np.isclose(row_sums, 1.0, atol=1e-6)))
        softmax_applied = has_negative or row_sum_invalid
        if softmax_applied:
            out[cols] = row_softmax(values)
        actions["views"][view] = {
            "softmax_applied": softmax_applied,
            "has_negative": has_negative,
            "max_abs_row_sum_error_before": float(np.max(np.abs(row_sums - 1.0))) if len(row_sums) else 0.0,
        }
    return out, actions


def prepare_splits(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    out = standardize_columns(df)
    if out["case_id"].duplicated().any():
        dupes = out.loc[out["case_id"].duplicated(), "case_id"].head(10).tolist()
        raise ValueError(f"case_id must not repeat across subsets; examples: {dupes}")

    splits = set(out["split"].astype(str))
    if {"weight_tuning", "calibration", "test"}.issubset(splits):
        prepared = out.copy()
        source = "existing_weight_tuning_calibration_test_split"
    elif "development" in splits and "test" in splits:
        dev = out[out["split"] == "development"].copy()
        rest = out[out["split"] != "development"].copy()
        train_idx, cal_idx = train_test_split(
            dev.index,
            test_size=0.30,
            random_state=RANDOM_STATE,
            stratify=dev["true_label"],
        )
        out.loc[train_idx, "split"] = "weight_tuning"
        out.loc[cal_idx, "split"] = "calibration"
        prepared = out
        source = "stratified_development_split_70_30_random_state_42"
    else:
        raise ValueError("Input must contain either weight_tuning/calibration/test or development/test splits")

    manifest = prepared[["case_id", "split", "true_label"]].copy()
    manifest["split_source"] = source
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output_dir / "split_manifest.csv", index=False)
    return prepared


def y_indices(labels: pd.Series | np.ndarray) -> np.ndarray:
    label_to_idx = {label: idx for idx, label in enumerate(LABELS)}
    return np.array([label_to_idx[str(label)] for label in labels], dtype=int)


def view_tensor(df: pd.DataFrame) -> np.ndarray:
    return np.stack([df[label_columns(view)].to_numpy(dtype=float) for view in VIEWS], axis=0)


def class_weights(y_idx: np.ndarray) -> np.ndarray:
    counts = np.bincount(y_idx, minlength=len(LABELS)).astype(float)
    if np.any(counts == 0):
        raise ValueError("all labels must appear in the weight_tuning subset")
    weights = len(y_idx) / (len(LABELS) * counts)
    return weights / np.mean(weights)


def class_balanced_nll(weights: np.ndarray, tensor: np.ndarray, y_idx: np.ndarray, cls_weights: np.ndarray) -> float:
    fused_true = np.zeros(len(y_idx), dtype=float)
    for view_idx, weight in enumerate(weights):
        fused_true += float(weight) * tensor[view_idx, np.arange(len(y_idx)), y_idx]
    sample_weights = cls_weights[y_idx]
    return float(-np.mean(sample_weights * np.log(EPSILON + fused_true)))


def optimize_simplex_weights(df: pd.DataFrame, starts: list[np.ndarray] | None = None) -> tuple[dict[str, float], dict[str, Any]]:
    y_idx = y_indices(df["true_label"].to_numpy(dtype=object))
    tensor = view_tensor(df)
    cls_weights = class_weights(y_idx)
    if starts is None:
        starts = [
            np.array([1 / 3, 1 / 3, 1 / 3], dtype=float),
            np.array([0.80, 0.10, 0.10], dtype=float),
            np.array([0.10, 0.80, 0.10], dtype=float),
            np.array([0.10, 0.10, 0.80], dtype=float),
            np.array([0.60, 0.25, 0.15], dtype=float),
            np.array([0.25, 0.60, 0.15], dtype=float),
            np.array([0.25, 0.15, 0.60], dtype=float),
        ]

    bounds = [(0.0, 1.0)] * len(VIEWS)
    constraints = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},)
    runs = []
    for start in starts:
        result = minimize(
            class_balanced_nll,
            start,
            args=(tensor, y_idx, cls_weights),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 1000},
        )
        if not result.success:
            raise RuntimeError(f"SLSQP failed: {result.message}")
        w = np.maximum(result.x, 0.0)
        w = w / w.sum()
        runs.append({
            "start": start.tolist(),
            "weights": w.tolist(),
            "objective": class_balanced_nll(w, tensor, y_idx, cls_weights),
        })

    best = min(runs, key=lambda item: item["objective"])
    best_weights_array = np.array(best["weights"], dtype=float)
    all_weights = np.array([item["weights"] for item in runs], dtype=float)
    max_abs_diff = float(np.max(np.abs(all_weights - best_weights_array)))
    weights = {view: float(value) for view, value in zip(VIEWS, best_weights_array)}
    diagnostics = {
        "optimizer": "scipy.optimize.minimize(method='SLSQP')",
        "objective": "class_balanced_negative_log_likelihood",
        "epsilon": EPSILON,
        "initialization_runs": runs,
        "max_abs_weight_difference_across_initializations": max_abs_diff,
        "stable_across_initializations": bool(max_abs_diff < 1e-5),
        "class_weights": {label: float(value) for label, value in zip(LABELS, class_weights(y_idx))},
        "objective_value": float(best["objective"]),
    }
    return weights, diagnostics


def fit_simplex_cv_weights(tuning_df: pd.DataFrame, n_splits: int = 5, seed: int = RANDOM_STATE) -> tuple[dict[str, float], pd.DataFrame, dict[str, Any]]:
    y = tuning_df["true_label"].to_numpy(dtype=object)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_records = []
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(tuning_df, y), start=1):
        train_df = tuning_df.iloc[train_idx].reset_index(drop=True)
        valid_df = tuning_df.iloc[valid_idx].reset_index(drop=True)
        weights, diagnostics = optimize_simplex_weights(train_df)
        valid_scored = apply_fusion_and_threshold(valid_df, weights, threshold=0.0)
        metrics = classification_metrics(valid_scored["true_label"].to_numpy(dtype=object), valid_scored["pred_label"].to_numpy(dtype=object))
        fold_records.append({
            "fold": fold,
            **{f"weight_{view}": weights[view] for view in VIEWS},
            "objective_value": diagnostics["objective_value"],
            "validation_accuracy": metrics["accuracy"],
            "validation_macro_f1": metrics["macro_f1"],
        })
    final_weights, final_diagnostics = optimize_simplex_weights(tuning_df.reset_index(drop=True))
    final_diagnostics["cv_n_splits"] = n_splits
    final_diagnostics["cv_random_state"] = seed
    return final_weights, pd.DataFrame(fold_records), final_diagnostics


def bootstrap_weights(tuning_df: pd.DataFrame, n_bootstrap: int = 1000, seed: int = RANDOM_STATE) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    rng = np.random.default_rng(seed)
    records = []
    n = len(tuning_df)
    for b in range(n_bootstrap):
        # Resample within each class so every bootstrap sample preserves label support.
        pieces = []
        for label in LABELS:
            label_df = tuning_df[tuning_df["true_label"] == label]
            idx = rng.choice(label_df.index.to_numpy(), size=len(label_df), replace=True)
            pieces.append(tuning_df.loc[idx])
        sample = pd.concat(pieces, ignore_index=True).sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000)))
        weights, diagnostics = optimize_simplex_weights(sample.reset_index(drop=True), starts=[np.array([1 / 3, 1 / 3, 1 / 3], dtype=float)])
        records.append({
            "bootstrap_id": b + 1,
            **{f"weight_{view}": weights[view] for view in VIEWS},
            "objective_value": diagnostics["objective_value"],
        })
    boot = pd.DataFrame(records)
    ci = {}
    for view in VIEWS:
        col = f"weight_{view}"
        ci[view] = {
            "median": float(boot[col].median()),
            "ci95_low": float(boot[col].quantile(0.025)),
            "ci95_high": float(boot[col].quantile(0.975)),
        }
    return boot, ci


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


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    accuracy = float(np.mean(y_true == y_pred)) if len(y_true) else 0.0
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABELS,
        zero_division=0,
    )
    per_class = {
        label: {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1": float(f1[idx]),
            "support": int(support[idx]),
        }
        for idx, label in enumerate(LABELS)
    }
    macro_f1 = float(np.mean(f1)) if len(f1) else 0.0
    weighted_f1 = float(np.average(f1, weights=support)) if support.sum() else 0.0
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
    }


def wilson_lower_bound(successes: int, total: int, z: float = WILSON_Z) -> float:
    if total <= 0:
        return 0.0
    phat = successes / total
    denom = 1 + z * z / total
    centre = phat + z * z / (2 * total)
    margin = z * math.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total))
    return float((centre - margin) / denom)


def select_confidence_threshold(calib_df: pd.DataFrame, weights: dict[str, float]) -> tuple[dict[str, Any], pd.DataFrame]:
    y_true = calib_df["true_label"].to_numpy(dtype=object)
    scores = fuse_scores(calib_df, weights)
    y_pred, confidence = predict_from_scores(scores)
    correct = y_true == y_pred
    overall_acc = float(np.mean(correct)) if len(correct) else 0.0

    records = []
    for tau in sorted(np.unique(confidence)):
        accepted = confidence >= tau
        accepted_n = int(np.sum(accepted))
        correct_n = int(np.sum(correct & accepted))
        coverage = accepted_n / len(confidence) if len(confidence) else 0.0
        selective_acc = correct_n / accepted_n if accepted_n else 0.0
        lcb = wilson_lower_bound(correct_n, accepted_n)
        feasible = bool(accepted_n > 0 and lcb >= overall_acc)
        records.append({
            "threshold": float(tau),
            "accepted_n": accepted_n,
            "correct_n": correct_n,
            "coverage": float(coverage),
            "selective_accuracy": float(selective_acc),
            "wilson_lcb_95": float(lcb),
            "lcb_minus_calibration_accuracy": float(lcb - overall_acc),
            "calibration_overall_accuracy": overall_acc,
            "feasible": feasible,
        })

    candidates = pd.DataFrame(records)
    feasible = candidates[candidates["feasible"] == True]  # noqa: E712
    if len(feasible):
        selected = feasible.sort_values(
            by=["coverage", "wilson_lcb_95", "selective_accuracy", "threshold"],
            ascending=[False, False, False, True],
        ).iloc[0].to_dict()
        selected["selection_warning"] = ""
        selected["operating_threshold_is_feasible"] = True
    else:
        selected = candidates.sort_values(
            by=["lcb_minus_calibration_accuracy", "wilson_lcb_95", "selective_accuracy", "threshold"],
            ascending=[False, False, False, True],
        ).iloc[0].to_dict()
        selected["selection_warning"] = "no statistically feasible threshold"
        selected["operating_threshold_is_feasible"] = False
    return selected, candidates


def apply_fusion_and_threshold(df: pd.DataFrame, weights: dict[str, float], threshold: float | None) -> pd.DataFrame:
    scores = fuse_scores(df, weights)
    pred, confidence = predict_from_scores(scores)
    out = df.copy()
    for i, label in enumerate(LABELS):
        out[f"fused_{label}"] = scores[:, i]
    out["pred_label"] = pred
    out["predicted_label"] = pred
    out["confidence"] = confidence
    if threshold is None:
        out["triage_decision"] = "no_operating_threshold"
    else:
        out["triage_decision"] = np.where(confidence >= threshold, "preliminary_screening", "expert_review")
    out["correct"] = out["pred_label"] == out["true_label"]
    return out


def test_triage_metrics(test_df: pd.DataFrame) -> dict[str, Any]:
    accepted = test_df["triage_decision"] == "preliminary_screening"
    accepted_n = int(accepted.sum())
    reviewed_n = int((~accepted).sum())
    correct_n = int((test_df["correct"] & accepted).sum())
    selective_accuracy = correct_n / accepted_n if accepted_n else 0.0
    return {
        "coverage": float(accepted.mean()) if len(test_df) else 0.0,
        "selective_accuracy": float(selective_accuracy),
        "review_rate": float((~accepted).mean()) if len(test_df) else 0.0,
        "accepted_n": accepted_n,
        "reviewed_n": reviewed_n,
        "accepted_correct_n": correct_n,
        "selective_accuracy_wilson_lcb_95": wilson_lower_bound(correct_n, accepted_n),
    }


def final_report(test_df: pd.DataFrame, threshold: float | None, weights: dict[str, float], calibration: dict[str, Any], diagnostics: dict[str, Any]) -> dict[str, Any]:
    y_true = test_df["true_label"].to_numpy(dtype=object)
    y_pred = test_df["pred_label"].to_numpy(dtype=object)
    metrics = classification_metrics(y_true, y_pred)
    return {
        "version": "calibration_v1",
        "labels": LABELS,
        "views": VIEWS,
        "weights": weights,
        "threshold": None if threshold is None else float(threshold),
        "method_controls": diagnostics,
        "calibration": calibration,
        "test": {
            "n": int(len(test_df)),
            **metrics,
            **test_triage_metrics(test_df),
        },
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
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


def plot_threshold_curve(candidates: pd.DataFrame, selected_threshold: float | None, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.plot(candidates["threshold"], candidates["coverage"], color="#2f80c2", label="Coverage", linewidth=2.2)
    ax.plot(candidates["threshold"], candidates["selective_accuracy"], color="#74aa89", label="Selective accuracy", linewidth=2.2)
    ax.plot(candidates["threshold"], candidates["wilson_lcb_95"], color="#d9822b", label="95% Wilson LCB", linewidth=2.2)
    if selected_threshold is not None:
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


def plot_confidence_distribution(test_df: pd.DataFrame, threshold: float | None, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    bins = np.linspace(0, 1, 18)
    correct = test_df[test_df["correct"]]["confidence"]
    incorrect = test_df[~test_df["correct"]]["confidence"]
    ax.hist(correct, bins=bins, color="#2f80c2", alpha=0.72, label="Correct")
    ax.hist(incorrect, bins=bins, color="#c94a3a", alpha=0.58, label="Incorrect")
    if threshold is not None:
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


def assert_no_evidence_leakage(df: pd.DataFrame, evidence_repository_path: Path | None) -> dict[str, Any]:
    if evidence_repository_path is None or not evidence_repository_path.exists():
        return {"checked": False, "reason": "evidence repository not provided"}
    evidence = json.loads(evidence_repository_path.read_text(encoding="utf-8-sig"))
    evidence_case_ids = {str(item.get("case_id")) for item in evidence if item.get("case_id") is not None}
    eval_case_ids = set(df[df["split"].isin(["calibration", "test"])] ["case_id"].astype(str))
    leakage = sorted(eval_case_ids & evidence_case_ids)
    if leakage:
        raise ValueError(f"calibration/test case_id leakage into evidence repository: {leakage[:10]}")
    return {"checked": True, "leakage_count": 0}


def english_summary(report: dict[str, Any]) -> str:
    weights = report["weights"]
    cal = report["calibration"]
    test = report["test"]
    tau = report["threshold"]
    return (
        "Using prediction-level outputs without retraining LoRA, LEAP estimated global simplex-constrained "
        f"fusion weights of base={weights['base']:.4f}, legal={weights['legal']:.4f}, and engineering={weights['engineering']:.4f}. "
        f"The development-calibrated confidence-triage threshold was tau={tau:.4f}. "
        f"On the calibration subset, overall accuracy was {cal['calibration_overall_accuracy']:.4f}, "
        f"selected coverage was {cal['coverage']:.4f}, selective accuracy was {cal['selective_accuracy']:.4f}, "
        f"and the 95% Wilson lower confidence bound was {cal['wilson_lcb_95']:.4f}. "
        f"On the held-out test set, accuracy was {test['accuracy']:.4f}, macro-F1 was {test['macro_f1']:.4f}, "
        f"weighted-F1 was {test['weighted_f1']:.4f}, triage coverage was {test['coverage']:.4f}, "
        f"selective accuracy was {test['selective_accuracy']:.4f}, and the expert-review rate was {test['review_rate']:.4f}."
    )


def run_full_calibration(input_csv: Path, output_dir: Path, evidence_repository_path: Path | None = None) -> CalibrationResult:
    raw_df = pd.read_csv(input_csv)
    prepared = prepare_splits(raw_df, output_dir)
    normalized, normalization_actions = normalize_score_columns(prepared)
    evidence_check = assert_no_evidence_leakage(normalized, evidence_repository_path)

    tuning_df = normalized[normalized["split"] == "weight_tuning"].reset_index(drop=True)
    calib_df = normalized[normalized["split"] == "calibration"].reset_index(drop=True)
    test_df = normalized[normalized["split"] == "test"].reset_index(drop=True)
    if len(tuning_df) == 0 or len(calib_df) == 0 or len(test_df) == 0:
        raise ValueError("weight_tuning, calibration, and test splits must be non-empty")

    output_dir.mkdir(parents=True, exist_ok=True)
    weights, cv_records, weight_diagnostics = fit_simplex_cv_weights(tuning_df)
    bootstrap, weight_ci = bootstrap_weights(tuning_df, n_bootstrap=1000, seed=RANDOM_STATE)
    selected, threshold_candidates = select_confidence_threshold(calib_df, weights)
    threshold = float(selected["threshold"]) if selected.get("operating_threshold_is_feasible", False) else None
    test_predictions = apply_fusion_and_threshold(test_df, weights, threshold)

    diagnostics = {
        "test_set_exclusion_assertion": {
            "weights_estimation": "test set not used; source split is weight_tuning only",
            "threshold_selection": "test set not used; source split is calibration only",
            "score_normalization_parameter_selection": "row-wise deterministic normalization only; no fitted parameters from test set",
        },
        "normalization_actions": normalization_actions,
        "weight_diagnostics": weight_diagnostics,
        "evidence_leakage_check": evidence_check,
    }
    report = final_report(test_predictions, threshold, weights, selected, diagnostics)
    report["paper_result_summary"] = english_summary(report) if threshold is not None else "No statistically feasible operating threshold was found; test triage metrics are sensitivity-only."

    write_json(output_dir / "best_weights.json", {
        "version": "calibration_v1",
        "method": "simplex_constrained_cross_validated_stacking",
        "optimizer": "SLSQP",
        "objective": "class_balanced_negative_log_likelihood",
        "source_split": "development/weight_tuning",
        "views": VIEWS,
        "labels": LABELS,
        "weights": weights,
        "weight_95ci": weight_ci,
        "diagnostics": weight_diagnostics,
    })
    threshold_payload = {
        "version": "calibration_v1",
        "method": "development_calibrated_confidence_triage",
        "source_split": "calibration",
        "w_base": weights["base"],
        "w_legal": weights["legal"],
        "w_engineering": weights["engineering"],
        "weight_95ci": weight_ci,
        "tau": threshold,
        "threshold": threshold,
        "calibration_accuracy": selected["calibration_overall_accuracy"],
        "calibration_coverage": selected["coverage"],
        "calibration_selective_accuracy": selected["selective_accuracy"],
        "calibration_LCB95": selected["wilson_lcb_95"],
        "test_coverage": report["test"]["coverage"],
        "test_selective_accuracy": report["test"]["selective_accuracy"],
        "test_review_rate": report["test"]["review_rate"],
        **selected,
    }
    write_json(output_dir / "selected_threshold.json", threshold_payload)
    cv_records.to_csv(output_dir / "weight_cv_folds.csv", index=False)
    bootstrap.to_csv(output_dir / "weight_bootstrap.csv", index=False)
    threshold_candidates.to_csv(output_dir / "threshold_candidates.csv", index=False)
    test_predictions.to_csv(output_dir / "test_predictions_with_confidence.csv", index=False)
    write_json(output_dir / "final_test_report.json", report)
    plot_fusion_weights(weights, output_dir / "fusion_weights.png")
    plot_threshold_curve(threshold_candidates, threshold, output_dir / "coverage_selective_accuracy_lcb.png")
    plot_confidence_distribution(test_predictions, threshold, output_dir / "confidence_correct_incorrect_distribution.png")
    plot_confidence_distribution(test_predictions, threshold, output_dir / "confidence_distribution.png")

    print(report["paper_result_summary"])
    return CalibrationResult(
        weights=weights,
        threshold=threshold,
        calibration_overall_accuracy=float(selected["calibration_overall_accuracy"]),
        selected_coverage=float(selected["coverage"]),
        selected_selective_accuracy=float(selected["selective_accuracy"]),
        selected_wilson_lcb=float(selected["wilson_lcb_95"]),
        feasible_threshold=bool(selected.get("operating_threshold_is_feasible", False)),
    )
