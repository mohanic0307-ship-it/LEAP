from __future__ import annotations

from pathlib import Path
import json
import shutil
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "calibration_v1"
LABELS = {"support", "partial_support", "not_support"}
VIEWS = {"base", "legal", "engineering"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def load_json(path: Path) -> dict:
    require(path.exists(), f"missing file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def check_required_files() -> None:
    required = [
        "README.md",
        "requirements.txt",
        "run_app.ps1",
        "run_app.sh",
        "app.py",
        "leap/calibration.py",
        "leap/prediction.py",
        "docs/ALGORITHM_CONTRACT.md",
        "docs/PRACTICALITY_AUDIT.md",
        "docs/PROJECT_MANIFEST.md",
        "data/sample/sample_predictions.csv",
        "data/sample/evidence_repository.json",
        "outputs/calibration_v1/best_weights.json",
        "outputs/calibration_v1/weight_bootstrap.csv",
        "outputs/calibration_v1/split_manifest.csv",
        "outputs/calibration_v1/selected_threshold.json",
        "outputs/calibration_v1/threshold_candidates.csv",
        "outputs/calibration_v1/test_predictions_with_confidence.csv",
        "outputs/calibration_v1/final_test_report.json",
        "outputs/calibration_v1/fusion_weights.png",
        "outputs/calibration_v1/coverage_selective_accuracy_lcb.png",
        "outputs/calibration_v1/confidence_correct_incorrect_distribution.png",
        "outputs/calibration_v1/confidence_distribution.png",
        "static/screenshots/dashboard.png",
        "static/screenshots/prediction.png",
        "static/screenshots/evidence.png",
        "static/screenshots/calibration.png",
        "static/screenshots/repository.png",
    ]
    missing = [name for name in required if not (ROOT / name).exists()]
    require(not missing, f"missing required files: {missing}")


def check_sample_schema() -> None:
    df = pd.read_csv(ROOT / "data" / "sample" / "sample_predictions.csv")
    required_cols = {"case_id", "split", "true_label", "case_facts"}
    for view in VIEWS:
        for label in LABELS:
            required_cols.add(f"{view}_{label}")
    missing = sorted(required_cols - set(df.columns))
    require(not missing, f"sample_predictions.csv missing columns: {missing}")
    require({"weight_tuning", "calibration", "test"}.issubset(set(df["split"])), "sample data must contain weight_tuning/calibration/test splits")
    require(set(df["true_label"]).issubset(LABELS), "sample data has labels outside fixed label space")
    require(not df["case_id"].duplicated().any(), "case_id must not repeat across subsets")


def check_algorithm_artifacts() -> None:
    weights_payload = load_json(OUTPUT_DIR / "best_weights.json")
    weights = weights_payload["weights"]
    require(weights_payload["source_split"] == "development/weight_tuning", "weights must be estimated from development/weight_tuning")
    require(weights_payload["optimizer"] == "SLSQP", "weights must use SLSQP optimizer")
    require(weights_payload["objective"] == "class_balanced_negative_log_likelihood", "weights must use class-balanced NLL objective")
    require(set(weights) == VIEWS, "weights must contain base/legal/engineering only")
    require(all(value >= -1e-12 for value in weights.values()), "weights must be non-negative")
    require(abs(sum(weights.values()) - 1.0) < 1e-9, "weights must sum to one")
    require("weight_95ci" in weights_payload, "best_weights.json must include bootstrap confidence intervals")

    bootstrap = pd.read_csv(OUTPUT_DIR / "weight_bootstrap.csv")
    require(len(bootstrap) == 1000, "weight_bootstrap.csv must contain 1,000 bootstrap runs")
    require({"weight_base", "weight_legal", "weight_engineering"}.issubset(bootstrap.columns), "bootstrap weights incomplete")

    split_manifest = pd.read_csv(OUTPUT_DIR / "split_manifest.csv")
    require({"case_id", "split", "true_label"}.issubset(split_manifest.columns), "split_manifest.csv schema incomplete")
    require(not split_manifest["case_id"].duplicated().any(), "split_manifest case_id duplicated")

    threshold_payload = load_json(OUTPUT_DIR / "selected_threshold.json")
    require(threshold_payload["source_split"] == "calibration", "threshold must be selected from calibration split")
    required_threshold_keys = {
        "w_base",
        "w_legal",
        "w_engineering",
        "weight_95ci",
        "tau",
        "calibration_accuracy",
        "calibration_coverage",
        "calibration_selective_accuracy",
        "calibration_LCB95",
        "test_coverage",
        "test_selective_accuracy",
        "test_review_rate",
    }
    require(required_threshold_keys.issubset(threshold_payload), f"selected_threshold.json missing keys: {sorted(required_threshold_keys - set(threshold_payload))}")
    if threshold_payload["tau"] is not None:
        require(threshold_payload["wilson_lcb_95"] >= threshold_payload["calibration_overall_accuracy"], "selected threshold violates Wilson LCB constraint")

    candidates = pd.read_csv(OUTPUT_DIR / "threshold_candidates.csv")
    require({"threshold", "coverage", "selective_accuracy", "wilson_lcb_95", "feasible"}.issubset(candidates.columns), "threshold candidate table is incomplete")
    feasible = candidates[candidates["feasible"] == True]  # noqa: E712
    if len(feasible):
        require(threshold_payload["tau"] is not None, "a feasible operating threshold should be selected")
        selected_coverage = threshold_payload["coverage"]
        require(abs(selected_coverage - feasible["coverage"].max()) < 1e-12, "selected threshold must maximize feasible coverage")
    else:
        require(threshold_payload["selection_warning"] == "no statistically feasible threshold", "no-feasible-threshold condition must be explicit")

    test_predictions = pd.read_csv(OUTPUT_DIR / "test_predictions_with_confidence.csv")
    require(set(test_predictions["triage_decision"]).issubset({"preliminary_screening", "expert_review", "no_operating_threshold"}), "invalid triage decision in test predictions")
    require(set(test_predictions["pred_label"]).issubset(LABELS), "invalid predicted label in test predictions")
    require("split" in test_predictions.columns and set(test_predictions["split"]) == {"test"}, "test prediction file must contain only test split rows")

    report = load_json(OUTPUT_DIR / "final_test_report.json")
    require(report["weights"] == weights, "final report weights must match best_weights.json")
    require(abs((report["threshold"] or 0) - (threshold_payload["tau"] or 0)) < 1e-12, "final report threshold must match selected_threshold.json")
    controls = report.get("method_controls", {}).get("test_set_exclusion_assertion", {})
    require("test set not used" in controls.get("weights_estimation", ""), "report must assert test exclusion from weight estimation")
    require("test set not used" in controls.get("threshold_selection", ""), "report must assert test exclusion from threshold selection")
    require("paper_result_summary" in report and "LEAP estimated" in report["paper_result_summary"], "report must include paper-ready English summary")


def check_api() -> None:
    sys.path.insert(0, str(ROOT))
    from app import app  # pylint: disable=import-outside-toplevel

    client = app.test_client()
    state = client.get("/api/state")
    require(state.status_code == 200, "/api/state failed")
    payload = state.get_json()
    require("weights" in payload and "threshold" in payload and "report" in payload, "/api/state payload incomplete")

    pred = client.post(
        "/api/predict",
        json={
            "case_facts": (
                "Owner late drawings and design changes caused schedule delay. "
                "Notice and meeting minutes were submitted, but delay days are partly quantified and responsibility is mixed."
            )
        },
    )
    require(pred.status_code == 200, "/api/predict failed")
    result = pred.get_json()
    require(set(result["views"]) == VIEWS, "prediction must return exactly three views")
    require(set(result["label_scores"]) == LABELS, "prediction must return three label scores")
    require(result["triage_decision"] in {"preliminary_screening", "expert_review"}, "invalid prediction triage")
    require(len(result["evidence_blocks"]) > 0, "prediction must return TF-IDF evidence blocks")


def check_cleanliness() -> None:
    for cache_dir in ROOT.rglob("__pycache__"):
        shutil.rmtree(cache_dir, ignore_errors=True)
    pycache = list(ROOT.rglob("__pycache__"))
    require(not pycache, f"__pycache__ directories should be removed before release: {pycache}")
    uploads = [p for p in (ROOT / "data" / "uploads").glob("*") if p.name != ".gitkeep"]
    require(not uploads, f"data/uploads should not contain runtime uploads: {uploads}")


def main() -> None:
    check_required_files()
    check_sample_schema()
    check_algorithm_artifacts()
    check_api()
    check_cleanliness()
    print("LEAP_PROJECT_VALIDATION_OK")


if __name__ == "__main__":
    main()
