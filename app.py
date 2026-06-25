from __future__ import annotations

from pathlib import Path
import json
import shutil
from datetime import datetime

from flask import Flask, jsonify, render_template, request, send_from_directory
import pandas as pd

from leap.calibration import run_full_calibration
from leap.prediction import fuse_prediction, load_json


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs" / "calibration_v1"
DATA_DIR = ROOT / "data" / "sample"
UPLOAD_DIR = ROOT / "data" / "uploads"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024


def ensure_artifacts() -> None:
    if not (DATA_DIR / "sample_predictions.csv").exists():
        import subprocess
        subprocess.run(["python", str(ROOT / "scripts" / "generate_sample_data.py")], check=True)
    if not (OUTPUT_DIR / "final_test_report.json").exists():
        run_full_calibration(DATA_DIR / "sample_predictions.csv", OUTPUT_DIR)


def current_state() -> dict:
    ensure_artifacts()
    weights_payload = load_json(OUTPUT_DIR / "best_weights.json", {})
    threshold_payload = load_json(OUTPUT_DIR / "selected_threshold.json", {})
    report = load_json(OUTPUT_DIR / "final_test_report.json", {})
    update_log = load_json(DATA_DIR / "update_log.json", [])
    raw_threshold = threshold_payload.get("threshold", threshold_payload.get("tau", 0.65))
    threshold = 0.65 if raw_threshold is None else float(raw_threshold)
    return {
        "weights": weights_payload.get("weights", {"base": 0.33, "legal": 0.34, "engineering": 0.33}),
        "threshold": threshold,
        "weights_payload": weights_payload,
        "threshold_payload": threshold_payload,
        "report": report,
        "update_log": update_log,
        "version": report.get("version", "calibration_v1"),
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/outputs/<path:filename>")
def outputs(filename: str):
    ensure_artifacts()
    return send_from_directory(OUTPUT_DIR, filename)


@app.route("/api/state")
def api_state():
    state = current_state()
    candidates_path = OUTPUT_DIR / "threshold_candidates.csv"
    candidates = pd.read_csv(candidates_path).tail(10).to_dict(orient="records") if candidates_path.exists() else []
    return jsonify({**state, "threshold_candidates_tail": candidates})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    state = current_state()
    payload = request.get_json(force=True)
    case_facts = payload.get("case_facts", "").strip()
    if not case_facts:
        return jsonify({"error": "case_facts is required"}), 400
    evidence_repository = load_json(DATA_DIR / "evidence_repository.json", [])
    result = fuse_prediction(case_facts, state["weights"], state["threshold"], evidence_repository)
    return jsonify(result)


@app.route("/api/recalibrate", methods=["POST"])
def api_recalibrate():
    ensure_artifacts()
    upload = request.files.get("prediction_file")
    if upload and upload.filename:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        target = UPLOAD_DIR / "uploaded_predictions.csv"
        upload.save(target)
        source = target
    else:
        source = DATA_DIR / "sample_predictions.csv"
    result = run_full_calibration(source, OUTPUT_DIR)
    log_path = DATA_DIR / "update_log.json"
    update_log = load_json(log_path, [])
    update_log.append({
        "version": "calibration_v1",
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "event": "Offline recalibration completed.",
        "source_file": str(source.name),
        "threshold": result.threshold,
        "weights": result.weights,
        "policy": "Recalibration used verified development/calibration/test partitions only.",
    })
    log_path.write_text(json.dumps(update_log, indent=2), encoding="utf-8")
    return jsonify({"status": "ok", "result": result.__dict__})


@app.route("/api/upload_verified", methods=["POST"])
def api_upload_verified():
    ensure_artifacts()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    upload = request.files.get("verified_case_file")
    if not upload or not upload.filename:
        return jsonify({"error": "verified_case_file is required"}), 400
    target = UPLOAD_DIR / f"verified_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{upload.filename}"
    upload.save(target)
    log_path = DATA_DIR / "update_log.json"
    update_log = load_json(log_path, [])
    update_log.append({
        "version": "pending_next_calibration",
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "event": "Verified case file uploaded and queued for offline repository update.",
        "file": target.name,
        "verified_pool_policy": "Only final-adjudicated or expert-confirmed labels are eligible.",
    })
    log_path.write_text(json.dumps(update_log, indent=2), encoding="utf-8")
    return jsonify({"status": "queued", "file": target.name})


@app.route("/api/download_report")
def api_download_report():
    ensure_artifacts()
    return send_from_directory(OUTPUT_DIR, "final_test_report.json", as_attachment=True)


if __name__ == "__main__":
    ensure_artifacts()
    app.run(host="0.0.0.0", port=7860, debug=False)
