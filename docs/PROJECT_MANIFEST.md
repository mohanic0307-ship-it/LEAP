# LEAP Research Web App Manifest

## Purpose

This project is a research-grade demonstration web app for the LEAP paper. It is intended for GitHub upload and paper screenshots.

## Required Pages

- Dashboard
- Case Prediction
- Evidence Retrieval
- Weight & Threshold Calibration
- Case Repository Update

## Required Runtime Outputs

The app accepts pre-decision case facts and returns:

- predicted label: `support`, `partial_support`, or `not_support`
- fused confidence
- Base LoRA, Legal View, and Engineering View scores
- TF-IDF evidence blocks
- confidence triage decision: `preliminary_screening` or `expert_review`

## Update Policy

New case files may be uploaded to the app, but they do not directly update the evidence repository, weights, or threshold. Only final-adjudicated or expert-confirmed labels can enter the verified case pool. Recalibration is offline and versioned.

## Paper Screenshot Paths

Screenshots are stored in:

```text
static/screenshots/
```

Primary screenshots:

- `dashboard.png`
- `prediction.png`
- `evidence.png`
- `calibration.png`
- `repository.png`

## Validation

Run:

```bash
python scripts/validate_project.py
```

The validation script checks algorithm artifacts, API behavior, screenshot existence, and repository cleanliness.

