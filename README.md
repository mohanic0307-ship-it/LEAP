# LEAP Research Web App

LEAP is a research demonstration system for construction schedule-delay dispute outcome prediction. It is designed for GitHub release and paper screenshots.

The app takes pre-decision case facts as input and returns:

- three-class predicted label: `support`, `partial_support`, `not_support`
- fused confidence
- Base LoRA, Legal View, and Engineering View scores
- TF-IDF evidence blocks
- confidence triage route: `preliminary_screening` or `expert_review`

## Methodological Rules

The calibration pipeline follows these rules:

- Global multi-view fusion weights are estimated only from the development/weight-tuning subset.
- Weights are simplex constrained: non-negative and summing to one.
- Weight selection uses cross-validated stacking over the tuning subset.
- The triage threshold is selected only on the calibration subset.
- Candidate thresholds are observed fused confidence values from the calibration subset.
- Threshold selection maximizes coverage subject to the 95% Wilson lower confidence bound of selective accuracy being no lower than calibration overall accuracy.
- The test set is used only once for final evaluation.
- No case-level dynamic weighting is used.

## Project Structure

```text
leap_research_web_app/
  app.py
  requirements.txt
  run_app.ps1
  run_app.sh
  README.md
  data/
    sample/
      sample_predictions.csv
      evidence_repository.json
      update_log.json
  leap/
    calibration.py
    prediction.py
  scripts/
    generate_sample_data.py
    run_calibration.py
  static/
    css/styles.css
    js/app.js
    screenshots/
  templates/
    index.html
  outputs/
    calibration_v1/
```

## Quick Start

```bash
pip install -r requirements.txt
python scripts/generate_sample_data.py
python scripts/run_calibration.py
python app.py
```

Open:

```text
http://127.0.0.1:7860
```

Windows users can run:

```powershell
.\run_app.ps1
```

## Validation

Run the release validator before publishing or taking screenshots:

```bash
python scripts/validate_project.py
```

Expected output:

```text
LEAP_PROJECT_VALIDATION_OK
```

The validator checks required files, sample schema, calibration artifacts, split isolation, API behavior, TF-IDF evidence return, and repository cleanliness.

## Cloud Deployment

If the AutoDL SSH alias is available:

```powershell
.\deploy_autodl.ps1
```

The default remote directory is:

```text
/root/autodl-tmp/LEAP_research_web_app
```

The default port is:

```text
7860
```

The app binds to `0.0.0.0:7860`. If a cloud provider does not expose that port directly, use the provider's HTTP port mapping or an SSH tunnel.

## Generated Calibration Artifacts

`scripts/run_calibration.py` writes:

- `best_weights.json`
- `weight_bootstrap.csv`
- `split_manifest.csv`
- `selected_threshold.json`
- `threshold_candidates.csv`
- `test_predictions_with_confidence.csv`
- `final_test_report.json`
- `fusion_weights.png`
- `coverage_selective_accuracy_lcb.png`
- `confidence_correct_incorrect_distribution.png`
- `confidence_distribution.png`

## Screenshot Paths

Paper-ready screenshots are saved under:

```text
static/screenshots/
```

Current screenshot files:

- `dashboard.png`
- `prediction.png`
- `evidence.png`
- `calibration.png`
- `repository.png`
- `ui_concept.png`

## Verified Case Pool Policy

New uploaded cases are not used for recalibration immediately. A case enters the verified pool only after a final adjudicated result or expert-confirmed label is available. Offline recalibration then updates the evidence repository, global fusion weights, and confidence triage threshold as a new version.

## Practicality Boundary

This is a research prototype for method demonstration, reproducibility, and paper screenshots. It is not a production legal decision system. See:

```text
docs/PRACTICALITY_AUDIT.md
```
