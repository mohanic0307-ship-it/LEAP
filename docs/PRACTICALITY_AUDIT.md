# LEAP Web App Practicality Audit

## Practical Use Case

This repository is suitable as a research demonstration and reproducibility artifact for the LEAP paper. It supports paper screenshots, local reproduction, cloud deployment, and method inspection.

## What The App Can Do

- Accept pre-decision construction schedule-delay case facts.
- Return three-class outcome scores: `support`, `partial_support`, and `not_support`.
- Show Base LoRA, Legal View, and Engineering View predictions.
- Fuse view scores with global simplex-constrained weights.
- Apply a calibrated confidence threshold for `preliminary_screening` versus `expert_review`.
- Retrieve TF-IDF evidence blocks from a local evidence repository.
- Expose calibration outputs, final test metrics, downloadable reports, and paper-ready screenshots.
- Queue verified case files for later offline repository and calibration updates.

## Verified Methodological Controls

- Fusion weights are global, non-negative, and sum to one.
- Fusion weights are estimated from the `development/weight_tuning` split.
- The triage threshold is selected only from the calibration split.
- Threshold selection maximizes coverage subject to the 95% Wilson lower confidence bound constraint.
- The test split is used only for final reporting.
- No case-level dynamic weighting is used.

## Verification Evidence

Run:

```bash
python scripts/validate_project.py
```

Expected output:

```text
LEAP_PROJECT_VALIDATION_OK
```

The validator checks required files, sample schema, calibration artifacts, split isolation, API behavior, TF-IDF evidence return, and release cleanliness.

## Practical Limitations

- This is a research demo, not a production legal decision system.
- The bundled data are sample/research artifacts and should be replaced with project-specific verified data for deployment.
- The Flask development server is adequate for screenshots and controlled demonstrations; production hosting should use a WSGI server and proper access controls.
- Uploaded cases are not automatically trusted. Only final-adjudicated or expert-confirmed labels should enter the verified case pool.
- External cloud access depends on the provider's port mapping. The app listens on `0.0.0.0:7860`, but the cloud platform must expose or tunnel that port for browser access.

## Overall Assessment

The app is practical for a paper artifact: it is runnable, inspectable, versioned, screenshot-ready, and aligned with the LEAP method narrative. It should be described as a research prototype rather than an operational dispute-resolution product.
