# LEAP Algorithm Contract

This document defines the calibration rules implemented by the LEAP Research Web App.

## Data Partitions

The prediction file must contain three disjoint partitions:

- `weight_tuning`: development subset used only for global multi-view fusion weight estimation.
- `calibration`: development subset used only for confidence triage threshold selection.
- `test`: held-out subset used only for final evaluation.

The `test` split must not be used to estimate fusion weights or select triage thresholds.

## Prediction Columns

Required columns:

- `case_id`
- `split`
- `true_label`
- `case_facts`
- `base_support`
- `base_partial_support`
- `base_not_support`
- `legal_support`
- `legal_partial_support`
- `legal_not_support`
- `engineering_support`
- `engineering_partial_support`
- `engineering_not_support`

The label space is fixed:

```text
support / partial_support / not_support
```

The prediction views are fixed:

```text
Base LoRA / Legal View / Engineering View
```

No case-level dynamic weighting is allowed.

## Simplex-Constrained Cross-Validated Stacking

Global weights are selected from the simplex:

```text
w_base >= 0
w_legal >= 0
w_engineering >= 0
w_base + w_legal + w_engineering = 1
```

The implementation uses `scipy.optimize.minimize(method="SLSQP")` with a class-balanced negative log-likelihood objective. Five-fold stratified cross-validation is used on `weight_tuning` for fold-level diagnostics, and final global weights are re-estimated on the complete `weight_tuning` subset. Multiple initializations are checked for stability. Bootstrap confidence intervals are estimated from 1,000 stratified bootstrap resamples.

The selected weights are written to:

```text
outputs/calibration_v1/best_weights.json
```

Bootstrap and fold diagnostics are written to:

```text
outputs/calibration_v1/weight_bootstrap.csv
outputs/calibration_v1/weight_cv_folds.csv
```

## Development-Calibrated Confidence Triage

After fusing the three views with the selected global weights, confidence is defined as:

```text
confidence = max_y fused_score(y)
```

Candidate thresholds are the observed confidence values in the `calibration` split. For each threshold:

```text
accepted = confidence >= threshold
coverage = accepted_n / calibration_n
selective_accuracy = accepted_correct_n / accepted_n
```

The 95% Wilson lower confidence bound is computed for selective accuracy. A candidate threshold is feasible only when:

```text
Wilson_LCB_95(selective_accuracy) >= calibration_overall_accuracy
```

The selected threshold maximizes coverage among feasible candidates. It is written to:

```text
outputs/calibration_v1/selected_threshold.json
```

The full candidate table is written to:

```text
outputs/calibration_v1/threshold_candidates.csv
```

The split manifest is written to:

```text
outputs/calibration_v1/split_manifest.csv
```

## Final Test Evaluation

The test split is evaluated only after global weights and the threshold are fixed. The final output files are:

```text
outputs/calibration_v1/test_predictions_with_confidence.csv
outputs/calibration_v1/final_test_report.json
```

Generated figures:

```text
outputs/calibration_v1/fusion_weights.png
outputs/calibration_v1/coverage_selective_accuracy_lcb.png
outputs/calibration_v1/confidence_correct_incorrect_distribution.png
outputs/calibration_v1/confidence_distribution.png
```
