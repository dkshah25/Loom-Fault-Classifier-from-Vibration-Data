# Final Quality Assurance Report

Independent audit of `loom-fault-classifier` against all Phase 1–13 requirements.

| # | Requirement | Status | Evidence |
| --- | --- | --- | --- |
| 1 | Every WAV file accounted for (223 in `wav/`, 224 CSV rows) | PASS | `outputs/dataset_inventory.csv`, `data_audit.md` |
| 2 | Actual sampling rates read from WAV headers (185 @ 2000 Hz, 38 @ 4000 Hz) | PASS | `src/feature_extraction.py`, normal `running_speed_hz` ~10.0 Hz in all 3 halls |
| 3 | Label normalization to 4 canonical classes | PASS | `outputs/label_mapping.csv`, 17 non-empty variants mapped |
| 4 | All 6 cleaning rules from `field-notes.md` applied in order | PASS | `src/preprocessing.py`, `cleaning_log.md` (201 usable, 6 uninspected, 24 logged) |
| 5 | No unintended data leakage; `GroupKFold` groups = `loom_id` | PASS | `src/train.py` (`GroupKFold(n_splits=4)` with `groups=df['loom_id']`) |
| 6 | All feature values finite; sine-wave validation passed | PASS | `src/feature_extraction.py` (`np.all(np.isfinite(...))` + sine-wave assertions) |
| 7 | Baseline (`most_frequent`), Scheme A, and Scheme B evaluated | PASS | `results/model_comparison.csv`, `results/classification_report.txt` |
| 8 | Confusion matrices match predictions | PASS | `results/figures/confusion_matrix_stratified.png`, `confusion_matrix_grouped.png` |
| 9 | Uninspected predictions cover only genuinely unlabelled recordings (6) | PASS | `outputs/uninspected_predictions.csv` (`LV-0006`, `LV-0008`, `LV-0052`, `LV-0058`, `LV-0104`, `LV-0180`) |
| 10 | Error analysis covers 15 recordings with signal/spectrum observations | PASS | `error_review.md` (12 misclassified + 3 least-confident correct) |
| 11 | Model interpretability & feature importance visualization | PASS | `src/evaluate.py`, `results/figures/feature_importance.png` |
| 12 | Notebook executed from start to finish with all outputs visible | PASS | `notebooks/loom_vibration_starter.ipynb` (5 code cells executed, outputs & plots embedded) |
| 13 | All required documentation & repository structure present | PASS | `README.md`, `MODEL_CARD.md`, `EDA_REPORT.md`, `data_audit.md`, `cleaning_log.md`, `error_review.md`, `requirements.txt` |
