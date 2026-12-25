# Independent Data Leakage Audit

- **Status:** **PASS**
- **Sources Inspected:** `src/train.py` (`META_COLS`, `get_feature_cols`, `eval_cv`), `outputs/features.csv`, `outputs/uninspected_predictions.csv`.

## Checks Performed
1. **Identifier & Metadata Exclusion:** `META_COLS = ["recording_id", "loom_id", "hall", "sample_rate_hz", "label"]` is excluded in `get_feature_cols()`. None of `recording_id`, `loom_id`, `hall`, `file`, `note`, or `technician_label` enter `X`.
2. **Duplicate Cross-Fold Leakage:** All 6 byte-for-byte duplicate recordings were removed in `src/preprocessing.py` (Rule 3) before feature extraction.
3. **GroupKFold Loom-ID Overlap Check (`n_splits=4`, `groups=loom_id`):**
   - Fold 1: 18 train looms, 6 test looms, **0 overlap**
   - Fold 2: 18 train looms, 6 test looms, **0 overlap**
   - Fold 3: 18 train looms, 6 test looms, **0 overlap**
   - Fold 4: 18 train looms, 6 test looms, **0 overlap**
4. **Unlabelled Recording Isolation:** `uninspected_predictions.csv` (6 rows) has **0 overlap** with `features.csv` (201 rows).
5. **Preprocessing & Tuning:** No scaler/imputer is fitted outside folds; `RandomForestClassifier` hyperparameters were fixed a priori without test-set tuning.
