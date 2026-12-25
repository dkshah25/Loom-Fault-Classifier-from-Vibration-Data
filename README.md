# Task 2: Loom Fault Classifier from Vibration Data

A machine learning pipeline that classifies power-loom vibration recordings (2-second mono WAV files, 2000 Hz or 4000 Hz) into four conditions: `normal`, `bearing_wear`, `belt_slip`, and `misalignment`. After applying six data-cleaning rules, 201 labelled recordings across 24 looms are used for training and evaluation, plus 6 unlabelled recordings for prediction.

> **Notice:** All data is synthetic (Tantuvi Textiles is fictional). This is an educational exercise and must **not** be used for real industrial safety or maintenance decisions.

## Experimental Results

| Model | Accuracy | Pooled OOF Macro-F1 | Fold Macro-F1 |
| --- | --- | --- | --- |
| Majority Baseline | 0.6169 | 0.1908 | 0.1908 ± 0.0020 |
| Random Forest — StratifiedKFold | 0.9851 | 0.9804 | 0.9797 ± 0.0170 |
| Random Forest — GroupKFold | 0.9403 | 0.9266 | 0.9330 ± 0.0407 |

*Pooled OOF Macro-F1* is computed over all 201 concatenated out-of-fold predictions, whereas *Fold Macro-F1* is the unweighted mean ± std across folds.

## Key Findings

- **Top 3 Features:** `running_speed_hz` (0.231), `band_500_1000_share` (0.164), and `spectral_centroid_hz` (0.148). Physically, `belt_slip` lowers running speed below 10 Hz, `misalignment` shifts the dominant peak to ~20 Hz (2× speed), and `bearing_wear` increases high-frequency energy (500–1000 Hz).
- **Validation Gap:** `GroupKFold` (holding out entire looms) is more realistic for unseen looms than `StratifiedKFold`, where recordings from the same loom appear in both train and test folds.
- **Confused Classes:** `normal` vs. `belt_slip`, followed by `normal` vs. `bearing_wear`, driven by loom-specific baseline amplitude shifts.
- **Limitation:** Two-second recordings may miss intermittent faults, and only 24 looms are represented.

## Repository Structure

- **Notebook:** [`notebooks/loom_vibration_starter_executed.ipynb`](notebooks/loom_vibration_starter_executed.ipynb)
- **Code:** `src/` (`data_audit.py`, `preprocessing.py`, `feature_extraction.py`, `eda.py`, `train.py`, `predict.py`, `evaluate.py`)
- **Outputs & Results:** `outputs/` (`features.csv`, `uninspected_predictions.csv`), `results/` (`model_comparison.csv`, `figures/`)
- **Reports:** `data_audit.md`, `cleaning_log.md`, `EDA_REPORT.md`, `error_review.md`, `MODEL_CARD.md`, `INDEPENDENT_AUDIT/`
