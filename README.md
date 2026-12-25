# Task 2: Loom Fault Classifier from Vibration Data

An end-to-end machine learning pipeline classifying four power-loom conditions (`normal`, `bearing_wear`, `belt_slip`, `misalignment`) from 2-second accelerometer WAV recordings.

> **Data Notice:** All data is synthetic (created for Torodo; Tantuvi Textiles is fictional). This is a learning exercise and must **not** be used for real industrial safety or maintenance decisions.

## Results Summary

| Model / Validation Scheme | Accuracy | Pooled OOF Macro-F1 | Fold Macro-F1 (Mean ± Std) |
| --- | --- | --- | --- |
| Majority-Class Baseline (`StratifiedKFold-5`) | 0.6169 | 0.1908 | 0.1908 ± 0.0020 |
| Random Forest (`Scheme A: StratifiedKFold-5`) | 0.9851 | 0.9804 | 0.9797 ± 0.0170 |
| Random Forest (`Scheme B: GroupKFold-4`, `groups=loom_id`) | 0.9403 | 0.9266 | 0.9330 ± 0.0407 |

> **Metric Note:** *Pooled OOF Macro-F1* (`0.9266` for Scheme B) is computed over all 201 concatenated out-of-fold predictions, whereas *Fold Macro-F1 (Mean ± Std)* (`0.9330 ± 0.0407`) is the unweighted average across the 4 folds.

## Key Findings
- **Top 3 Features:** `running_speed_hz` (0.231), `band_500_1000_share` (0.164), and `spectral_centroid_hz` (0.148). Physically, `belt_slip` drops running speed below 10 Hz, `misalignment` shifts the dominant peak to 2× running speed (~20 Hz), and `bearing_wear` injects high-frequency energy (500–1000 Hz).
- **Scheme A vs. Scheme B:** Scheme B is ~5.4 points lower in macro-F1 because holding out entire looms prevents the model from memorizing loom-specific baseline amplitude/mounting signatures. **The engineer should believe Scheme B**, as it reflects performance on unseen looms.
- **Most Confused Conditions:** `normal` and `belt_slip` (4 normal recordings on loom A-05 predicted as `belt_slip`; 2 `belt_slip` recordings on loom B-05 with 10 Hz speed predicted as `normal`), plus `normal` vs. `bearing_wear` on loom B-03. Per-loom baseline normalization would help separate loom-level shifts from true faults.
- **Limitation:** 2-second snapshots miss intermittent faults (e.g., `belt_slip` without a speed drop in that window) and only cover 24 looms.

## Repository Structure
- `src/`: `data_audit.py`, `preprocessing.py`, `feature_extraction.py`, `eda.py`, `train.py`, `predict.py`, `evaluate.py`, `build_and_run_notebook.py`
- `notebooks/loom_vibration_starter.ipynb`: Complete executable notebook with all outputs visible
- `outputs/`: `features.csv`, `uninspected_predictions.csv`, `unexpected_predictions.csv`, `label_mapping.csv`, `dataset_inventory.csv`, `label_distribution.csv`
- `results/`: `model_comparison.csv`, `classification_report.txt`, `figures/`
- Reports: `data_audit.md`, `cleaning_log.md`, `EDA_REPORT.md`, `error_review.md`, `MODEL_CARD.md`, `FINAL_QA_REPORT.md`

## Execution
```bash
pip install -r requirements.txt
python src/data_audit.py
python src/preprocessing.py
python src/feature_extraction.py
python src/eda.py
python src/train.py
python src/predict.py
python src/evaluate.py
```
