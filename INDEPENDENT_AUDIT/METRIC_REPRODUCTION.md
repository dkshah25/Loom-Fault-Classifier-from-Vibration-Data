# Independent Metric Reproduction Audit

- **Status:** **PASS** (with **WARNING** on documentation clarity between pooled OOF vs. fold-mean Macro-F1)
- **Sources Inspected:** `src/train.py`, `results/model_comparison.csv`, `results/classification_report.txt`.

## Independently Reproduced Metrics

| Model / Scheme | Fold Accuracies | Fold Macro-F1s | Fold Mean ± Std (Macro-F1) | Pooled OOF Accuracy | Pooled OOF Macro-F1 |
| --- | --- | --- | --- | --- | --- |
| Majority Baseline (`StratifiedKFold-5`) | [0.6098, 0.625, 0.625, 0.625, 0.600] | [0.1894, 0.1923, 0.1923, 0.1923, 0.1875] | 0.1908 ± 0.0020 | 0.6169 | 0.1908 |
| Random Forest (`StratifiedKFold-5`) | [1.000, 0.975, 0.975, 1.000, 0.975] | [1.0000, 0.9671, 0.9594, 1.0000, 0.9722] | 0.9797 ± 0.0170 | 0.9851 | 0.9804 |
| Random Forest (`GroupKFold-4`) | [1.000, 0.900, 0.960, 0.900] | [1.0000, 0.8950, 0.9306, 0.9066] | 0.9330 ± 0.0407 | 0.9403 | 0.9266 |

## Explanation of Pooled vs. Fold-Average Difference
In `GroupKFold-4`, `0.9266` is the **pooled out-of-fold Macro-F1** computed over all 201 concatenated out-of-fold predictions, whereas `0.9330 ± 0.0407` is the **unweighted mean and standard deviation across the 4 folds** (which have slightly different class proportions and sizes). Both numbers are exact and reproducible, though `README.md` should explicitly label them as "Pooled OOF Macro-F1" and "Fold Mean ± Std".
