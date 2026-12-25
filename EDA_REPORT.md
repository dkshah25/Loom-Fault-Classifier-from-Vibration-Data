# Exploratory Data Analysis Report

## 1. Dataset Overview
After applying all six cleaning rules from `field-notes.md`, **201 usable labelled recordings** remain across **24 looms** in **3 weaving halls** (A, B, C).

- **Class distribution** (`results/figures/01_class_distribution.png`):
  - `normal`: 124 (61.7%)
  - `misalignment`: 29 (14.4%)
  - `bearing_wear`: 27 (13.4%)
  - `belt_slip`: 21 (10.4%)

The dataset is moderately imbalanced, with `normal` accounting for over 60% of recordings. This makes **macro-F1** the primary evaluation metric rather than raw accuracy.

## 2. Feature Distributions by Fault Class

| Fault Class | Mean RMS (g) | Mean Peak (g) | Mean Crest Factor | Mean Kurtosis | Mean Running Speed (Hz) | Mean Spectral Centroid (Hz) |
| --- | --- | --- | --- | --- | --- | --- |
| `normal` | 0.1964 | 1.0973 | 5.5135 | 5.6439 | 10.0444 | 157.0924 |
| `bearing_wear` | 0.2297 | 1.3927 | 6.0343 | 5.5643 | 10.1296 | 324.0485 |
| `belt_slip` | 0.2050 | 1.2193 | 5.8358 | 4.9392 | 8.9524 | 151.4425 |
| `misalignment` | 0.3774 | 1.3285 | 3.5309 | -0.0617 | 20.2241 | 69.1788 |

### Key Observations
1. **Misalignment** (`02_rms_by_fault.png`, `04_crest_factor_by_fault.png`, `05_kurtosis_by_fault.png`): Exhibits the highest RMS acceleration (0.377 g) and lowest crest factor (3.53) and kurtosis (-0.06), consistent with continuous frame shaking dominated by a strong 2x running-speed component (~20.2 Hz).
2. **Bearing Wear** (`06_spectral_centroid_by_fault.png`, `07_band_energy_comparison.png`): Exhibits the highest spectral centroid (324.0 Hz) and elevated high-frequency band energy (200–1000 Hz), consistent with sharp, high-frequency impacts.
3. **Belt Slip**: Exhibits a lower mean running speed (8.95 Hz vs. ~10.0 Hz for normal), consistent with belt slippage reducing loom speed below 600 picks/min.
4. **Normal**: Steady ~10.04 Hz running speed with moderate RMS (0.196 g) and frame ringing after beat-up.

## 3. Visualizations Generated
All 10 figures are saved in `results/figures/`:
- `01_class_distribution.png`
- `02_rms_by_fault.png`
- `03_peak_by_fault.png`
- `04_crest_factor_by_fault.png`
- `05_kurtosis_by_fault.png`
- `06_spectral_centroid_by_fault.png`
- `07_band_energy_comparison.png`
- `08_representative_waveforms.png`
- `09_representative_spectra.png`
- `10_feature_correlation_heatmap.png`
