# Error Analysis Review (15 Recordings from Scheme B GroupKFold)

All 12 misclassified recordings from `GroupKFold` (`n_splits=4`, `groups=loom_id`) plus the 3 least-confident correct predictions are reviewed below.

## Failure Categories
1. **Loom-specific baseline shift (Group to solve first — 7 misclassified, 3 uncertain):** Unseen looms (`A-05`, `B-03`) have systematically lower or higher baseline RMS and spectral centroid than training looms, causing `normal` recordings to be confused with `belt_slip` or `bearing_wear`.
2. **Normal-speed belt slip (2 misclassified):** `belt_slip` recordings where `running_speed_hz` remained at 10.0 Hz during the 2-second window (`LV-0134`, `LV-0117`).
3. **Borderline / mild fault signatures (3 misclassified):** `LV-0003` (`normal` at 9.5 Hz), `LV-0144` (`misalignment` with higher crest factor 4.71), and `LV-0122` (`bearing_wear` with milder high-frequency energy).

## Per-Recording Review

| # | Recording | Loom | Actual | Predicted | Conf | Key Signal / Spectrum Observation | Failure Category |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `LV-0206` | A-05 | `normal` | `belt_slip` | 0.371 | Low RMS (0.148 g) & low centroid (118.7 Hz) despite 10.0 Hz speed | Loom-specific baseline shift |
| 2 | `LV-0019` | A-05 | `normal` | `belt_slip` | 0.378 | Low RMS (0.145 g) & centroid (124.9 Hz) at 10.0 Hz | Loom-specific baseline shift |
| 3 | `LV-0091` | A-05 | `normal` | `belt_slip` | 0.413 | Low RMS (0.148 g) & centroid (121.3 Hz) at 10.0 Hz | Loom-specific baseline shift |
| 4 | `LV-0144` | B-06 | `misalignment` | `normal` | 0.454 | 20.5 Hz peak & 0.344 g RMS, but crest factor 4.71 is higher than typical misalignment | Borderline / mild fault |
| 5 | `LV-0172` | A-05 | `normal` | `belt_slip` | 0.457 | Low RMS (0.147 g) & centroid (119.1 Hz) at 10.0 Hz | Loom-specific baseline shift |
| 6 | `LV-0080` | B-03 | `normal` | `bearing_wear` | 0.459 | Elevated RMS (0.271 g) & high centroid (258.7 Hz) | Loom-specific baseline shift |
| 7 | `LV-0016` | B-03 | `normal` | `bearing_wear` | 0.478 | Elevated RMS (0.267 g) & high centroid (260.3 Hz) | Loom-specific baseline shift |
| 8 | `LV-0072` | B-03 | `normal` | `bearing_wear` | 0.527 | Elevated RMS (0.263 g) & high centroid (269.0 Hz) | Loom-specific baseline shift |
| 9 | `LV-0122` | A-02 | `bearing_wear` | `normal` | 0.561 | Milder centroid (194.2 Hz) & 500–1000 Hz share (0.095) | Borderline / mild fault |
| 10 | `LV-0003` | C-04 | `normal` | `belt_slip` | 0.709 | Running speed 9.5 Hz (slightly below 10 Hz) | Borderline / mild fault |
| 11 | `LV-0134` | B-05 | `belt_slip` | `normal` | 0.947 | Running speed 10.0 Hz with no visible speed drop in 2 s window | Normal-speed belt slip |
| 12 | `LV-0117` | B-05 | `belt_slip` | `normal` | 0.979 | Running speed 10.0 Hz with no visible speed drop in 2 s window | Normal-speed belt slip |
| 13 | `LV-0033` | A-05 | `normal` | `normal` | 0.366 | Correct, but low confidence due to A-05's low RMS (0.145 g) | Loom-specific baseline shift |
| 14 | `LV-0159` | A-05 | `normal` | `normal` | 0.386 | Correct, but low confidence due to A-05's low RMS (0.149 g) | Loom-specific baseline shift |
| 15 | `LV-0098` | A-05 | `normal` | `normal` | 0.394 | Correct, but low confidence due to A-05's low RMS (0.144 g) | Loom-specific baseline shift |

**Priority:** Solve **Loom-specific baseline shift** first (e.g., per-loom baseline normalization or collecting a few normal reference recordings per new loom).
