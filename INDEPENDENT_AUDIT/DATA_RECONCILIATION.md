# Independent Data Reconciliation Audit

- **Status:** **PASS**
- **Sources Inspected:** `torodo-ai-machine-learning-task-2/loom_recordings_sep2026.csv`, `torodo-ai-machine-learning-task-2/wav/`, `src/preprocessing.py`, `cleaning_log.md`, `outputs/cleaned_metadata.csv`, `outputs/uninspected_metadata.csv`, `outputs/features.csv`.

## Complete Accounting
- **CSV rows (`loom_recordings_sep2026.csv`):** 224
- **WAV files (`wav/`):** 223
- **Rule 1 (Unlisted WAV):** 1 (`wav/lv_0225.wav` — exists on disk, not in CSV)
- **Rule 2 (Missing WAV):** 2 (`LV-0223` / `wav/lv_0223.wav`, `LV-0224` / `wav/lv_0224.wav`)
- **Rule 3 (Byte-for-byte duplicates):** 6 (`LV-0217`..`LV-0222`, verified via SHA-256)
- **Rule 4 (Unlabelled / Uninspected):** 6 (`LV-0006`, `LV-0008`, `LV-0052`, `LV-0058`, `LV-0104`, `LV-0180`)
- **Rule 5 (Flat / Disconnected, std < 0.01 g):** 4 (`LV-0009`, `LV-0141`, `LV-0166`, `LV-0184`)
- **Rule 6 (Saturated, ≥3 consecutive ±32767/32768):** 5 (`LV-0046`, `LV-0076`, `LV-0121`, `LV-0136`, `LV-0176`)
- **Usable labelled recordings:** 201

**Reconciliation Check:** `2 + 6 + 6 + 4 + 5 + 201 = 224` CSV rows. `222` matched WAVs + `1` unlisted WAV = `223` WAV files. Every recording has exactly one documented disposition.
