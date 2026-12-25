# Data Audit Report — Loom Vibration Dataset (September 2026)

## 1. Directory & Dataset Inventory
- **Raw dataset location:** `D:\Torodo\torodo-ai-machine-learning-task-2` (kept unmodified)
- **Files inspected:**
  - `START-HERE.md`, `README.md`, `field-notes.md`
  - `loom_recordings_sep2026.csv` (224 data rows, 8 columns)
  - `wav/` directory (223 `.wav` files)
  - `starter/loom_vibration_starter.ipynb`
- **Generated audit artifacts:**
  - `outputs/dataset_inventory.csv`
  - `outputs/label_distribution.csv`

## 2. CSV Schema & Metadata Completeness
Columns in `loom_recordings_sep2026.csv`:
`recording_id`, `file`, `loom_id`, `hall`, `recorded_on`, `recorded_at`, `technician_label`, `note`

- **Total CSV rows:** 224
- **Unique `recording_id`:** 224 / 224
- **Unique `file`:** 224 / 224
- **Missing/empty values:**
  - `technician_label`: 6 empty (unlabelled / uninspected recordings)
  - `note`: 117 empty (must not be used as model input per `field-notes.md`)
  - All other columns: 0 missing
- **Weaving halls (3):** `A`, `B`, `C`
- **Loom IDs (24):** `A-01`–`A-08`, `B-01`–`B-08`, `C-01`–`C-08` (8 looms per hall)

## 3. Raw Technician Labels
18 distinct raw values (including empty string) were found:
- Normal variants: `normal` (73), `Normal` (26), `ok - normal` (20), `NORMAL` (15)
- Bearing wear variants: `bearing_wear` (11), `Bearing Wear` (7), `BRG WEAR` (5), `bearing-wear` (5), `bearing wear` (2)
- Belt slip variants: `belt slipping` (8), `belt_slip` (7), `Belt Slip` (4), `belt slip` (4)
- Misalignment variants: `mis-alignment` (9), `misalignment` (9), `misaligned` (8), `Misalignment` (5)
- Empty (`""`): 6

## 4. WAV Header Inspection
All 223 WAV files in `wav/` were inspected via Python's `wave` module:
- **Channels:** 1 (mono) for all 223 files
- **Sample width:** 2 bytes (16-bit signed integer, `<i2`) for all 223 files
- **Duration:** 2.0 s for all 223 files
- **Sample rate (`sample_rate_hz`):**
  - `2000 Hz`: 185 files (8,044 bytes each)
  - `4000 Hz`: 38 files (16,044 bytes each)
  - **Critical finding:** The starter notebook hardcodes `FS = 2000`, which would halve the frequency axis for the 38 recordings sampled at 4000 Hz. The pipeline must read `w.getframerate()` from each WAV header.

## 5. CSV vs. WAV Mismatches & Duplicates
- **Missing WAV files (Rule 2):** 2 CSV rows (`wav/lv_0223.wav`, `wav/lv_0224.wav`) have no corresponding file in `wav/`.
- **Unlisted WAV files (Rule 1):** 1 WAV file (`wav/lv_0225.wav`) has no row in `loom_recordings_sep2026.csv`.
- **Byte-for-byte duplicates (Rule 3):** 6 exact duplicate pairs were detected via SHA-256:
  - `lv_0003.wav` == `lv_0219.wav`
  - `lv_0017.wav` == `lv_0221.wav`
  - `lv_0126.wav` == `lv_0220.wav`
  - `lv_0132.wav` == `lv_0222.wav`
  - `lv_0156.wav` == `lv_0217.wav`
  - `lv_0163.wav` == `lv_0218.wav`

## 6. Six Cleaning Rules (`field-notes.md`)
1. Ignore any WAV file with no row in the log sheet.
2. Drop a row if its WAV file does not exist.
3. If two files are byte-for-byte identical, keep the one with the earlier `recording_id` and drop the other.
4. Drop a row with no condition typed in (keep list for final prediction).
5. Drop a recording if the sensor was disconnected (signal std < 0.01 g).
6. Drop a recording if the sensor saturated (3 or more consecutive samples at 32767 or -32768).
