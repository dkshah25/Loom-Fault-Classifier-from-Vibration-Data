# Data Cleaning Log

All six cleaning rules from `field-notes.md` were applied in exact order (1 through 6).

## Summary
- **Initial CSV rows:** 224
- **Initial WAV files:** 223
- **Usable labelled recordings:** 201
- **Uninspected (unlabelled) recordings kept for prediction (Rule 4):** 6
- **Total exclusions/separations logged:** 24

## Excluded / Separated Recordings

| Rule | Recording ID | File | Reason |
| --- | --- | --- | --- |
| Rule 1 | N/A | `wav/lv_0225.wav` | WAV file exists on disk but has no row in loom_recordings_sep2026.csv. |
| Rule 2 | LV-0223 | `wav/lv_0223.wav` | CSV row references a WAV file that does not exist on disk. |
| Rule 2 | LV-0224 | `wav/lv_0224.wav` | CSV row references a WAV file that does not exist on disk. |
| Rule 3 | LV-0217 | `wav/lv_0217.wav` | Byte-for-byte duplicate of LV-0156 (SHA-256: ee307700f165...). |
| Rule 3 | LV-0218 | `wav/lv_0218.wav` | Byte-for-byte duplicate of LV-0163 (SHA-256: 9612a564c04c...). |
| Rule 3 | LV-0219 | `wav/lv_0219.wav` | Byte-for-byte duplicate of LV-0003 (SHA-256: 203f9b5ef60f...). |
| Rule 3 | LV-0220 | `wav/lv_0220.wav` | Byte-for-byte duplicate of LV-0126 (SHA-256: 448625feff43...). |
| Rule 3 | LV-0221 | `wav/lv_0221.wav` | Byte-for-byte duplicate of LV-0017 (SHA-256: 7b06bcaeea1d...). |
| Rule 3 | LV-0222 | `wav/lv_0222.wav` | Byte-for-byte duplicate of LV-0132 (SHA-256: 4885dc00dbab...). |
| Rule 4 | LV-0006 | `wav/lv_0006.wav` | No technician_label typed in (kept in uninspected_metadata.csv for final prediction). |
| Rule 4 | LV-0008 | `wav/lv_0008.wav` | No technician_label typed in (kept in uninspected_metadata.csv for final prediction). |
| Rule 4 | LV-0052 | `wav/lv_0052.wav` | No technician_label typed in (kept in uninspected_metadata.csv for final prediction). |
| Rule 4 | LV-0058 | `wav/lv_0058.wav` | No technician_label typed in (kept in uninspected_metadata.csv for final prediction). |
| Rule 4 | LV-0104 | `wav/lv_0104.wav` | No technician_label typed in (kept in uninspected_metadata.csv for final prediction). |
| Rule 4 | LV-0180 | `wav/lv_0180.wav` | No technician_label typed in (kept in uninspected_metadata.csv for final prediction). |
| Rule 5 | LV-0009 | `wav/lv_0009.wav` | Disconnected sensor / flat signal (std = 0.000343 g < 0.01 g). |
| Rule 6 | LV-0046 | `wav/lv_0046.wav` | Sensor saturated (3 or more consecutive samples at 32767 or -32768). |
| Rule 6 | LV-0076 | `wav/lv_0076.wav` | Sensor saturated (3 or more consecutive samples at 32767 or -32768). |
| Rule 6 | LV-0121 | `wav/lv_0121.wav` | Sensor saturated (3 or more consecutive samples at 32767 or -32768). |
| Rule 6 | LV-0136 | `wav/lv_0136.wav` | Sensor saturated (3 or more consecutive samples at 32767 or -32768). |
| Rule 5 | LV-0141 | `wav/lv_0141.wav` | Disconnected sensor / flat signal (std = 0.000346 g < 0.01 g). |
| Rule 5 | LV-0166 | `wav/lv_0166.wav` | Disconnected sensor / flat signal (std = 0.000346 g < 0.01 g). |
| Rule 6 | LV-0176 | `wav/lv_0176.wav` | Sensor saturated (3 or more consecutive samples at 32767 or -32768). |
| Rule 5 | LV-0184 | `wav/lv_0184.wav` | Disconnected sensor / flat signal (std = 0.000346 g < 0.01 g). |
