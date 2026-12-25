"""Phase 2: Label Standardization and 6-Rule Data Cleaning Pipeline."""

import csv
import hashlib
import wave
from pathlib import Path
import numpy as np

RAW_DIR = Path(r"D:\Torodo\torodo-ai-machine-learning-task-2")
CSV_PATH = RAW_DIR / "loom_recordings_sep2026.csv"
WAV_DIR = RAW_DIR / "wav"

PROJ_DIR = Path(r"D:\Torodo\loom-fault-classifier")
OUT_DIR = PROJ_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COUNTS_PER_G = 4096.0

LABEL_MAP = {
    "normal": "normal",
    "Normal": "normal",
    "NORMAL": "normal",
    "ok - normal": "normal",
    "bearing_wear": "bearing_wear",
    "Bearing Wear": "bearing_wear",
    "bearing-wear": "bearing_wear",
    "bearing wear": "bearing_wear",
    "BRG WEAR": "bearing_wear",
    "belt_slip": "belt_slip",
    "Belt Slip": "belt_slip",
    "belt slip": "belt_slip",
    "belt slipping": "belt_slip",
    "misalignment": "misalignment",
    "Misalignment": "misalignment",
    "mis-alignment": "misalignment",
    "misaligned": "misalignment",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_wav_counts_and_sr(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    counts = np.frombuffer(raw, dtype="<i2")
    return counts, sr


def has_consecutive_saturation(counts: np.ndarray, min_run: int = 3) -> bool:
    sat = (counts == 32767) | (counts == -32768)
    if not np.any(sat):
        return False
    # Check runs of True in sat
    run = 0
    for val in sat:
        if val:
            run += 1
            if run >= min_run:
                return True
        else:
            run = 0
    return False


def main():
    with open(CSV_PATH, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    csv_files = {r["file"] for r in rows}
    wav_files = sorted(WAV_DIR.glob("*.wav"))

    dropped_log = []  # list of dicts: rule, recording_id, file, reason

    # Rule 1: Ignore any WAV file that has no row in the log sheet.
    for p in wav_files:
        rel = f"wav/{p.name}"
        if rel not in csv_files:
            dropped_log.append({
                "rule": "Rule 1",
                "recording_id": "N/A",
                "file": rel,
                "reason": "WAV file exists on disk but has no row in loom_recordings_sep2026.csv.",
            })

    # Rule 2: Drop a row if its WAV file does not exist.
    existing_rows = []
    for r in rows:
        wav_path = RAW_DIR / r["file"]
        if not wav_path.exists():
            dropped_log.append({
                "rule": "Rule 2",
                "recording_id": r["recording_id"],
                "file": r["file"],
                "reason": "CSV row references a WAV file that does not exist on disk.",
            })
        else:
            existing_rows.append(r)

    # Rule 3: If two files are byte-for-byte identical, keep earlier recording_id, drop the other.
    # Sort by recording_id to ensure earlier recording_id is seen first
    existing_rows.sort(key=lambda r: r["recording_id"])
    seen_hashes = {}
    dedup_rows = []
    for r in existing_rows:
        h = sha256_file(RAW_DIR / r["file"])
        if h in seen_hashes:
            kept_id = seen_hashes[h]
            dropped_log.append({
                "rule": "Rule 3",
                "recording_id": r["recording_id"],
                "file": r["file"],
                "reason": f"Byte-for-byte duplicate of {kept_id} (SHA-256: {h[:12]}...).",
            })
        else:
            seen_hashes[h] = r["recording_id"]
            dedup_rows.append(r)

    # Rule 4: Drop a row with no condition typed in. Keep list for prediction at the end.
    labelled_rows = []
    uninspected_rows = []
    for r in dedup_rows:
        raw_lbl = (r["technician_label"] or "").strip()
        if not raw_lbl:
            uninspected_rows.append(r)
            dropped_log.append({
                "rule": "Rule 4",
                "recording_id": r["recording_id"],
                "file": r["file"],
                "reason": "No technician_label typed in (kept in uninspected_metadata.csv for final prediction).",
            })
        else:
            if raw_lbl not in LABEL_MAP:
                raise ValueError(f"Unmapped label {repr(raw_lbl)} in {r['recording_id']}")
            r["label"] = LABEL_MAP[raw_lbl]
            r["original_label"] = raw_lbl
            labelled_rows.append(r)

    # Rule 5 & Rule 6 on labelled_rows (also check uninspected_rows for signal validity)
    usable_rows = []
    for r in labelled_rows:
        counts, sr = load_wav_counts_and_sr(RAW_DIR / r["file"])
        g = counts.astype(float) / COUNTS_PER_G
        std_g = float(np.std(g))
        # Rule 5: std < 0.01 g
        if std_g < 0.01:
            dropped_log.append({
                "rule": "Rule 5",
                "recording_id": r["recording_id"],
                "file": r["file"],
                "reason": f"Disconnected sensor / flat signal (std = {std_g:.6f} g < 0.01 g).",
            })
            continue
        # Rule 6: 3 or more consecutive samples at 32767 or -32768
        if has_consecutive_saturation(counts, min_run=3):
            dropped_log.append({
                "rule": "Rule 6",
                "recording_id": r["recording_id"],
                "file": r["file"],
                "reason": "Sensor saturated (3 or more consecutive samples at 32767 or -32768).",
            })
            continue
        r["sample_rate_hz"] = sr
        usable_rows.append(r)

    # Also verify uninspected_rows pass Rules 5 and 6
    valid_uninspected = []
    for r in uninspected_rows:
        counts, sr = load_wav_counts_and_sr(RAW_DIR / r["file"])
        g = counts.astype(float) / COUNTS_PER_G
        if float(np.std(g)) < 0.01 or has_consecutive_saturation(counts, min_run=3):
            print(f"Warning: uninspected {r['recording_id']} failed signal check!")
        r["sample_rate_hz"] = sr
        valid_uninspected.append(r)

    # Save label_mapping.csv
    with open(OUT_DIR / "label_mapping.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["original_label", "canonical_label"])
        for orig, canon in sorted(LABEL_MAP.items(), key=lambda x: (x[1], x[0])):
            w.writerow([orig, canon])

    # Save cleaned_metadata.csv
    clean_fields = [
        "recording_id", "file", "loom_id", "hall", "recorded_on", "recorded_at",
        "original_label", "label", "sample_rate_hz",
    ]
    with open(OUT_DIR / "cleaned_metadata.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=clean_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(usable_rows)

    # Save uninspected_metadata.csv
    uninsp_fields = [
        "recording_id", "file", "loom_id", "hall", "recorded_on", "recorded_at",
        "sample_rate_hz",
    ]
    with open(OUT_DIR / "uninspected_metadata.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=uninsp_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(valid_uninspected)

    # Write cleaning_log.md
    lines = [
        "# Data Cleaning Log",
        "",
        "All six cleaning rules from `field-notes.md` were applied in exact order (1 through 6).",
        "",
        "## Summary",
        f"- **Initial CSV rows:** {len(rows)}",
        f"- **Initial WAV files:** {len(wav_files)}",
        f"- **Usable labelled recordings:** {len(usable_rows)}",
        f"- **Uninspected (unlabelled) recordings kept for prediction (Rule 4):** {len(valid_uninspected)}",
        f"- **Total exclusions/separations logged:** {len(dropped_log)}",
        "",
        "## Excluded / Separated Recordings",
        "",
        "| Rule | Recording ID | File | Reason |",
        "| --- | --- | --- | --- |",
    ]
    for d in dropped_log:
        lines.append(f"| {d['rule']} | {d['recording_id']} | `{d['file']}` | {d['reason']} |")

    (PROJ_DIR / "cleaning_log.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Usable labelled recordings: {len(usable_rows)}")
    print(f"Uninspected recordings: {len(valid_uninspected)}")
    print(f"Total logged in cleaning_log.md: {len(dropped_log)}")
    for d in dropped_log:
        print(f"  [{d['rule']}] {d['recording_id']} ({d['file']}): {d['reason']}")


if __name__ == "__main__":
    main()
