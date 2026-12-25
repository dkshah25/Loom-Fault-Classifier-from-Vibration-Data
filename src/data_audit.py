"""Phase 1: Project Discovery and Data Audit for Loom Fault Classifier."""

import csv
import hashlib
import wave
from collections import Counter
from pathlib import Path

RAW_DIR = Path(r"D:\Torodo\torodo-ai-machine-learning-task-2")
CSV_PATH = RAW_DIR / "loom_recordings_sep2026.csv"
WAV_DIR = RAW_DIR / "wav"

OUT_DIR = Path(r"D:\Torodo\loom-fault-classifier\outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_wav(path: Path) -> dict:
    with wave.open(str(path), "rb") as w:
        n_channels = w.getnchannels()
        sampwidth = w.getsampwidth()
        framerate = w.getframerate()
        n_frames = w.getnframes()
        comptype = w.getcomptype()
    duration_s = n_frames / framerate if framerate > 0 else 0.0
    return {
        "channels": n_channels,
        "sample_width_bytes": sampwidth,
        "sample_rate_hz": framerate,
        "n_frames": n_frames,
        "duration_s": round(duration_s, 4),
        "comptype": comptype,
        "file_size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def main():
    wav_files = sorted(WAV_DIR.glob("*.wav"))
    print(f"Total WAV files in wav/: {len(wav_files)}")

    with open(CSV_PATH, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    print(f"CSV columns: {fieldnames}")
    print(f"Total CSV rows: {len(rows)}")

    # Check missing values per column
    missing_counts = {col: sum(1 for r in rows if not (r.get(col) or "").strip()) for col in fieldnames}
    print(f"Missing/empty values per column: {missing_counts}")

    # Duplicate recording_id or file
    rec_ids = [r["recording_id"] for r in rows]
    files_in_csv = [r["file"] for r in rows]
    print(f"Unique recording_id: {len(set(rec_ids))} / {len(rec_ids)}")
    print(f"Unique file in CSV: {len(set(files_in_csv))} / {len(files_in_csv)}")

    # Loom IDs and halls
    looms = sorted(set(r["loom_id"] for r in rows if r["loom_id"]))
    halls = sorted(set(r["hall"] for r in rows if r["hall"]))
    print(f"Unique loom_ids ({len(looms)}): {looms}")
    print(f"Unique halls ({len(halls)}): {halls}")

    # Label distribution
    label_counts = Counter((r["technician_label"] or "").strip() for r in rows)
    print("\nRaw technician_label distribution:")
    for lbl, cnt in sorted(label_counts.items(), key=lambda x: (-x[1], x[0])):
        print(f"  {repr(lbl)}: {cnt}")

    with open(OUT_DIR / "label_distribution.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["technician_label", "count"])
        for lbl, cnt in sorted(label_counts.items(), key=lambda x: (-x[1], x[0])):
            writer.writerow([lbl if lbl else "<EMPTY>", cnt])

    # Cross-check CSV vs WAV files
    wav_rel_set = {f"wav/{p.name}" for p in wav_files}
    csv_file_set = set(files_in_csv)

    missing_wavs = sorted(csv_file_set - wav_rel_set)
    unlisted_wavs = sorted(wav_rel_set - csv_file_set)
    print(f"\nCSV rows with missing WAV file ({len(missing_wavs)}): {missing_wavs}")
    print(f"WAV files not listed in CSV ({len(unlisted_wavs)}): {unlisted_wavs}")

    # Inspect all WAV headers
    inventory_rows = []
    sr_counts = Counter()
    ch_counts = Counter()
    sw_counts = Counter()
    dur_counts = Counter()
    hash_to_files = {}

    for p in wav_files:
        info = inspect_wav(p)
        sr_counts[info["sample_rate_hz"]] += 1
        ch_counts[info["channels"]] += 1
        sw_counts[info["sample_width_bytes"]] += 1
        dur_counts[info["duration_s"]] += 1
        hash_to_files.setdefault(info["sha256"], []).append(p.name)
        in_csv = f"wav/{p.name}" in csv_file_set
        inventory_rows.append({
            "file": f"wav/{p.name}",
            "in_csv": in_csv,
            **info,
        })

    print(f"\nWAV sample rates (Hz): {dict(sr_counts)}")
    print(f"WAV channels: {dict(ch_counts)}")
    print(f"WAV sample width (bytes): {dict(sw_counts)}")
    print(f"WAV durations (s): {dict(dur_counts)}")

    dup_hashes = {h: flist for h, flist in hash_to_files.items() if len(flist) > 1}
    print(f"\nByte-for-byte duplicate WAV groups ({len(dup_hashes)}):")
    for h, flist in dup_hashes.items():
        print(f"  {flist} (sha256={h[:12]}...)")

    with open(OUT_DIR / "dataset_inventory.csv", "w", encoding="utf-8", newline="") as f:
        fieldnames_inv = [
            "file", "in_csv", "channels", "sample_width_bytes",
            "sample_rate_hz", "n_frames", "duration_s", "comptype",
            "file_size_bytes", "sha256",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames_inv)
        writer.writeheader()
        writer.writerows(inventory_rows)

    print(f"\nSaved dataset_inventory.csv and label_distribution.csv to {OUT_DIR}")


if __name__ == "__main__":
    main()
