"""Phase 3: Signal Processing and Feature Engineering."""

import csv
import wave
from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path(r"D:\Torodo\torodo-ai-machine-learning-task-2")
PROJ_DIR = Path(r"D:\Torodo\loom-fault-classifier")
OUT_DIR = PROJ_DIR / "outputs"
COUNTS_PER_G = 4096.0
EPS = 1e-12


def load_recording(path: Path) -> tuple[np.ndarray, int]:
    """Load mono 16-bit PCM WAV file in g units using actual header sample rate."""
    with wave.open(str(path), "rb") as w:
        fs = w.getframerate()
        raw = w.readframes(w.getnframes())
    counts = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    return counts / COUNTS_PER_G, fs


def time_features(x: np.ndarray) -> dict[str, float]:
    """Compute time-domain vibration features."""
    x = np.asarray(x, dtype=np.float64)
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    crest_factor = float(peak / max(rms, EPS))
    peak_to_peak = float(np.max(x) - np.min(x))

    mu = float(np.mean(x))
    centered = x - mu
    var = float(np.mean(centered ** 2))
    if var < EPS:
        kurtosis = 0.0
    else:
        kurtosis = float(np.mean(centered ** 4) / (var ** 2) - 3.0)

    return {
        "rms_g": rms,
        "peak_g": peak,
        "crest_factor": crest_factor,
        "kurtosis": kurtosis,
        "peak_to_peak_g": peak_to_peak,
    }


def spectrum_features(x: np.ndarray, fs: int) -> dict[str, float]:
    """Compute frequency-domain vibration features using actual sample rate fs."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    window = np.hanning(n)
    x_win = (x - np.mean(x)) * window
    mag = np.abs(np.fft.rfft(x_win))
    power = mag ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    total_power = float(np.sum(power))
    if total_power < EPS:
        return {
            "running_speed_hz": 0.0,
            "spectral_centroid_hz": 0.0,
            "band_0_50_share": 0.0,
            "band_50_200_share": 0.0,
            "band_200_500_share": 0.0,
            "band_500_1000_share": 0.0,
            "spectral_entropy": 0.0,
            "harmonic_2x_ratio": 0.0,
        }

    # Running speed: strongest spectral peak between 5 Hz and 40 Hz
    mask_rs = (freqs >= 5.0) & (freqs <= 40.0)
    if np.any(mask_rs):
        rs_freqs = freqs[mask_rs]
        rs_mag = mag[mask_rs]
        running_speed_hz = float(rs_freqs[int(np.argmax(rs_mag))])
    else:
        running_speed_hz = 0.0

    # Spectral centroid
    spectral_centroid_hz = float(np.sum(freqs * power) / total_power)

    # Frequency band energy shares
    def band_share(low: float, high: float) -> float:
        m = (freqs >= low) & (freqs < high)
        return float(np.sum(power[m]) / total_power)

    b_0_50 = band_share(0.0, 50.0)
    b_50_200 = band_share(50.0, 200.0)
    b_200_500 = band_share(200.0, 500.0)
    b_500_1000 = band_share(500.0, 1000.0)

    # Spectral entropy (normalized to [0, 1])
    p_norm = power / total_power
    p_nonzero = p_norm[p_norm > 0]
    entropy = -float(np.sum(p_nonzero * np.log2(p_nonzero)))
    max_entropy = float(np.log2(len(power))) if len(power) > 1 else 1.0
    spectral_entropy = float(entropy / max(max_entropy, EPS))

    # 2x harmonic ratio (targets misalignment 2x running speed signature)
    if running_speed_hz > 0:
        m1 = (freqs >= running_speed_hz - 2.0) & (freqs <= running_speed_hz + 2.0)
        m2 = (freqs >= 2.0 * running_speed_hz - 2.0) & (freqs <= 2.0 * running_speed_hz + 2.0)
        e1 = float(np.sum(power[m1]))
        e2 = float(np.sum(power[m2]))
        harmonic_2x_ratio = float(e2 / max(e1, EPS))
    else:
        harmonic_2x_ratio = 0.0

    return {
        "running_speed_hz": running_speed_hz,
        "spectral_centroid_hz": spectral_centroid_hz,
        "band_0_50_share": b_0_50,
        "band_50_200_share": b_50_200,
        "band_200_500_share": b_200_500,
        "band_500_1000_share": b_500_1000,
        "spectral_entropy": spectral_entropy,
        "harmonic_2x_ratio": harmonic_2x_ratio,
    }


def validate_on_sine_wave():
    """Validate time and spectrum feature functions on a known 10 Hz sine wave."""
    fs = 2000
    t = np.arange(2 * fs) / fs
    x = 1.0 * np.sin(2.0 * np.pi * 10.0 * t)
    tf = time_features(x)
    sf = spectrum_features(x, fs)

    assert abs(tf["rms_g"] - (1.0 / np.sqrt(2.0))) < 1e-3, f"RMS mismatch: {tf['rms_g']}"
    assert abs(tf["peak_g"] - 1.0) < 1e-3, f"Peak mismatch: {tf['peak_g']}"
    assert abs(tf["crest_factor"] - np.sqrt(2.0)) < 1e-2, f"Crest mismatch: {tf['crest_factor']}"
    assert abs(sf["running_speed_hz"] - 10.0) < 0.5, f"Running speed mismatch: {sf['running_speed_hz']}"
    assert abs(sf["spectral_centroid_hz"] - 10.0) < 0.5, f"Centroid mismatch: {sf['spectral_centroid_hz']}"
    assert sf["band_0_50_share"] > 0.99, f"Band 0-50 share mismatch: {sf['band_0_50_share']}"
    print("Sine-wave validation PASSED: all assertions within tolerance.")


def extract_for_metadata(meta_path: Path, out_path: Path, is_labelled: bool):
    df_meta = pd.read_csv(meta_path)
    records = []
    for _, row in df_meta.iterrows():
        x, fs = load_recording(RAW_DIR / row["file"])
        tf = time_features(x)
        sf = spectrum_features(x, fs)
        rec = {
            "recording_id": row["recording_id"],
            "loom_id": row["loom_id"],
            "hall": row["hall"],
            "sample_rate_hz": fs,
        }
        if is_labelled:
            rec["label"] = row["label"]
        rec.update(tf)
        rec.update(sf)
        records.append(rec)

    df_out = pd.DataFrame(records)
    # Verify no NaNs or Infs
    num_cols = df_out.select_dtypes(include=[np.number]).columns
    assert np.all(np.isfinite(df_out[num_cols].values)), "Non-finite values detected in features!"
    df_out.to_csv(out_path, index=False)
    print(f"Saved {len(df_out)} rows x {df_out.shape[1]} cols to {out_path}")
    return df_out


def main():
    validate_on_sine_wave()
    df_feat = extract_for_metadata(OUT_DIR / "cleaned_metadata.csv", OUT_DIR / "features.csv", is_labelled=True)
    extract_for_metadata(OUT_DIR / "uninspected_metadata.csv", OUT_DIR / "uninspected_features.csv", is_labelled=False)

    # Check normal running_speed_hz across halls
    normal_df = df_feat[df_feat["label"] == "normal"]
    print("\nNormal recordings running_speed_hz by hall:")
    print(normal_df.groupby("hall")["running_speed_hz"].agg(["count", "mean", "std", "min", "max"]))


if __name__ == "__main__":
    main()
