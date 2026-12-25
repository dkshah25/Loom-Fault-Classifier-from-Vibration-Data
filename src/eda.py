"""Phase 4: Exploratory Data Analysis and Visualizations."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from feature_extraction import load_recording

RAW_DIR = Path(r"D:\Torodo\torodo-ai-machine-learning-task-2")
PROJ_DIR = Path(r"D:\Torodo\loom-fault-classifier")
OUT_DIR = PROJ_DIR / "outputs"
FIG_DIR = PROJ_DIR / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["normal", "bearing_wear", "belt_slip", "misalignment"]
COLORS = {"normal": "#2ca02c", "bearing_wear": "#d62728", "belt_slip": "#ff7f0e", "misalignment": "#1f77b4"}


def save_boxplot(df: pd.DataFrame, col: str, ylabel: str, title: str, fname: str):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    data = [df.loc[df["label"] == c, col].values for c in CLASSES]
    bp = ax.boxplot(data, tick_labels=CLASSES, patch_artist=True)
    for patch, c in zip(bp["boxes"], CLASSES):
        patch.set_facecolor(COLORS[c])
        patch.set_alpha(0.65)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / fname, dpi=150)
    plt.close(fig)


def main():
    df = pd.read_csv(OUT_DIR / "features.csv")
    meta = pd.read_csv(OUT_DIR / "cleaned_metadata.csv")
    df = df.merge(meta[["recording_id", "file"]], on="recording_id", how="left")

    # 1. Class distribution
    counts = df["label"].value_counts().reindex(CLASSES)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(counts.index, counts.values, color=[COLORS[c] for c in counts.index], alpha=0.85)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{int(b.get_height())}", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Number of Usable Recordings")
    ax.set_title("Class Distribution of Usable Loom Vibration Recordings (n=201)")
    ax.set_ylim(0, max(counts.values) * 1.15)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_class_distribution.png", dpi=150)
    plt.close(fig)

    # 2-6. Boxplots
    save_boxplot(df, "rms_g", "RMS Acceleration (g)", "RMS Acceleration by Fault Class", "02_rms_by_fault.png")
    save_boxplot(df, "peak_g", "Peak Acceleration (g)", "Peak Acceleration by Fault Class", "03_peak_by_fault.png")
    save_boxplot(df, "crest_factor", "Crest Factor (Peak / RMS)", "Crest Factor by Fault Class", "04_crest_factor_by_fault.png")
    save_boxplot(df, "kurtosis", "Excess Kurtosis", "Kurtosis by Fault Class", "05_kurtosis_by_fault.png")
    save_boxplot(df, "spectral_centroid_hz", "Spectral Centroid (Hz)", "Spectral Centroid by Fault Class", "06_spectral_centroid_by_fault.png")

    # 7. Frequency-band energy comparisons
    band_cols = ["band_0_50_share", "band_50_200_share", "band_200_500_share", "band_500_1000_share"]
    band_means = df.groupby("label")[band_cols].mean().reindex(CLASSES)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    band_means.plot(kind="bar", stacked=True, ax=ax, colormap="viridis", alpha=0.88)
    ax.set_ylabel("Mean Energy Share")
    ax.set_xlabel("Fault Class")
    ax.set_title("Mean Frequency-Band Energy Distribution by Fault Class")
    ax.legend(["0-50 Hz", "50-200 Hz", "200-500 Hz", "500-1000 Hz"], title="Band", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.set_xticklabels(CLASSES, rotation=0)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_band_energy_comparison.png", dpi=150)
    plt.close(fig)

    # 8 & 9. Representative waveforms and spectra (1 per class)
    fig_w, axes_w = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    fig_s, axes_s = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    for i, c in enumerate(CLASSES):
        sample_row = df[df["label"] == c].iloc[0]
        x, fs = load_recording(RAW_DIR / sample_row["file"])
        t = np.arange(len(x)) / fs
        spec = np.abs(np.fft.rfft((x - np.mean(x)) * np.hanning(len(x))))
        freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)

        axes_w[i].plot(t, x, lw=0.6, color=COLORS[c])
        axes_w[i].set_ylabel("Accel (g)")
        axes_w[i].set_title(f"{c} — {sample_row['recording_id']} (Loom {sample_row['loom_id']}, fs={fs} Hz)")
        axes_w[i].grid(alpha=0.25)

        axes_s[i].plot(freqs, spec, lw=0.7, color=COLORS[c])
        axes_s[i].set_ylabel("Magnitude")
        axes_s[i].set_title(f"{c} — {sample_row['recording_id']} Spectrum")
        axes_s[i].set_xlim(0, 1000)
        axes_s[i].grid(alpha=0.25)

    axes_w[-1].set_xlabel("Time (s)")
    fig_w.suptitle("Representative Vibration Waveforms by Fault Class", y=1.01)
    fig_w.tight_layout()
    fig_w.savefig(FIG_DIR / "08_representative_waveforms.png", dpi=150)
    plt.close(fig_w)

    axes_s[-1].set_xlabel("Frequency (Hz)")
    fig_s.suptitle("Representative Magnitude Spectra by Fault Class", y=1.01)
    fig_s.tight_layout()
    fig_s.savefig(FIG_DIR / "09_representative_spectra.png", dpi=150)
    plt.close(fig_s)

    # 10. Feature correlation heatmap
    feat_cols = [c for c in df.columns if c not in ("recording_id", "loom_id", "hall", "sample_rate_hz", "label", "file")]
    corr = df[feat_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(feat_cols)))
    ax.set_yticks(range(len(feat_cols)))
    ax.set_xticklabels(feat_cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(feat_cols, fontsize=8)
    ax.set_title("Feature Correlation Heatmap (n=201)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "10_feature_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # Print summary table for EDA_REPORT.md
    summary = df.groupby("label")[["rms_g", "peak_g", "crest_factor", "kurtosis", "running_speed_hz", "spectral_centroid_hz", "harmonic_2x_ratio"]].mean().reindex(CLASSES)
    print("Mean feature values by class:")
    print(summary.round(4).to_string())
    print(f"\nSaved 10 figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
