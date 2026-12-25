"""Build and execute notebooks/loom_vibration_starter.ipynb with all outputs visible."""

import base64
import io
import json
import contextlib
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ_DIR = Path(r"D:\Torodo\loom-fault-classifier")
NB_DIR = PROJ_DIR / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)
NB_PATH = NB_DIR / "loom_vibration_starter.ipynb"

CELLS = [
    ("markdown", "# Task 2: Loom Fault Classifier from Vibration Data\n\nTantuvi Textiles (fictional) — End-to-end vibration fault classification pipeline."),
    ("code", """import csv, hashlib, wave
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedKFold, GroupKFold

KIT = Path(r"D:\\Torodo\\torodo-ai-machine-learning-task-2")
COUNTS_PER_G = 4096.0
EPS = 1e-12
print("Kit path:", KIT.resolve())"""),
    ("markdown", "## 1. Loader (Fixed to read actual sample rate from WAV header)"),
    ("code", """def load_recording(path):
    \"\"\"Return the signal in g and the actual sample rate from the WAV header.\"\"\"
    with wave.open(str(path), 'rb') as w:
        fs = w.getframerate()
        raw = w.readframes(w.getnframes())
    counts = np.frombuffer(raw, dtype='<i2').astype(np.float64)
    return counts / COUNTS_PER_G, fs

rows = list(csv.DictReader(open(KIT / 'loom_recordings_sep2026.csv', encoding='utf-8')))
print(f"Loaded {len(rows)} CSV rows. Example:", rows[0]['recording_id'], rows[0]['loom_id'], rows[0]['technician_label'])"""),
    ("markdown", "## 2. Data Cleaning & Label Standardization (6 Rules from `field-notes.md`)"),
    ("code", """LABEL_MAP = {
    "normal": "normal", "Normal": "normal", "NORMAL": "normal", "ok - normal": "normal",
    "bearing_wear": "bearing_wear", "Bearing Wear": "bearing_wear", "bearing-wear": "bearing_wear", "bearing wear": "bearing_wear", "BRG WEAR": "bearing_wear",
    "belt_slip": "belt_slip", "Belt Slip": "belt_slip", "belt slip": "belt_slip", "belt slipping": "belt_slip",
    "misalignment": "misalignment", "Misalignment": "misalignment", "mis-alignment": "misalignment", "misaligned": "misalignment",
}

def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def has_consecutive_saturation(counts, min_run=3):
    sat = (counts == 32767) | (counts == -32768)
    run = 0
    for v in sat:
        run = run + 1 if v else 0
        if run >= min_run:
            return True
    return False

csv_files = {r['file'] for r in rows}
wav_files = sorted((KIT / 'wav').glob('*.wav'))
unlisted = [f"wav/{p.name}" for p in wav_files if f"wav/{p.name}" not in csv_files]
existing = [r for r in rows if (KIT / r['file']).exists()]
existing.sort(key=lambda r: r['recording_id'])

seen, dedup = {}, []
for r in existing:
    h = sha256_file(KIT / r['file'])
    if h not in seen:
        seen[h] = r['recording_id']
        dedup.append(r)

labelled, uninspected = [], []
for r in dedup:
    lbl = (r['technician_label'] or '').strip()
    if not lbl:
        uninspected.append(r)
    else:
        r['label'] = LABEL_MAP[lbl]
        labelled.append(r)

usable = []
for r in labelled:
    with wave.open(str(KIT / r['file']), 'rb') as w:
        counts = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2')
    if np.std(counts / COUNTS_PER_G) < 0.01 or has_consecutive_saturation(counts):
        continue
    usable.append(r)

print(f"Unlisted WAVs: {len(unlisted)}, Existing CSV: {len(existing)}, Deduped: {len(dedup)}")
print(f"Usable labelled: {len(usable)}, Uninspected: {len(uninspected)}")
print("Class counts:", pd.Series([r['label'] for r in usable]).value_counts().to_dict())"""),
    ("markdown", "## 3. Representative Waveforms & Spectra"),
    ("code", """CLASSES = ["normal", "bearing_wear", "belt_slip", "misalignment"]
fig, axes = plt.subplots(4, 2, figsize=(12, 8))
for i, c in enumerate(CLASSES):
    r = next(x for x in usable if x['label'] == c)
    x, fs = load_recording(KIT / r['file'])
    t = np.arange(len(x)) / fs
    spec = np.abs(np.fft.rfft((x - np.mean(x)) * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    axes[i, 0].plot(t, x, lw=0.6); axes[i, 0].set_title(f"{c} ({r['recording_id']}) Waveform"); axes[i, 0].set_ylabel("g")
    axes[i, 1].plot(freqs, spec, lw=0.6); axes[i, 1].set_title(f"{c} ({r['recording_id']}) Spectrum"); axes[i, 1].set_xlim(0, 1000)
axes[-1, 0].set_xlabel("Time (s)"); axes[-1, 1].set_xlabel("Frequency (Hz)")
plt.tight_layout(); plt.show()"""),
    ("markdown", "## 4. Feature Engineering & Sine-Wave Validation"),
    ("code", """def time_features(x):
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    crest = float(peak / max(rms, EPS))
    ptp = float(np.max(x) - np.min(x))
    c = x - np.mean(x)
    var = float(np.mean(c ** 2))
    kurt = float(np.mean(c ** 4) / (var ** 2) - 3.0) if var > EPS else 0.0
    return {"rms_g": rms, "peak_g": peak, "crest_factor": crest, "kurtosis": kurt, "peak_to_peak_g": ptp}

def spectrum_features(x, fs):
    n = len(x)
    mag = np.abs(np.fft.rfft((x - np.mean(x)) * np.hanning(n)))
    power = mag ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    tp = float(np.sum(power))
    m_rs = (freqs >= 5.0) & (freqs <= 40.0)
    rs = float(freqs[m_rs][int(np.argmax(mag[m_rs]))])
    centroid = float(np.sum(freqs * power) / max(tp, EPS))
    b0 = float(np.sum(power[(freqs >= 0) & (freqs < 50)]) / max(tp, EPS))
    b1 = float(np.sum(power[(freqs >= 50) & (freqs < 200)]) / max(tp, EPS))
    b2 = float(np.sum(power[(freqs >= 200) & (freqs < 500)]) / max(tp, EPS))
    b3 = float(np.sum(power[(freqs >= 500) & (freqs < 1000)]) / max(tp, EPS))
    pn = power / max(tp, EPS)
    pn = pn[pn > 0]
    ent = float(-np.sum(pn * np.log2(pn)) / max(np.log2(len(power)), EPS))
    e1 = float(np.sum(power[(freqs >= rs - 2) & (freqs <= rs + 2)]))
    e2 = float(np.sum(power[(freqs >= 2 * rs - 2) & (freqs <= 2 * rs + 2)]))
    h2 = float(e2 / max(e1, EPS))
    return {
        "running_speed_hz": rs, "spectral_centroid_hz": centroid,
        "band_0_50_share": b0, "band_50_200_share": b1, "band_200_500_share": b2, "band_500_1000_share": b3,
        "spectral_entropy": ent, "harmonic_2x_ratio": h2,
    }

# Sine-wave validation
t_s = np.arange(4000) / 2000.0
x_s = np.sin(2 * np.pi * 10.0 * t_s)
assert abs(time_features(x_s)["rms_g"] - 1 / np.sqrt(2)) < 1e-3
assert abs(spectrum_features(x_s, 2000)["running_speed_hz"] - 10.0) < 0.5
print("Sine-wave validation PASSED.")

records = []
for r in usable:
    x, fs = load_recording(KIT / r['file'])
    rec = {"recording_id": r['recording_id'], "loom_id": r['loom_id'], "hall": r['hall'], "sample_rate_hz": fs, "label": r['label']}
    rec.update(time_features(x)); rec.update(spectrum_features(x, fs))
    records.append(rec)
df_feat = pd.DataFrame(records)
print("Extracted features shape:", df_feat.shape)"""),
    ("markdown", "## 5. Model Training, Validation (Scheme A & Scheme B), and Uninspected Predictions"),
    ("code", """feat_cols = [c for c in df_feat.columns if c not in ("recording_id", "loom_id", "hall", "sample_rate_hz", "label")]
X = df_feat[feat_cols].values
y = df_feat["label"].values
groups = df_feat["loom_id"].values

def run_cv(clf_fn, cv, grp=None):
    oof = np.empty(len(y), dtype=object)
    f1s = []
    splits = cv.split(X, y, grp) if grp is not None else cv.split(X, y)
    for tr, te in splits:
        clf = clf_fn(); clf.fit(X[tr], y[tr])
        p = clf.predict(X[te]); oof[te] = p
        f1s.append(f1_score(y[te], p, average="macro", zero_division=0))
    return accuracy_score(y, oof), f1_score(y, oof, average="macro", zero_division=0), np.mean(f1s), np.std(f1s), oof

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
gkf = GroupKFold(n_splits=4)
rf_fn = lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)

b_acc, b_f1, b_fm, b_fs, _ = run_cv(lambda: DummyClassifier(strategy="most_frequent"), skf)
a_acc, a_f1, a_fm, a_fs, _ = run_cv(rf_fn, skf)
g_acc, g_f1, g_fm, g_fs, g_oof = run_cv(rf_fn, gkf, groups)

print(f"Baseline:  Acc={b_acc:.4f}, Macro-F1={b_f1:.4f} ({b_fm:.4f} +/- {b_fs:.4f})")
print(f"Scheme A:  Acc={a_acc:.4f}, Macro-F1={a_f1:.4f} ({a_fm:.4f} +/- {a_fs:.4f})")
print(f"Scheme B:  Acc={g_acc:.4f}, Macro-F1={g_f1:.4f} ({g_fm:.4f} +/- {g_fs:.4f})")

cm = confusion_matrix(y, g_oof, labels=CLASSES)
disp = ConfusionMatrixDisplay(cm, display_labels=CLASSES)
fig, ax = plt.subplots(figsize=(6, 5))
disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
ax.set_title("Scheme B (GroupKFold-4) Confusion Matrix")
plt.xticks(rotation=25, ha="right"); plt.tight_layout(); plt.show()

# Uninspected predictions
final_clf = rf_fn(); final_clf.fit(X, y)
un_recs = []
for r in uninspected:
    x, fs = load_recording(KIT / r['file'])
    rec = {"recording_id": r['recording_id']}
    rec.update(time_features(x)); rec.update(spectrum_features(x, fs))
    un_recs.append(rec)
df_un = pd.DataFrame(un_recs)
probs = final_clf.predict_proba(df_un[feat_cols].values)
df_pred = pd.DataFrame({
    "recording_id": df_un["recording_id"],
    "predicted_label": final_clf.predict(df_un[feat_cols].values),
    "probability": np.round(np.max(probs, axis=1), 4),
})
print("\\nUninspected Predictions:")
print(df_pred.to_string(index=False))"""),
]


def main():
    ns = {}
    nb_cells = []
    exec_count = 0

    for ctype, src in CELLS:
        if ctype == "markdown":
            nb_cells.append({
                "cell_type": "markdown",
                "metadata": {},
                "source": [line + "\n" for line in src.splitlines()],
            })
        else:
            exec_count += 1
            buf = io.StringIO()
            outputs = []
            # Intercept plt.show() to capture figures
            captured_figs = []
            orig_show = plt.show

            def custom_show(*args, **kwargs):
                for fignum in plt.get_fignums():
                    fig = plt.figure(fignum)
                    img_buf = io.BytesIO()
                    fig.savefig(img_buf, format="png", dpi=120, bbox_inches="tight")
                    img_buf.seek(0)
                    b64 = base64.b64encode(img_buf.read()).decode("ascii")
                    captured_figs.append(b64)
                    plt.close(fig)

            plt.show = custom_show
            try:
                with contextlib.redirect_stdout(buf):
                    exec(src, ns)
            finally:
                plt.show = orig_show

            text_out = buf.getvalue()
            if text_out:
                outputs.append({
                    "output_type": "stream",
                    "name": "stdout",
                    "text": [line + "\n" for line in text_out.splitlines()],
                })
            for b64 in captured_figs:
                outputs.append({
                    "output_type": "display_data",
                    "data": {"image/png": b64, "text/plain": ["<Figure>"]},
                    "metadata": {},
                })

            nb_cells.append({
                "cell_type": "code",
                "execution_count": exec_count,
                "metadata": {},
                "outputs": outputs,
                "source": [line + "\n" for line in src.splitlines()],
            })

    nb = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.14"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NB_PATH.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Executed {exec_count} code cells and saved {NB_PATH}")


if __name__ == "__main__":
    main()
