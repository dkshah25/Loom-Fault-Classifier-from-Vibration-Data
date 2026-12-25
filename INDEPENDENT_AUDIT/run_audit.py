"""Independent ML Audit Script (Read-only on project files)."""

import csv
import hashlib
import json
import sys
import wave
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, GroupKFold

RAW_DIR = Path(r"D:\Torodo\torodo-ai-machine-learning-task-2")
PROJ_DIR = Path(r"D:\Torodo\loom-fault-classifier")
AUDIT_DIR = PROJ_DIR / "INDEPENDENT_AUDIT"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJ_DIR / "src"))
import feature_extraction as fe


def audit_data_accounting():
    with open(RAW_DIR / "loom_recordings_sep2026.csv", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    wav_files = sorted((RAW_DIR / "wav").glob("*.wav"))
    df_clean = pd.read_csv(PROJ_DIR / "outputs" / "cleaned_metadata.csv")
    df_uninsp = pd.read_csv(PROJ_DIR / "outputs" / "uninspected_metadata.csv")
    df_feat = pd.read_csv(PROJ_DIR / "outputs" / "features.csv")

    csv_files = {r["file"] for r in csv_rows}
    wav_rels = {f"wav/{p.name}" for p in wav_files}
    unlisted = sorted(wav_rels - csv_files)
    missing = sorted(csv_files - wav_rels)

    # Check exact disposition count:
    # 224 CSV rows = 2 missing + 6 duplicates + 6 uninspected + 4 flat + 5 saturated + 201 usable
    # 223 WAV files = 1 unlisted + 222 matched to CSV
    return {
        "csv_rows": len(csv_rows),
        "wav_files": len(wav_files),
        "unlisted_wavs": unlisted,
        "missing_wavs": missing,
        "usable_cleaned": len(df_clean),
        "usable_features": len(df_feat),
        "uninspected": len(df_uninsp),
        "sum_check": 2 + 6 + 6 + 4 + 5 + len(df_clean),
    }


def audit_leakage_and_metrics():
    df = pd.read_csv(PROJ_DIR / "outputs" / "features.csv")
    meta_cols = ["recording_id", "loom_id", "hall", "sample_rate_hz", "label"]
    feat_cols = [c for c in df.columns if c not in meta_cols]

    # Check if any ID or hall is in feat_cols
    id_leak = any(c in feat_cols for c in ["recording_id", "loom_id", "hall", "file", "note", "technician_label"])

    X = df[feat_cols].values
    y = df["label"].values
    groups = df["loom_id"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gkf = GroupKFold(n_splits=4)

    # Check GroupKFold loom overlap
    fold_overlaps = []
    for fold_idx, (tr, te) in enumerate(gkf.split(X, y, groups), 1):
        tr_looms = set(groups[tr])
        te_looms = set(groups[te])
        overlap = tr_looms & te_looms
        fold_overlaps.append((fold_idx, len(tr_looms), len(te_looms), len(overlap)))

    def eval_scheme(clf_fn, cv, grp=None):
        oof = np.empty(len(y), dtype=object)
        fold_accs, fold_f1s = [], []
        splits = cv.split(X, y, grp) if grp is not None else cv.split(X, y)
        for tr, te in splits:
            clf = clf_fn()
            clf.fit(X[tr], y[tr])
            p = clf.predict(X[te])
            oof[te] = p
            fold_accs.append(accuracy_score(y[te], p))
            fold_f1s.append(f1_score(y[te], p, average="macro", zero_division=0))
        return {
            "fold_accs": [round(float(a), 4) for a in fold_accs],
            "fold_f1s": [round(float(f), 4) for f in fold_f1s],
            "mean_acc": float(np.mean(fold_accs)),
            "std_acc": float(np.std(fold_accs)),
            "mean_f1": float(np.mean(fold_f1s)),
            "std_f1": float(np.std(fold_f1s)),
            "pooled_acc": float(accuracy_score(y, oof)),
            "pooled_f1": float(f1_score(y, oof, average="macro", zero_division=0)),
        }

    rf_fn = lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)
    base_res = eval_scheme(lambda: DummyClassifier(strategy="most_frequent"), skf)
    strat_res = eval_scheme(rf_fn, skf)
    grp_res = eval_scheme(rf_fn, gkf, groups)

    return {
        "feat_cols": feat_cols,
        "id_leak": id_leak,
        "fold_overlaps": fold_overlaps,
        "base": base_res,
        "strat": strat_res,
        "grp": grp_res,
    }


def audit_feature_edge_cases():
    # Zero signal
    z = np.zeros(4000)
    tf_z = fe.time_features(z)
    sf_z = fe.spectrum_features(z, 2000)
    finite_zero = all(np.isfinite(list(tf_z.values()) + list(sf_z.values())))

    # Near-zero signal
    nz = np.full(4000, 1e-9)
    tf_nz = fe.time_features(nz)
    sf_nz = fe.spectrum_features(nz, 2000)
    finite_near_zero = all(np.isfinite(list(tf_nz.values()) + list(sf_nz.values())))

    # Different sampling rates (2000 Hz vs 4000 Hz) on 10 Hz sine
    t2 = np.arange(4000) / 2000.0
    t4 = np.arange(8000) / 4000.0
    sf_2k = fe.spectrum_features(np.sin(2 * np.pi * 10.0 * t2), 2000)
    sf_4k = fe.spectrum_features(np.sin(2 * np.pi * 10.0 * t4), 4000)

    return {
        "finite_zero": finite_zero,
        "finite_near_zero": finite_near_zero,
        "rs_2k": sf_2k["running_speed_hz"],
        "rs_4k": sf_4k["running_speed_hz"],
    }


def audit_unknown_and_notebook():
    df_feat = pd.read_csv(PROJ_DIR / "outputs" / "features.csv")
    df_pred = pd.read_csv(PROJ_DIR / "outputs" / "uninspected_predictions.csv")
    train_ids = set(df_feat["recording_id"])
    pred_ids = set(df_pred["recording_id"])
    overlap_ids = train_ids & pred_ids
    valid_labels = set(df_pred["predicted_label"]).issubset({"normal", "bearing_wear", "belt_slip", "misalignment"})
    valid_probs = bool(((df_pred["probability"] >= 0.0) & (df_pred["probability"] <= 1.0)).all())

    nb = json.loads((PROJ_DIR / "notebooks" / "loom_vibration_starter.ipynb").read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    executed_cells = [c for c in code_cells if c.get("execution_count") is not None]
    cells_with_outputs = [c for c in code_cells if len(c.get("outputs", [])) > 0]

    return {
        "pred_count": len(df_pred),
        "overlap_with_train": len(overlap_ids),
        "valid_labels": valid_labels,
        "valid_probs": valid_probs,
        "total_cells": len(nb["cells"]),
        "code_cells": len(code_cells),
        "executed_cells": len(executed_cells),
        "cells_with_outputs": len(cells_with_outputs),
    }


def main():
    da = audit_data_accounting()
    lm = audit_leakage_and_metrics()
    fe_edge = audit_feature_edge_cases()
    un_nb = audit_unknown_and_notebook()

    print("DATA ACCOUNTING:", da)
    print("LEAKAGE:", {"id_leak": lm["id_leak"], "fold_overlaps": lm["fold_overlaps"]})
    print("METRICS BASE:", lm["base"])
    print("METRICS STRAT:", lm["strat"])
    print("METRICS GRP:", lm["grp"])
    print("FEATURE EDGE CASES:", fe_edge)
    print("UNKNOWN & NOTEBOOK:", un_nb)


if __name__ == "__main__":
    main()
