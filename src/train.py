"""Phase 5 & 6: Model Training and Evaluation (Baseline, StratifiedKFold, GroupKFold)."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold

PROJ_DIR = Path(r"D:\Torodo\loom-fault-classifier")
OUT_DIR = PROJ_DIR / "outputs"
RES_DIR = PROJ_DIR / "results"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["normal", "bearing_wear", "belt_slip", "misalignment"]
META_COLS = ["recording_id", "loom_id", "hall", "sample_rate_hz", "label"]


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLS]


def build_rf() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def eval_cv(model_fn, X: np.ndarray, y: np.ndarray, cv, groups=None):
    oof_pred = np.empty(len(y), dtype=object)
    oof_proba = np.zeros((len(y), len(CLASSES)), dtype=float)
    fold_f1s = []
    fold_accs = []

    splits = cv.split(X, y, groups) if groups is not None else cv.split(X, y)
    for train_idx, test_idx in splits:
        clf = model_fn()
        clf.fit(X[train_idx], y[train_idx])
        preds = clf.predict(X[test_idx])
        oof_pred[test_idx] = preds
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X[test_idx])
            # Align columns to CLASSES
            class_to_idx = {c: i for i, c in enumerate(clf.classes_)}
            for j, c in enumerate(CLASSES):
                if c in class_to_idx:
                    oof_proba[test_idx, j] = probs[:, class_to_idx[c]]
        fold_f1s.append(f1_score(y[test_idx], preds, average="macro", zero_division=0))
        fold_accs.append(accuracy_score(y[test_idx], preds))

    metrics = {
        "accuracy": float(accuracy_score(y, oof_pred)),
        "macro_precision": float(precision_score(y, oof_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y, oof_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y, oof_pred, average="macro", zero_division=0)),
        "fold_macro_f1_mean": float(np.mean(fold_f1s)),
        "fold_macro_f1_std": float(np.std(fold_f1s)),
        "fold_acc_mean": float(np.mean(fold_accs)),
        "fold_acc_std": float(np.std(fold_accs)),
    }
    return metrics, oof_pred, oof_proba


def save_cm(y_true, y_pred, title: str, out_path: Path):
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(title)
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    df = pd.read_csv(OUT_DIR / "features.csv")
    feat_cols = get_feature_cols(df)
    X = df[feat_cols].values
    y = df["label"].values
    groups = df["loom_id"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gkf = GroupKFold(n_splits=4)

    base_metrics, base_pred, _ = eval_cv(
        lambda: DummyClassifier(strategy="most_frequent"), X, y, skf
    )
    strat_metrics, strat_pred, strat_proba = eval_cv(build_rf, X, y, skf)
    grp_metrics, grp_pred, grp_proba = eval_cv(build_rf, X, y, gkf, groups=groups)

    comp_df = pd.DataFrame([
        {"model": "Majority-Class Baseline (StratifiedKFold-5)", **base_metrics},
        {"model": "Random Forest (Scheme A: StratifiedKFold-5)", **strat_metrics},
        {"model": "Random Forest (Scheme B: GroupKFold-4, groups=loom_id)", **grp_metrics},
    ])
    comp_df.to_csv(RES_DIR / "model_comparison.csv", index=False)
    print("Model Comparison:")
    print(comp_df[["model", "accuracy", "macro_f1", "fold_macro_f1_mean", "fold_macro_f1_std"]].to_string(index=False))

    # Save confusion matrices
    save_cm(y, strat_pred, "Confusion Matrix — Scheme A (StratifiedKFold-5)", FIG_DIR / "confusion_matrix_stratified.png")
    save_cm(y, grp_pred, "Confusion Matrix — Scheme B (GroupKFold-4, Unseen Looms)", FIG_DIR / "confusion_matrix_grouped.png")

    # Save classification reports
    rep_strat = classification_report(y, strat_pred, labels=CLASSES, digits=4, zero_division=0)
    rep_grp = classification_report(y, grp_pred, labels=CLASSES, digits=4, zero_division=0)
    report_text = (
        "=== Scheme A: Random Forest (StratifiedKFold, n_splits=5, shuffle=True, random_state=42) ===\n"
        + rep_strat
        + "\n=== Scheme B: Random Forest (GroupKFold, n_splits=4, groups=loom_id) ===\n"
        + rep_grp
    )
    (RES_DIR / "classification_report.txt").write_text(report_text, encoding="utf-8")
    print("\n" + report_text)

    # Save Scheme B OOF predictions for Phase 8 Error Analysis
    oof_df = df[["recording_id", "loom_id", "hall", "sample_rate_hz", "label"]].copy()
    oof_df["predicted_label"] = grp_pred
    oof_df["correct"] = oof_df["label"] == oof_df["predicted_label"]
    for j, c in enumerate(CLASSES):
        oof_df[f"prob_{c}"] = grp_proba[:, j]
    oof_df["pred_confidence"] = np.max(grp_proba, axis=1)
    oof_df.to_csv(OUT_DIR / "oof_predictions_grouped.csv", index=False)


if __name__ == "__main__":
    main()
