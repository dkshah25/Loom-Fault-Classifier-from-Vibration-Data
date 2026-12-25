"""Phase 8 & 9: Error Analysis (15 recordings) and Model Interpretability."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

from train import build_rf, get_feature_cols

PROJ_DIR = Path(r"D:\Torodo\loom-fault-classifier")
OUT_DIR = PROJ_DIR / "outputs"
FIG_DIR = PROJ_DIR / "results" / "figures"


def main():
    df_feat = pd.read_csv(OUT_DIR / "features.csv")
    df_oof = pd.read_csv(OUT_DIR / "oof_predictions_grouped.csv")
    feat_cols = get_feature_cols(df_feat)

    # Phase 9: Feature Importance (RF Gini + Permutation Importance)
    X = df_feat[feat_cols].values
    y = df_feat["label"].values
    clf = build_rf()
    clf.fit(X, y)

    rf_imp = clf.feature_importances_
    perm = permutation_importance(clf, X, y, n_repeats=20, random_state=42, scoring="f1_macro", n_jobs=-1)

    imp_df = pd.DataFrame({
        "feature": feat_cols,
        "rf_importance": rf_imp,
        "perm_importance_mean": perm.importances_mean,
        "perm_importance_std": perm.importances_std,
    }).sort_values("rf_importance", ascending=False)

    imp_df.to_csv(OUT_DIR / "feature_importance.csv", index=False)
    print("Top 10 Features by Random Forest Importance:")
    print(imp_df.head(10).to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 5))
    imp_sorted = imp_df.sort_values("rf_importance", ascending=True)
    ax.barh(imp_sorted["feature"], imp_sorted["rf_importance"], color="#1f77b4", alpha=0.85)
    ax.set_xlabel("Random Forest Gini Importance")
    ax.set_title("Feature Importance for Loom Fault Classification")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    # Phase 8: Error Analysis (15 recordings: all misclassified + least-confident correct)
    merged = df_oof.merge(df_feat[["recording_id"] + feat_cols], on="recording_id", how="left")
    wrong = merged[~merged["correct"]].sort_values("pred_confidence", ascending=True)
    right_uncertain = merged[merged["correct"]].sort_values("pred_confidence", ascending=True)

    n_wrong = len(wrong)
    n_need = max(0, 15 - n_wrong)
    selected = pd.concat([wrong, right_uncertain.head(n_need)], ignore_index=True)

    print(f"\nSelected {len(selected)} recordings for Error Analysis ({n_wrong} misclassified + {n_need} least-confident correct):")
    cols_show = [
        "recording_id", "loom_id", "sample_rate_hz", "label", "predicted_label",
        "pred_confidence", "rms_g", "peak_g", "crest_factor", "running_speed_hz",
        "spectral_centroid_hz", "band_0_50_share", "band_500_1000_share",
    ]
    print(selected[cols_show].round(4).to_string(index=False))
    selected.to_csv(OUT_DIR / "error_analysis_15.csv", index=False)


if __name__ == "__main__":
    main()
