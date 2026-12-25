"""Phase 7: Predict Uninspected (Unlabelled) Recordings."""

from pathlib import Path
import numpy as np
import pandas as pd

from train import build_rf, get_feature_cols

PROJ_DIR = Path(r"D:\Torodo\loom-fault-classifier")
OUT_DIR = PROJ_DIR / "outputs"


def main():
    df_train = pd.read_csv(OUT_DIR / "features.csv")
    df_uninsp = pd.read_csv(OUT_DIR / "uninspected_features.csv")

    feat_cols = get_feature_cols(df_train)
    X_train = df_train[feat_cols].values
    y_train = df_train["label"].values
    X_uninsp = df_uninsp[feat_cols].values

    clf = build_rf()
    clf.fit(X_train, y_train)

    preds = clf.predict(X_uninsp)
    probs = clf.predict_proba(X_uninsp)
    max_probs = np.max(probs, axis=1)

    out_df = pd.DataFrame({
        "recording_id": df_uninsp["recording_id"],
        "predicted_label": preds,
        "probability": np.round(max_probs, 4),
    })

    out_df.to_csv(OUT_DIR / "uninspected_predictions.csv", index=False)
    out_df.to_csv(OUT_DIR / "unexpected_predictions.csv", index=False)
    print("Uninspected recording predictions:")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
