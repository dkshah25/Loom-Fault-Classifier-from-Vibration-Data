# Model Card — Loom Fault Classifier (Tantuvi Textiles)

- **Model Type:** `RandomForestClassifier` (`n_estimators=200`, `min_samples_leaf=2`, `class_weight="balanced"`, `random_state=42`)
- **Task:** 4-class vibration fault classification (`normal`, `bearing_wear`, `belt_slip`, `misalignment`)
- **Training Data:** 201 usable 2-second mono WAV recordings across 24 looms (Halls A–C)
- **Evaluation:**
  - Scheme A (`StratifiedKFold`, 5 folds): Accuracy = 0.9851, Macro-F1 = 0.9804 (0.9797 ± 0.0170)
  - Scheme B (`GroupKFold`, 4 folds, `groups=loom_id`): Accuracy = 0.9403, Macro-F1 = 0.9266 (0.9330 ± 0.0407)
- **Intended Use:** Educational / ML engineering exercise only.
- **Ethical & Safety Notice:** All data is synthetic (created for Torodo; Tantuvi Textiles is fictional). **Not production-ready** and must **not** be used for real industrial safety or maintenance decisions.
