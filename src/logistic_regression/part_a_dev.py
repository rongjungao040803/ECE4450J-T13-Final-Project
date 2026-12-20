import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


WORK_DIR = Path(__file__).resolve().parent
FOLD_ROOT = (
    WORK_DIR.parent / "ECE4450J-T13-Final-Project"
    / "data" / "preprocessed" / "3-fold"
)
C_GRID = (0.01, 0.1, 1.0, 10.0)
ACCEPTANCE_TARGETS = (0.90, 0.95, 0.98)


def load_split(directory, suffix, known_classes):
    X = np.loadtxt(directory / f"X_{suffix}.txt", ndmin=2)
    y = np.loadtxt(directory / f"y_{suffix}.txt", dtype=int, ndmin=1)
    subjects = np.loadtxt(
        directory / f"subject_id_{suffix}.txt", dtype=int, ndmin=1
    )
    if X.shape != (len(y), 561) or len(subjects) != len(y):
        raise ValueError(f"Feature, label, or subject count mismatch in {directory}")
    if set(y) != set(known_classes):
        raise ValueError(f"Expected exactly the 11 known classes in {directory}")
    return X, y, set(subjects)


def tune_and_calibrate(withheld_id):
    loco_dirs = sorted(FOLD_ROOT.glob(f"LOCO{withheld_id}-*"))
    if len(loco_dirs) != 1:
        raise ValueError(f"Expected one published LOCO folder for activity {withheld_id}")

    loco_dir = loco_dirs[0]
    known_classes = [activity for activity in range(1, 13) if activity != withheld_id]
    fold_scores = {C: [] for C in C_GRID}
    novelty_scores = {C: [] for C in C_GRID}
    seen_validation_subjects = set()

    print(f"Calibrating {loco_dir.name} on three validation folds", flush=True)
    for fold_number in (1, 2, 3):
        fold = loco_dir / f"fold_{fold_number}"
        X_train, y_train, train_subjects = load_split(
            fold / "Train", "train", known_classes
        )
        X_val, y_val, val_subjects = load_split(
            fold / "Validation", "val", known_classes
        )
        if train_subjects & val_subjects or seen_validation_subjects & val_subjects:
            raise ValueError(f"Subject overlap in {fold}")
        seen_validation_subjects.update(val_subjects)

        for C in C_GRID:
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=C, solver="lbfgs", max_iter=2000),
            )
            model.fit(X_train, y_train)
            probabilities = model.predict_proba(X_val)
            predictions = model.classes_[probabilities.argmax(axis=1)]
            score = f1_score(y_val, predictions, labels=known_classes, average="macro")
            fold_scores[C].append(float(score))
            novelty_scores[C].append(1.0 - probabilities.max(axis=1))
            print(f"  Fold {fold_number}, C={C:g}: macro-F1={score:.4f}", flush=True)

    means = {C: float(np.mean(fold_scores[C])) for C in C_GRID}
    selected_C = max(C_GRID, key=lambda C: (means[C], -C))
    selected_novelty = np.concatenate(novelty_scores[selected_C])

    thresholds = []
    for target in ACCEPTANCE_TARGETS:
        threshold = float(np.quantile(selected_novelty, target))
        thresholds.append({
            "target_known_acceptance": target,
            "novelty_threshold": threshold,
            "observed_validation_acceptance": float(np.mean(selected_novelty <= threshold)),
        })

    summary = {
        "loco_run": loco_dir.name,
        "withheld_activity_id": withheld_id,
        "validation_folds": 3,
        "cv_results": [
            {"C": C, "fold_macro_f1": fold_scores[C], "mean_macro_f1": means[C]}
            for C in C_GRID
        ],
        "selected_C": selected_C,
        "calibration_windows": len(selected_novelty),
        "thresholds": thresholds,
    }
    output = WORK_DIR / "results" / "dev" / f"unknown_{withheld_id:02d}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\nSelected C={selected_C:g}; mean validation macro-F1={means[selected_C]:.4f}")
    for result in thresholds:
        print(
            f"  Target {result['target_known_acceptance']:.0%}: "
            f"threshold={result['novelty_threshold']:.6f}, "
            f"observed validation acceptance={result['observed_validation_acceptance']:.2%}"
        )
    print(f"Saved {output.relative_to(WORK_DIR)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("withheld_id", type=int, choices=range(1, 13))
    tune_and_calibrate(parser.parse_args().withheld_id)
