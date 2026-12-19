from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path.cwd()
EXT = ROOT / "extensions/open_set_recognition"
OUT = EXT / "results/04_hybrid_recognition"
CACHE = (
    EXT / "results/02_alternative_novelty_scores"
    / "model_cache"
)

OUT.mkdir(parents=True, exist_ok=True)

METHODS = {
    "A": "logistic_regression",
    "B": "pooled_knn_lr",
    "C": "one_class_svm",
}

TARGETS = [0.90, 0.95, 0.98]

rows = []
prediction_rows = []

for unknown in range(1, 13):
    print(f"LOCO {unknown:02d}", flush=True)

    data = {
        method: pd.read_csv(
            ROOT / "results" / directory
            / "predictions"
            / f"unknown_{unknown:02d}.csv"
        )
        for method, directory in METHODS.items()
    }

    cached = pd.read_csv(
        CACHE / f"unknown_{unknown:02d}_test.csv"
    ).sort_values("test_row_index")

    classifier = cached[
        "closed_prediction"
    ].to_numpy()

    original = cached[
        "true_activity_id"
    ].to_numpy()

    subjects = cached[
        "subject_id"
    ].to_numpy()

    known = original != unknown
    truth = np.where(known, original, 0)

    labels = [
        c for c in range(1, 13)
        if c != unknown
    ]

    for target in TARGETS:
        for detector, frame in data.items():
            d = frame.loc[
                np.isclose(
                    frame[
                        "target_known_acceptance"
                    ].fillna(-1),
                    target
                )
            ].rename(
                columns={"sample_index": "test_row_index"}
            ).sort_values("test_row_index")

            np.testing.assert_array_equal(
                d["test_row_index"],
                cached["test_row_index"]
            )

            np.testing.assert_array_equal(
                d["true_activity_id"],
                original
            )

            np.testing.assert_array_equal(
                d["subject_id"],
                subjects
            )

            if "predicted_label_id" in d.columns:
                original_prediction = d[
                    "predicted_label_id"
                ].to_numpy(dtype=int)

            elif "predicted_activity_id" in d.columns:
                original_prediction = d[
                    "predicted_activity_id"
                ].to_numpy(dtype=int)

            else:
                def normalize(name):
                    return "".join(
                        c for c in str(name).lower()
                        if c.isalnum()
                    )

                label_map = {
                    normalize(name): int(activity)
                    for name, activity in zip(
                        d["true_activity_name"],
                        d["true_activity_id"]
                    )
                }

                label_map["unknown"] = 0

                original_prediction = (
                    d["predicted_label"]
                    .map(normalize)
                    .map(label_map)
                )

                assert original_prediction.notna().all()
                original_prediction = (
                    original_prediction.to_numpy(dtype=int)
                )

            assert np.array_equal(
                original_prediction == 0,
                d["was_rejected"].to_numpy(dtype=bool)
            )

            assert set(original_prediction).issubset(
                {0, *labels}
            )

            rejected = original_prediction == 0

            hybrid = np.where(
                rejected, 0, classifier
            )

            for name, prediction in [
                (
                    f"Original_{detector}",
                    original_prediction
                ),
                (
                    f"A_classifier_{detector}_gate",
                    hybrid
                ),
            ]:
                row = {
                    "method": name,
                    "unknown_class": unknown,
                    "target": target,
                    "known_acceptance":
                        np.mean(prediction[known] != 0),
                    "unknown_recall":
                        np.mean(prediction[~known] == 0),
                    "known_macro_f1":
                        f1_score(
                            truth, prediction,
                            labels=labels,
                            average="macro",
                            zero_division=0
                        ),
                    "open_macro_f1":
                        f1_score(
                            truth, prediction,
                            labels=[0] + labels,
                            average="macro",
                            zero_division=0
                        ),
                    "accepted_known_accuracy":
                        np.mean(
                            prediction[
                                known & ~rejected
                            ] == truth[
                                known & ~rejected
                            ]
                        ),
                }

                rows.append(row)

                if name.startswith("A_classifier"):
                    prediction_rows.append(
                        pd.DataFrame({
                            "method": name,
                            "unknown_class": unknown,
                            "target": target,
                            "test_row_index":
                                cached["test_row_index"],
                            "subject_id": subjects,
                            "true_activity_id": original,
                            "evaluation_label_id": truth,
                            "predicted_label_id": prediction,
                            "was_rejected": rejected,
                        })
                    )

metrics = pd.DataFrame(rows)

summary = (
    metrics.groupby(["method", "target"])
    .mean(numeric_only=True)
    .drop(columns="unknown_class")
    .reset_index()
)

# Verify that replacing the classifier does not
# change the detector's acceptance decisions.
for detector in METHODS:
    original = summary.loc[
        summary["method"] == f"Original_{detector}"
    ].sort_values("target")

    hybrid = summary.loc[
        summary["method"] ==
        f"A_classifier_{detector}_gate"
    ].sort_values("target")

    for field in [
        "known_acceptance",
        "unknown_recall",
    ]:
        np.testing.assert_allclose(
            original[field],
            hybrid[field],
            atol=1e-12
        )

metrics.to_csv(
    OUT / "hybrid_loco_metrics.csv",
    index=False
)

summary.to_csv(
    OUT / "hybrid_summary.csv",
    index=False
)

pd.concat(
    prediction_rows,
    ignore_index=True
).to_csv(
    OUT / "hybrid_predictions.csv.gz",
    index=False,
    compression="gzip"
)

print("\nALL HYBRID RESULTS")

print(
    summary.round(4)
    .to_string(index=False)
)

print("\nPRIMARY HYBRID RESULTS")

print(
    summary.loc[
        np.isclose(summary["target"], 0.95)
    ].sort_values(
        "open_macro_f1",
        ascending=False
    ).round(4).to_string(index=False)
)

print("\nE4.1: COMPLETE")
