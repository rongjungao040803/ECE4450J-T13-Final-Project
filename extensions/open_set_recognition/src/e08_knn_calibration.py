from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    roc_auc_score,
)

ROOT = Path.cwd()
EXT = ROOT / "extensions/open_set_recognition"

OUT = EXT / "results/08_knn_calibration"

A = EXT / "results/02_alternative_novelty_scores/model_cache"
B = ROOT / "results/pooled_knn_lr"

OUT.mkdir(parents=True, exist_ok=True)

TARGETS = [0.90, 0.95, 0.98]

MIN_SUPPORT = 30
SHRINKAGE = 100

METHODS = [
    "original_A",
    "original_B",
    "knn_global",
    "knn_conditional",
    "knn_regularized",
    "knn_balanced_global",
    "knn_balanced_regularized",
    "knn_conditional_percentile",
]


def normalize(name):
    return "".join(
        c for c in str(name).lower()
        if c.isalnum()
    )


def check_alignment(left, right, columns):
    for name in columns:
        np.testing.assert_array_equal(
            left[name], right[name]
        )


def ecdf(reference, values):
    return np.searchsorted(
        np.sort(reference),
        values,
        side="right"
    ) / len(reference)


def balanced_quantile(scores, labels, target):
    classes, counts = np.unique(
        labels, return_counts=True
    )

    lookup = dict(zip(classes, counts))

    weights = np.array([
        1.0 / lookup[c]
        for c in labels
    ])

    order = np.argsort(scores)

    cumulative = np.cumsum(
        weights[order]
    )

    cumulative /= cumulative[-1]

    index = np.searchsorted(
        cumulative, target,
        side="left"
    )

    return float(
        scores[order[
            min(index, len(scores) - 1)
        ]]
    )


def macro_acceptance(reject, labels):
    return float(np.mean([
        np.mean(~reject[labels == c])
        for c in np.unique(labels)
    ]))


def conditional_thresholds(
    oof_score,
    oof_pred,
    oof_true,
    classes,
    target,
    regularized,
    balanced,
):
    global_threshold = float(
        np.quantile(oof_score, target)
    )

    thresholds = {}

    for c in classes:
        local = oof_score[
            oof_pred == c
        ]

        n = len(local)

        if regularized and n > 0:
            weight = n / (
                n + SHRINKAGE
            )

            threshold = (
                weight * np.quantile(local, target)
                + (1 - weight) * global_threshold
            )

        elif not regularized and n >= MIN_SUPPORT:
            threshold = np.quantile(
                local, target
            )

        else:
            threshold = global_threshold

        thresholds[int(c)] = float(threshold)

    assigned = np.array([
        thresholds[c] for c in oof_pred
    ])

    residual = oof_score - assigned

    if balanced:
        offset = balanced_quantile(
            residual, oof_true, target
        )
    else:
        offset = np.quantile(
            residual, target
        )

    return {
        c: float(t + offset)
        for c, t in thresholds.items()
    }


def conditional_percentiles(
    reference, reference_pred,
    values, predicted,
):
    result = ecdf(reference, values)

    for c in np.unique(predicted):
        local = reference[
            reference_pred == c
        ]

        n = len(local)

        if n == 0:
            continue

        selected = predicted == c

        weight = n / (
            n + SHRINKAGE
        )

        result[selected] = (
            weight * ecdf(
                local, values[selected]
            )
            + (1 - weight)
            * result[selected]
        )

    return result


metrics = []
class_metrics = []
threshold_rows = []
parity_rows = []
prediction_frames = []

start = perf_counter()

for unknown in range(1, 13):
    print(f"\nLOCO {unknown:02d}", flush=True)

    ao = pd.read_csv(
        A / f"unknown_{unknown:02d}_oof.csv"
    ).sort_values("row_index")

    at = pd.read_csv(
        A / f"unknown_{unknown:02d}_test.csv"
    ).sort_values("test_row_index")

    bo = pd.read_csv(
        B / "oof" / f"unknown_{unknown:02d}.csv"
    ).sort_values("row_index")

    bt = pd.read_csv(
        B / "predictions"
        / f"unknown_{unknown:02d}.csv"
    )

    original_a = pd.read_csv(
        ROOT / "results/logistic_regression"
        / "predictions"
        / f"unknown_{unknown:02d}.csv"
    )

    check_alignment(
        ao, bo,
        [
            "row_index",
            "subject_id",
            "true_activity_id",
            "fold",
        ]
    )

    assert ao["row_index"].is_unique
    assert at["test_row_index"].is_unique

    np.testing.assert_array_equal(
        at["test_row_index"],
        np.arange(3162)
    )

    activity = at["true_activity_id"].to_numpy()
    subjects = at["subject_id"].to_numpy()

    classifier = at["closed_prediction"].to_numpy()

    oof_true = ao["true_activity_id"].to_numpy()
    oof_pred = ao["predicted_activity_id"].to_numpy()

    oof_score = bo["novelty_score"].to_numpy()

    assert np.isfinite(oof_score).all()
    assert unknown not in oof_true

    classes = np.array([
        c for c in range(1, 13)
        if c != unknown
    ])

    assert set(oof_true) == set(classes)
    assert np.isin(classifier, classes).all()
    assert np.isin(oof_pred, classes).all()
    assert not set(ao["subject_id"]) & set(subjects)

    known = activity != unknown

    truth = np.where(
        known, activity, 0
    )

    bt_primary = bt.loc[
        np.isclose(
            bt["target_known_acceptance"], 0.95
        )
    ].sort_values("test_row_index")

    check_alignment(
        at, bt_primary,
        [
            "test_row_index",
            "subject_id",
            "true_activity_id",
        ]
    )

    test_score = bt_primary[
        "novelty_score"
    ].to_numpy()

    assert np.isfinite(test_score).all()

    label_map = {
        normalize(name): int(c)
        for name, c in zip(
            bt_primary["true_activity_name"],
            activity
        )
    }

    label_map["unknown"] = 0

    oof_percentile = conditional_percentiles(
        oof_score, oof_pred,
        oof_score, oof_pred
    )

    test_percentile = conditional_percentiles(
        oof_score, oof_pred,
        test_score, classifier
    )

    for target in TARGETS:
        old_b = bt.loc[
            np.isclose(
                bt["target_known_acceptance"],
                target
            )
        ].sort_values("test_row_index")

        old_a = original_a.loc[
            np.isclose(
                original_a[
                    "target_known_acceptance"
                ].fillna(-1),
                target
            )
        ].sort_values("test_row_index")

        for frame in [old_a, old_b]:
            check_alignment(
                at, frame,
                [
                    "test_row_index",
                    "subject_id",
                    "true_activity_id",
                ]
            )

        np.testing.assert_allclose(
            old_b["novelty_score"],
            test_score,
            rtol=0,
            atol=1e-12
        )

        pred_a = old_a[
            "predicted_label_id"
        ].to_numpy(dtype=int)

        mapped = (
            old_b["predicted_label"]
            .map(normalize)
            .map(label_map)
        )

        assert mapped.notna().all()

        pred_b = mapped.to_numpy(dtype=int)

        assert np.isin(
            pred_b, [0, *classes]
        ).all()

        threshold_a = float(
            np.quantile(ao["msp"], target)
        )

        threshold_b = float(
            np.quantile(oof_score, target)
        )

        replay_a = np.where(
            at["msp"].to_numpy() > threshold_a,
            0,
            classifier
        )

        np.testing.assert_array_equal(
            replay_a, pred_a
        )

        np.testing.assert_array_equal(
            test_score > threshold_b,
            pred_b == 0
        )

        parity_rows.append({
            "unknown_class": unknown,
            "target": target,
            "A_prediction_agreement": 1.0,
            "B_rejection_agreement": 1.0,
        })

        candidates = {}

        # Store scores relative to the threshold.
        # Values above zero indicate rejection.
        candidates["original_A"] = (
            ao["msp"].to_numpy() - threshold_a,
            at["msp"].to_numpy() - threshold_a,
            pred_a
        )

        candidates["original_B"] = (
            oof_score - threshold_b,
            test_score - threshold_b,
            pred_b
        )

        candidates["knn_global"] = (
            oof_score - threshold_b,
            test_score - threshold_b,
            classifier
        )

        balanced = balanced_quantile(
            oof_score, oof_true, target
        )

        candidates["knn_balanced_global"] = (
            oof_score - balanced,
            test_score - balanced,
            classifier
        )

        for method, regularized, balanced in [
            ("knn_conditional", False, False),
            ("knn_regularized", True, False),
            ("knn_balanced_regularized", True, True),
        ]:
            thresholds = conditional_thresholds(
                oof_score,
                oof_pred,
                oof_true,
                classes,
                target,
                regularized,
                balanced
            )

            oof_threshold = np.array([
                thresholds[c]
                for c in oof_pred
            ])

            test_threshold = np.array([
                thresholds[c]
                for c in classifier
            ])

            candidates[method] = (
                oof_score - oof_threshold,
                test_score - test_threshold,
                classifier
            )

            for c, threshold in thresholds.items():
                threshold_rows.append({
                    "unknown_class": unknown,
                    "target": target,
                    "method": method,
                    "predicted_class": c,
                    "threshold": threshold,
                    "oof_support": int(
                        np.sum(oof_pred == c)
                    ),
                })

        percentile_threshold = np.quantile(
            oof_percentile, target
        )

        candidates[
            "knn_conditional_percentile"
        ] = (
            oof_percentile - percentile_threshold,
            test_percentile - percentile_threshold,
            classifier
        )

        assert set(candidates) == set(METHODS)

        for method in METHODS:
            calibration, novelty, base_pred = (
                candidates[method]
            )

            rejected = novelty > 0

            prediction = np.where(
                rejected, 0, base_pred
            )

            accepted_known = known & ~rejected

            assert np.isfinite(novelty).all()
            assert np.isfinite(calibration).all()

            np.testing.assert_array_equal(
                prediction == 0,
                rejected
            )

            row = {
                "method": method,
                "unknown_class": unknown,
                "target": target,

                "oof_acceptance":
                    np.mean(calibration <= 0),

                "oof_macro_acceptance":
                    macro_acceptance(
                        calibration > 0,
                        oof_true
                    ),

                "known_acceptance":
                    np.mean(~rejected[known]),

                "known_macro_acceptance":
                    macro_acceptance(
                        rejected[known],
                        activity[known]
                    ),

                "unknown_recall":
                    np.mean(rejected[~known]),

                "known_macro_f1":
                    f1_score(
                        truth, prediction,
                        labels=classes,
                        average="macro",
                        zero_division=0
                    ),

                "known_only_macro_f1":
                    f1_score(
                        truth[known],
                        prediction[known],
                        labels=classes,
                        average="macro",
                        zero_division=0
                    ),

                "open_macro_f1":
                    f1_score(
                        truth, prediction,
                        labels=[0, *classes],
                        average="macro",
                        zero_division=0
                    ),

                "accepted_known_accuracy":
                    np.mean(
                        prediction[accepted_known]
                        == truth[accepted_known]
                    ) if accepted_known.any()
                    else np.nan,

                "auroc":
                    roc_auc_score(
                        ~known, novelty
                    ),
            }

            metrics.append(row)

            # Attribute known-class errors.
            for c in classes:
                actual = activity == c
                predicted_c = prediction == c

                tp = np.sum(
                    actual & predicted_c
                )

                rejected_c = np.sum(
                    actual & rejected
                )

                misclassified = np.sum(
                    actual
                    & ~rejected
                    & ~predicted_c
                )

                fp_known = np.sum(
                    known & ~actual & predicted_c
                )

                fp_unknown = np.sum(
                    ~known & predicted_c
                )

                fn = rejected_c + misclassified

                support = int(actual.sum())

                assert tp + fn == support

                denominator = (
                    2 * tp + fp_known
                    + fp_unknown + fn
                )

                class_metrics.append({
                    "method": method,
                    "unknown_class": unknown,
                    "target": target,
                    "known_class": int(c),
                    "support": support,
                    "true_positive": int(tp),
                    "known_rejected": int(rejected_c),
                    "known_misclassified":
                        int(misclassified),
                    "false_positive_known":
                        int(fp_known),
                    "false_positive_unknown":
                        int(fp_unknown),
                    "acceptance":
                        1 - rejected_c / support,
                    "correct_recognition":
                        tp / support,
                    "class_f1":
                        2 * tp / denominator
                        if denominator else 0.0,
                })

            prediction_frames.append(pd.DataFrame({
                "method": method,
                "unknown_class": unknown,
                "target": target,
                "test_row_index": at["test_row_index"],
                "subject_id": subjects,
                "true_activity_id": activity,
                "predicted_activity_id": prediction,
                "adjusted_novelty": novelty,
                "was_rejected": rejected,
            }))

            if np.isclose(target, 0.95):
                print(
                    f"  {method:29s} "
                    f"KA={row['known_acceptance']:.4f} "
                    f"UR={row['unknown_recall']:.4f} "
                    f"F1={row['open_macro_f1']:.4f}",
                    flush=True
                )


metrics = pd.DataFrame(metrics)
classes_df = pd.DataFrame(class_metrics)
parity = pd.DataFrame(parity_rows)

assert len(metrics) == 12 * 3 * len(METHODS)
assert len(classes_df) == len(metrics) * 11
assert len(parity) == 36

fields = [
    "oof_acceptance",
    "oof_macro_acceptance",
    "known_acceptance",
    "known_macro_acceptance",
    "unknown_recall",
    "known_macro_f1",
    "known_only_macro_f1",
    "open_macro_f1",
    "accepted_known_accuracy",
    "auroc",
]

summary = (
    metrics.groupby(
        ["method", "target"]
    )[fields]
    .mean()
    .reset_index()
)

primary = summary.loc[
    np.isclose(summary["target"], 0.95)
]

class_primary = classes_df.loc[
    np.isclose(classes_df["target"], 0.95)
]

class_summary = (
    class_primary.groupby(
        ["method", "known_class"]
    ).agg(
        acceptance=("acceptance", "mean"),
        recognition=("correct_recognition", "mean"),
        class_f1=("class_f1", "mean"),
        known_rejected=("known_rejected", "sum"),
        known_misclassified=("known_misclassified", "sum"),
        false_positive_known=("false_positive_known", "sum"),
        false_positive_unknown=("false_positive_unknown", "sum"),
    ).reset_index()
)

metrics.to_csv(
    OUT / "loco_metrics.csv", index=False
)

summary.to_csv(
    OUT / "summary.csv", index=False
)

primary.to_csv(
    OUT / "primary_summary.csv", index=False
)

classes_df.to_csv(
    OUT / "known_class_metrics.csv", index=False
)

class_summary.to_csv(
    OUT / "known_class_summary.csv", index=False
)

pd.DataFrame(threshold_rows).to_csv(
    OUT / "class_thresholds.csv", index=False
)

parity.to_csv(
    OUT / "baseline_parity.csv", index=False
)

pd.concat(
    prediction_frames, ignore_index=True
).to_csv(
    OUT / "predictions.csv.gz",
    index=False,
    compression="gzip"
)

config = {
    "methods": METHODS,
    "targets": TARGETS,
    "minimum_class_support": MIN_SUPPORT,
    "shrinkage_strength": SHRINKAGE,
    "classifier_for_new_methods":
        "Frozen Part A logistic regression",
    "calibration_data": "Known training OOF only",
    "balanced_definition":
        "Equal total weight per true known activity",
    "conditional_assignment":
        "Predicted activity, never true test activity",
    "test_role": "Exploratory comparison",
}

(OUT / "run_config.json").write_text(
    json.dumps(config, indent=2) + "\n"
)

print("\nPRIMARY E8 RESULTS")

print(
    primary.sort_values(
        "open_macro_f1",
        ascending=False
    ).round(4).to_string(index=False)
)

print("\nKNOWN CLASS ERROR ANALYSIS")

print(
    class_summary.loc[
        class_summary["method"].isin([
            "original_A",
            "original_B",
            "knn_global",
        ])
    ].round(4).to_string(index=False)
)

print("\nRESULTS AT ALL TARGETS")

print(
    summary.round(4).to_string(index=False)
)

print("\nBaseline reproduction: PASS")
print("Evaluation rows:", len(metrics))
print("Elapsed seconds:", round(perf_counter() - start, 2))
print("E8: COMPLETE")
