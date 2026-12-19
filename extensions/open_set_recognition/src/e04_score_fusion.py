from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path.cwd()
EXT = ROOT / "extensions/open_set_recognition"

OUT = EXT / "results/04_hybrid_recognition"

A = EXT / "results/02_alternative_novelty_scores/model_cache"
B = ROOT / "results/pooled_knn_lr"
C = OUT / "ocsvm_cache"

TARGETS = [0.90, 0.95, 0.98]

audit = pd.read_csv(C / "reproduction_audit.csv")

assert len(audit) == 36
assert audit["rejection_agreement"].min() >= 0.999
assert audit["threshold_abs_difference"].max() <= 1e-4
assert audit["max_score_abs_difference"].max() <= 1e-4

COMBINATIONS = [
    ("msp", "knn"),
    ("msp", "ocsvm"),
    ("knn", "ocsvm"),
    ("msp", "knn", "ocsvm"),
    ("entropy", "knn"),
    ("mahalanobis", "knn"),
    ("entropy", "mahalanobis"),
    ("entropy", "mahalanobis", "knn"),
    ("entropy", "mahalanobis", "ocsvm"),
    ("entropy", "mahalanobis", "knn", "ocsvm"),
]

SINGLE = [
    "msp",
    "entropy",
    "mahalanobis",
    "knn",
    "ocsvm",
]


def percentile(reference, values):
    reference = np.sort(
        np.asarray(reference, dtype=float)
    )

    values = np.asarray(values, dtype=float)

    assert np.isfinite(reference).all()
    assert np.isfinite(values).all()

    return (
        np.searchsorted(
            reference, values, side="right"
        ) / len(reference)
    )


def check_alignment(left, right, columns):
    for column in columns:
        np.testing.assert_array_equal(
            left[column], right[column]
        )


rows = []
predictions = []

for unknown in range(1, 13):
    print(f"LOCO {unknown:02d}", flush=True)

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

    bt = bt.loc[
        np.isclose(
            bt["target_known_acceptance"], 0.95
        )
    ].sort_values("test_row_index")

    co = pd.read_csv(
        C / f"unknown_{unknown:02d}_oof.csv"
    ).sort_values("row_index")

    ct = pd.read_csv(
        C / f"unknown_{unknown:02d}_test.csv"
    ).sort_values("test_row_index")

    for other in [bo, co]:
        check_alignment(
            ao, other,
            [
                "row_index",
                "subject_id",
                "true_activity_id",
                "fold",
            ]
        )

    for other in [bt, ct]:
        check_alignment(
            at, other,
            [
                "test_row_index",
                "subject_id",
                "true_activity_id",
            ]
        )

    oof = {
        "msp": ao["msp"].to_numpy(),
        "entropy": ao["entropy"].to_numpy(),
        "mahalanobis": ao["mahalanobis"].to_numpy(),
        "knn": bo["novelty_score"].to_numpy(),
        "ocsvm": co["novelty_score"].to_numpy(),
    }

    test = {
        "msp": at["msp"].to_numpy(),
        "entropy": at["entropy"].to_numpy(),
        "mahalanobis": at["mahalanobis"].to_numpy(),
        "knn": bt["novelty_score"].to_numpy(),
        "ocsvm": ct["novelty_score"].to_numpy(),
    }

    op = {
        name: percentile(oof[name], oof[name])
        for name in SINGLE
    }

    tp = {
        name: percentile(oof[name], test[name])
        for name in SINGLE
    }

    candidates = {
        name: (oof[name], test[name])
        for name in SINGLE
    }

    for combo in COMBINATIONS:
        o = np.column_stack([
            op[name] for name in combo
        ])

        t = np.column_stack([
            tp[name] for name in combo
        ])

        name = "+".join(combo)

        candidates[name + "_mean"] = (
            o.mean(axis=1),
            t.mean(axis=1),
        )

        candidates[name + "_max"] = (
            o.max(axis=1),
            t.max(axis=1),
        )

    activity = at["true_activity_id"].to_numpy()
    classifier = at["closed_prediction"].to_numpy()

    known = activity != unknown
    truth = np.where(known, activity, 0)

    labels = [
        c for c in range(1, 13)
        if c != unknown
    ]

    for name, (calibration, scores) in candidates.items():
        auroc = roc_auc_score(~known, scores)

        for target in TARGETS:
            threshold = np.quantile(
                calibration, target
            )

            rejected = scores > threshold

            prediction = np.where(
                rejected, 0, classifier
            )

            rows.append({
                "method": name,
                "unknown_class": unknown,
                "target": target,
                "threshold": threshold,
                "oof_acceptance":
                    np.mean(calibration <= threshold),
                "known_acceptance":
                    np.mean(~rejected[known]),
                "unknown_recall":
                    np.mean(rejected[~known]),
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
                "auroc": auroc,
            })

            predictions.append(pd.DataFrame({
                "method": name,
                "unknown_class": unknown,
                "target": target,
                "test_row_index":
                    at["test_row_index"].to_numpy(),
                "subject_id":
                    at["subject_id"].to_numpy(),
                "true_activity_id": activity,
                "evaluation_label_id": truth,
                "predicted_label_id": prediction,
                "novelty_score": scores,
                "threshold": threshold,
                "was_rejected": rejected,
            }))

metrics = pd.DataFrame(rows)

assert len(metrics) == 12 * 25 * 3

fields = [
    "oof_acceptance",
    "known_acceptance",
    "unknown_recall",
    "known_macro_f1",
    "open_macro_f1",
    "auroc",
]

summary = (
    metrics.groupby(["method", "target"])[fields]
    .mean()
    .reset_index()
)

primary = summary.loc[
    np.isclose(summary["target"], 0.95)
].sort_values(
    "open_macro_f1", ascending=False
)

metrics.to_csv(
    OUT / "fusion_loco_metrics.csv",
    index=False
)

summary.to_csv(
    OUT / "fusion_summary.csv",
    index=False
)

primary.to_csv(
    OUT / "fusion_primary_summary.csv",
    index=False
)

pd.concat(
    predictions, ignore_index=True
).to_csv(
    OUT / "fusion_predictions.csv.gz",
    index=False,
    compression="gzip"
)

config = {
    "classifier": "Frozen Part A logistic regression",
    "normalization": "Known OOF empirical CDF",
    "aggregation": ["mean", "max"],
    "combinations": COMBINATIONS,
    "targets": TARGETS,
    "selection": "Fixed exploratory comparisons",
    "test_used_for_calibration": False,
}

(OUT / "fusion_config.json").write_text(
    json.dumps(config, indent=2) + "\n"
)

print("\nPRIMARY FUSION RESULTS")
print(primary.round(4).to_string(index=False))

print("\nALL FUSION RESULTS")
print(summary.round(4).to_string(index=False))

print("\nE4.2: COMPLETE")
