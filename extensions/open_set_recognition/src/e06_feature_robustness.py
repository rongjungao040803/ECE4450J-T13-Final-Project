from pathlib import Path
from time import perf_counter
import json

import joblib
import numpy as np
import pandas as pd

from scipy.spatial.distance import cdist
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.svm import OneClassSVM

ROOT = Path.cwd()
EXT = ROOT / "extensions/open_set_recognition"

RAW = ROOT.parent / "part_a_local/data/raw/HAPT"

FEATURES = (
    ROOT.parent
    / "final_project/results/subject_verification/features.txt"
)

A = (
    EXT / "results/02_alternative_novelty_scores"
    / "model_cache"
)

C = (
    EXT / "results/04_hybrid_recognition"
    / "ocsvm_cache"
)

OUT = EXT / "results/06_sensor_robustness"
OUT.mkdir(parents=True, exist_ok=True)

CFG = json.loads(
    (EXT / "configs/e06_feature_robustness.json").read_text()
)

TARGETS = CFG["targets"]
DETECTORS = CFG["detectors"]

FUSION = "entropy_mahalanobis_ocsvm_max"
MEMBERS = ["entropy", "mahalanobis", "ocsvm"]

threshold_table = pd.read_csv(
    EXT / "results/03_class_conditional_calibration"
    / "calibration_thresholds.csv"
)

baseline = pd.read_csv(
    EXT / "results/04_hybrid_recognition"
    / "fusion_loco_metrics.csv"
)

calibration_baseline = pd.read_csv(
    EXT / "results/03_class_conditional_calibration"
    / "all_loco_metrics.csv"
)


def load_split(split):
    suffix = split.lower()
    folder = RAW / split

    X = np.loadtxt(
        folder / f"X_{suffix}.txt"
    )

    y = np.loadtxt(
        folder / f"y_{suffix}.txt",
        dtype=int
    ).reshape(-1)

    subjects = np.loadtxt(
        folder / f"subject_id_{suffix}.txt",
        dtype=int
    ).reshape(-1)

    assert len(X) == len(y) == len(subjects)
    assert X.shape[1] == 561
    assert np.isfinite(X).all()

    return X, y, subjects


X, y, subjects = load_split("Train")
Xt, yt, st = load_split("Test")

assert X.shape == (7767, 561)
assert Xt.shape == (3162, 561)
assert not set(subjects) & set(st)

# Verify feature indices and preserve the mapping.
feature_rows = []

for line in FEATURES.read_text().splitlines():
    index, name = line.split(maxsplit=1)

    has_acc = "Acc" in name
    has_gyro = "Gyro" in name

    if has_acc and has_gyro:
        family = "combined"
    elif has_acc:
        family = "accelerometer"
    elif has_gyro:
        family = "gyroscope"
    else:
        family = "other"

    feature_rows.append({
        "index": int(index) - 1,
        "feature": name,
        "family": family,
    })

features = pd.DataFrame(feature_rows)

np.testing.assert_array_equal(
    features["index"],
    np.arange(561)
)

features.to_csv(
    OUT / "feature_mapping.csv",
    index=False
)

sensor_masks = {
    family: features.loc[
        features["family"] == family,
        "index"
    ].to_numpy(dtype=int)
    for family in CFG["sensor_masks"]
}

print("\nFEATURE GROUPS")
print(features["family"].value_counts())

print("\nOTHER OR COMBINED FEATURES")
print(
    features.loc[
        ~features["family"].isin(
            ["accelerometer", "gyroscope"]
        )
    ].to_string(index=False)
)


def percentile(reference, values):
    return np.searchsorted(
        np.sort(reference),
        values,
        side="right"
    ) / len(reference)


def get_thresholds(unknown, score, strategy, target):
    d = threshold_table.loc[
        (threshold_table["unknown_class"] == unknown)
        & (threshold_table["score"] == score)
        & (threshold_table["calibration"] == strategy)
        & np.isclose(
            threshold_table["target"], target
        )
    ]

    assert len(d) == 11

    return dict(zip(
        d["predicted_class"].astype(int),
        d["threshold"]
    ))


def build_conditions():
    yield "clean", 0.0, -1

    for level in CFG["gaussian_noise_std"]:
        for seed in CFG["random_seeds"]:
            yield "gaussian_noise", level, seed

    for level in CFG["random_mask_fraction"]:
        for seed in CFG["random_seeds"]:
            yield "random_mask", level, seed

    for family, indices in sensor_masks.items():
        yield (
            family + "_mask",
            len(indices) / 561,
            -1
        )


def corrupt(Z, condition, severity, seed):
    if condition == "clean":
        return Z.copy()

    result = Z.copy()

    if condition == "gaussian_noise":
        rng = np.random.default_rng(seed)

        result += severity * rng.standard_normal(
            Z.shape
        )

    elif condition == "random_mask":
        rng = np.random.default_rng(seed)

        # Same randomly selected feature columns
        # are masked for every test sample.
        order = rng.permutation(Z.shape[1])

        count = round(
            severity * Z.shape[1]
        )

        result[:, order[:count]] = 0.0

    elif condition.endswith("_mask"):
        family = condition.removesuffix("_mask")
        result[:, sensor_masks[family]] = 0.0

    else:
        raise ValueError(condition)

    assert np.isfinite(result).all()

    return result


def score_models(
    Z, classifier, bundle,
    svm_models, medians, scales,
    oof
):
    p = classifier.predict_proba(Z)

    predicted = classifier.classes_[
        p.argmax(axis=1)
    ]

    scores = {
        "msp": 1 - p.max(axis=1),

        "entropy": -np.sum(
            p * np.log(
                np.clip(p, 1e-15, 1)
            ),
            axis=1
        ),

        "mahalanobis": cdist(
            Z,
            bundle["centers"],
            metric="mahalanobis",
            VI=bundle["precision"]
        ).min(axis=1),
    }

    svm_raw = np.column_stack([
        model.decision_function(Z).reshape(-1)
        for model in svm_models
    ])

    scores["ocsvm"] = -(
        (svm_raw - medians) / scales
    ).max(axis=1)

    scores[FUSION] = np.column_stack([
        percentile(oof[name], scores[name])
        for name in MEMBERS
    ]).max(axis=1)

    for values in scores.values():
        assert np.isfinite(values).all()

    return predicted, scores


def evaluate(
    activity, predicted, scores,
    threshold, unknown, classes
):
    known = activity != unknown

    truth = np.where(
        known, activity, 0
    )

    rejected = scores > threshold

    prediction = np.where(
        rejected, 0, predicted
    )

    accepted_known = known & ~rejected

    return {
        "known_acceptance":
            np.mean(~rejected[known]),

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
                labels=[0] + classes.tolist(),
                average="macro",
                zero_division=0
            ),

        "closed_known_accuracy":
            np.mean(
                predicted[known] == activity[known]
            ),

        "accepted_known_accuracy":
            np.mean(
                prediction[accepted_known]
                == activity[accepted_known]
            ) if accepted_known.any() else np.nan,

        "auroc":
            roc_auc_score(~known, scores),
    }


metrics = []
audit = []
start = perf_counter()

conditions = list(build_conditions())

assert len(conditions) == 38

for unknown in CFG["unknown_classes"]:
    loco_start = perf_counter()

    print(
        f"\nLOCO {unknown:02d}",
        flush=True
    )

    bundle = joblib.load(
        A / f"unknown_{unknown:02d}_final.joblib"
    )

    scaler = bundle["lr"].named_steps[
        "standardscaler"
    ]

    classifier = bundle["lr"].named_steps[
        "logisticregression"
    ]

    classes = bundle["classes"]

    known_train = y != unknown

    Zk = scaler.transform(
        X[known_train]
    )

    Zt = scaler.transform(Xt)

    np.testing.assert_allclose(
        scaler.mean_,
        X[known_train].mean(axis=0),
        atol=1e-10,
        rtol=1e-10
    )

    # Reconstruct only the final OCSVM estimators.
    svm_models = []

    for c in classes:
        model = OneClassSVM(
            kernel="rbf",
            gamma="scale",
            nu=0.05
        )

        model.fit(
            Zk[y[known_train] == c]
        )

        svm_models.append(model)

    normalization = np.load(
        C / f"unknown_{unknown:02d}_scores.npz"
    )

    np.testing.assert_array_equal(
        normalization["classes"],
        classes
    )

    medians = normalization["medians"]
    scales = normalization["scales"]

    ao = pd.read_csv(
        A / f"unknown_{unknown:02d}_oof.csv"
    ).sort_values("row_index")

    co = pd.read_csv(
        C / f"unknown_{unknown:02d}_oof.csv"
    ).sort_values("row_index")

    for column in [
        "row_index", "subject_id",
        "true_activity_id", "fold"
    ]:
        np.testing.assert_array_equal(
            ao[column], co[column]
        )

    oof = {
        "msp": ao["msp"].to_numpy(),
        "entropy": ao["entropy"].to_numpy(),
        "mahalanobis": ao["mahalanobis"].to_numpy(),
        "ocsvm": co["novelty_score"].to_numpy(),
    }

    oof[FUSION] = np.column_stack([
        percentile(oof[name], oof[name])
        for name in MEMBERS
    ]).max(axis=1)

    at = pd.read_csv(
        A / f"unknown_{unknown:02d}_test.csv"
    ).sort_values("test_row_index")

    ct = pd.read_csv(
        C / f"unknown_{unknown:02d}_test.csv"
    ).sort_values("test_row_index")

    for frame in [at, ct]:
        np.testing.assert_array_equal(
            frame["test_row_index"],
            np.arange(len(yt))
        )

        np.testing.assert_array_equal(
            frame["true_activity_id"], yt
        )

        np.testing.assert_array_equal(
            frame["subject_id"], st
        )

    # Clean reproduction gate.
    clean_pred, clean_scores = score_models(
        Zt, classifier, bundle,
        svm_models, medians, scales,
        oof
    )

    np.testing.assert_array_equal(
        clean_pred,
        at["closed_prediction"]
    )

    for name in [
        "msp", "entropy", "mahalanobis", "ocsvm"
    ]:
        expected = (
            ct["novelty_score"].to_numpy()
            if name == "ocsvm"
            else at[name].to_numpy()
        )

        difference = np.max(
            np.abs(clean_scores[name] - expected)
        )

        assert difference <= 1e-4, (
            unknown, name, difference
        )

        audit.append({
            "unknown_class": unknown,
            "score": name,
            "max_absolute_difference": difference,
        })

    print(
        "  Clean score reproduction: PASS",
        flush=True
    )

    for condition, severity, seed in conditions:
        Z = corrupt(
            Zt, condition, severity, seed
        )

        if condition == "clean":
            predicted = clean_pred
            scores = clean_scores
        else:
            predicted, scores = score_models(
                Z, classifier, bundle,
                svm_models, medians, scales,
                oof
            )

        for detector in DETECTORS:
            for target in TARGETS:
                if detector == "entropy_regularized":
                    thresholds = get_thresholds(
                        unknown,
                        "entropy",
                        "regularized",
                        target
                    )

                    assigned = np.array([
                        thresholds[c]
                        for c in predicted
                    ])

                    novelty = (
                        scores["entropy"] - assigned
                    )

                    threshold = 0.0

                else:
                    novelty = scores[detector]

                    threshold = np.quantile(
                        oof[detector], target
                    )

                result = evaluate(
                    yt, predicted, novelty,
                    threshold, unknown, classes
                )

                metrics.append({
                    "unknown_class": unknown,
                    "condition": condition,
                    "severity": severity,
                    "seed": seed,
                    "detector": detector,
                    "target": target,
                    **result,
                })

    pd.DataFrame(metrics).to_csv(
        OUT / "loco_metrics.csv",
        index=False
    )

    pd.DataFrame(audit).to_csv(
        OUT / "clean_reproduction_audit.csv",
        index=False
    )

    print(
        f"  All 38 conditions completed in "
        f"{perf_counter() - loco_start:.2f}s",
        flush=True
    )

metrics = pd.DataFrame(metrics)

assert len(metrics) == 8208

fields = [
    "known_acceptance",
    "unknown_recall",
    "known_macro_f1",
    "known_only_macro_f1",
    "open_macro_f1",
    "closed_known_accuracy",
    "accepted_known_accuracy",
    "auroc",
]

# First average across corruption seeds within
# each LOCO run, then equally across LOCO runs.
per_loco = (
    metrics.groupby([
        "unknown_class",
        "condition",
        "severity",
        "detector",
        "target",
    ])[fields]
    .mean()
    .reset_index()
)

summary = (
    per_loco.groupby([
        "condition",
        "severity",
        "detector",
        "target",
    ])[fields]
    .mean()
    .reset_index()
)

clean = summary.loc[
    summary["condition"] == "clean"
].copy()

reference = clean[
    ["detector", "target"] + fields
].rename(columns={
    name: name + "_clean"
    for name in fields
})

comparison = summary.merge(
    reference,
    on=["detector", "target"],
    validate="many_to_one"
)

for name in fields:
    comparison[name + "_delta"] = (
        comparison[name]
        - comparison[name + "_clean"]
    )

primary = comparison.loc[
    np.isclose(comparison["target"], 0.95)
].copy()

per_loco.to_csv(
    OUT / "seed_averaged_loco_metrics.csv",
    index=False
)

summary.to_csv(
    OUT / "summary.csv",
    index=False
)

comparison.to_csv(
    OUT / "clean_comparison.csv",
    index=False
)

primary.to_csv(
    OUT / "primary_summary.csv",
    index=False
)

print("\nCLEAN REFERENCE RESULTS")

print(
    clean.loc[
        np.isclose(clean["target"], 0.95),
        ["detector"] + fields
    ].round(4).to_string(index=False)
)

print("\nPRIMARY ROBUSTNESS RESULTS")

print(
    primary[
        [
            "condition",
            "severity",
            "detector",
            "known_acceptance",
            "unknown_recall",
            "open_macro_f1",
            "open_macro_f1_delta",
            "closed_known_accuracy",
            "auroc",
        ]
    ].round(4).to_string(index=False)
)

print(
    "\nTotal evaluation configurations:",
    len(metrics)
)

print(
    "Total elapsed seconds:",
    round(perf_counter() - start, 2)
)

print("E6: COMPLETE")
