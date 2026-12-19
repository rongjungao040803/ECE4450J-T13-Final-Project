import json
import warnings
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from scipy.special import logsumexp
from scipy.spatial.distance import cdist
from sklearn.covariance import LedoitWolf
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path.cwd()
EXT = ROOT / "extensions/open_set_recognition"
LOCAL = ROOT.parent / "part_a_local"
RAW = LOCAL / "data/raw/HAPT"
FOLDS = ROOT / "data/preprocessed/3-fold"

OUT2 = EXT / "results/02_alternative_novelty_scores"
OUT3 = EXT / "results/03_class_conditional_calibration"
CACHE = OUT2 / "model_cache"

for directory in [OUT2, OUT3, CACHE]:
    directory.mkdir(parents=True, exist_ok=True)

CLASSES = np.arange(1, 13)
TARGETS = [0.90, 0.95, 0.98]

SCORES = [
    "msp",
    "entropy",
    "margin",
    "energy",
    "mahalanobis",
]

CALIBRATIONS = [
    "global",
    "class_conditional",
    "regularized",
]

MIN_CLASS_SUPPORT = 30
SHRINKAGE_STRENGTH = 100

warnings.simplefilter("error", ConvergenceWarning)


def load_raw(kind):
    folder = RAW / kind.capitalize()

    X = np.loadtxt(
        folder / f"X_{kind}.txt",
        ndmin=2
    )

    y = np.loadtxt(
        folder / f"y_{kind}.txt",
        dtype=int
    ).reshape(-1)

    subjects = np.loadtxt(
        folder / f"subject_id_{kind}.txt",
        dtype=int
    ).reshape(-1)

    assert X.shape == (len(y), 561)
    assert len(y) == len(subjects)
    assert np.isfinite(X).all()

    return X, y, subjects


X_dev, y_dev, s_dev = load_raw("train")
X_test, y_test, s_test = load_raw("test")

assert len(y_dev) == 7767
assert len(y_test) == 3162
assert len(np.unique(s_dev)) == 21
assert len(np.unique(s_test)) == 9
assert not set(s_dev) & set(s_test)


def fit_models(X, y, C, seed=None):
    lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=C,
            solver="lbfgs",
            max_iter=2000,
            random_state=seed,
        )
    )

    lr.fit(X, y)

    Z = lr.named_steps[
        "standardscaler"
    ].transform(X)

    classes = lr.classes_

    centers = np.stack([
        Z[y == c].mean(axis=0)
        for c in classes
    ])

    center_indices = np.searchsorted(
        classes, y
    )

    residuals = Z - centers[center_indices]

    covariance = LedoitWolf(
        assume_centered=True
    ).fit(residuals)

    return {
        "lr": lr,
        "classes": classes,
        "centers": centers,
        "precision": covariance.precision_,
        "covariance_shrinkage":
            covariance.shrinkage_,
    }


def score_models(bundle, X):
    lr = bundle["lr"]

    p = lr.predict_proba(X)
    logits = lr.decision_function(X)

    pred = lr.classes_[p.argmax(axis=1)]

    sorted_p = np.sort(p, axis=1)

    Z = lr.named_steps[
        "standardscaler"
    ].transform(X)

    distances = cdist(
        Z,
        bundle["centers"],
        metric="mahalanobis",
        VI=bundle["precision"]
    )

    scores = {
        "msp": 1 - p.max(axis=1),

        "entropy": -np.sum(
            p * np.log(
                np.clip(p, 1e-15, 1)
            ),
            axis=1
        ),

        "margin": 1 - (
            sorted_p[:, -1]
            - sorted_p[:, -2]
        ),

        "energy": -logsumexp(
            logits, axis=1
        ),

        "mahalanobis":
            distances.min(axis=1),
    }

    for values in scores.values():
        assert np.isfinite(values).all()

    return pred, p, logits, scores


def calibration(
    oof_score,
    oof_pred,
    test_score,
    test_pred,
    target,
    strategy,
    known_classes,
):
    global_threshold = float(
        np.quantile(oof_score, target)
    )

    thresholds = {}

    for c in known_classes:
        values = oof_score[oof_pred == c]
        n = len(values)

        if strategy == "global":
            threshold = global_threshold

        elif strategy == "class_conditional":
            threshold = (
                float(np.quantile(values, target))
                if n >= MIN_CLASS_SUPPORT
                else global_threshold
            )

        elif strategy == "regularized":
            if n == 0:
                threshold = global_threshold
            else:
                local_threshold = float(
                    np.quantile(values, target)
                )

                weight = n / (
                    n + SHRINKAGE_STRENGTH
                )

                threshold = (
                    weight * local_threshold
                    + (1 - weight)
                    * global_threshold
                )
        else:
            raise ValueError(strategy)

        thresholds[int(c)] = threshold

    oof_threshold = np.array([
        thresholds[int(c)] for c in oof_pred
    ])

    test_threshold = np.array([
        thresholds[int(c)] for c in test_pred
    ])

    # Recalibrate a common offset using known
    # OOF samples so every strategy has the
    # same nominal acceptance target.
    if strategy != "global":
        offset = float(np.quantile(
            oof_score - oof_threshold,
            target
        ))

        oof_threshold += offset
        test_threshold += offset

        thresholds = {
            c: t + offset
            for c, t in thresholds.items()
        }

    oof_acceptance = np.mean(
        oof_score <= oof_threshold
    )

    reject = test_score > test_threshold

    # Higher adjusted score means more novel.
    adjusted_score = (
        test_score - test_threshold
    )

    return (
        reject,
        adjusted_score,
        thresholds,
        oof_acceptance
    )


def evaluate(pred, score, unknown):
    known = y_test != unknown

    truth = np.where(
        known, y_test, 0
    )

    labels = [
        int(c) for c in CLASSES
        if c != unknown
    ]

    return {
        "known_acceptance":
            np.mean(pred[known] != 0),

        "unknown_recall":
            np.mean(pred[~known] == 0),

        "known_macro_f1":
            f1_score(
                truth, pred,
                labels=labels,
                average="macro",
                zero_division=0
            ),

        "known_only_macro_f1":
            f1_score(
                truth[known], pred[known],
                labels=labels,
                average="macro",
                zero_division=0
            ),

        "open_macro_f1":
            f1_score(
                truth, pred,
                labels=[0] + labels,
                average="macro",
                zero_division=0
            ),

        "auroc":
            roc_auc_score(~known, score),
    }


metric_rows = []
threshold_rows = []
parity_rows = []
geometry_rows = []
class_acceptance_rows = []

start = perf_counter()

for unknown in CLASSES:
    print(
        f"\nLOCO {unknown:02d}",
        flush=True
    )

    settings = json.loads(
        (
            LOCAL / "results/dev"
            / f"unknown_{unknown:02d}.json"
        ).read_text()
    )

    C = settings["selected_C"]

    known_classes = CLASSES[
        CLASSES != unknown
    ]

    known_rows = np.flatnonzero(
        y_dev != unknown
    )

    loco_dir, = FOLDS.glob(
        f"LOCO{unknown}-*"
    )

    oof_pred = np.full(len(y_dev), -1)

    oof_scores = {
        name: np.full(len(y_dev), np.nan)
        for name in SCORES
    }

    oof_prob = np.full(
        (len(y_dev), 11), np.nan
    )

    oof_logits = np.full(
        (len(y_dev), 11), np.nan
    )

    oof_fold = np.zeros(
        len(y_dev), dtype=int
    )

    for fold in [1, 2, 3]:
        folder = loco_dir / f"fold_{fold}"

        tr = np.loadtxt(
            folder / "Train/row_index_train.txt",
            dtype=int
        ).reshape(-1)

        va = np.loadtxt(
            folder / "Validation/row_index_val.txt",
            dtype=int
        ).reshape(-1)

        assert not set(s_dev[tr]) & set(s_dev[va])
        assert np.all(y_dev[tr] != unknown)
        assert np.all(y_dev[va] != unknown)
        assert np.all(oof_fold[va] == 0)

        np.testing.assert_array_equal(
            np.sort(np.concatenate([tr, va])),
            known_rows
        )

        print(
            f"  Fold {fold}: C={C}, "
            f"train={len(tr)}, val={len(va)}",
            flush=True
        )

        bundle = fit_models(
            X_dev[tr], y_dev[tr], C
        )

        np.testing.assert_array_equal(
            bundle["classes"], known_classes
        )

        pred, p, logits, scores = score_models(
            bundle, X_dev[va]
        )

        oof_pred[va] = pred
        oof_prob[va] = p
        oof_logits[va] = logits
        oof_fold[va] = fold

        for name in SCORES:
            oof_scores[name][va] = scores[name]

        joblib.dump(
            bundle,
            CACHE / (
                f"unknown_{unknown:02d}"
                f"_fold_{fold}.joblib"
            ),
            compress=3
        )

    assert np.all(oof_fold[known_rows] > 0)
    assert np.all(oof_fold[y_dev == unknown] == 0)

    for name in SCORES:
        assert np.isfinite(
            oof_scores[name][known_rows]
        ).all()

    print("  Fitting final model", flush=True)

    final = fit_models(
        X_dev[known_rows],
        y_dev[known_rows],
        C,
        seed=42
    )

    test_pred, test_prob, test_logits, test_scores = (
        score_models(final, X_test)
    )

    joblib.dump(
        final,
        CACHE / f"unknown_{unknown:02d}_final.joblib",
        compress=3
    )

    # Save reusable calibration and test scores.
    oof_frame = pd.DataFrame({
        "row_index": known_rows,
        "subject_id": s_dev[known_rows],
        "true_activity_id": y_dev[known_rows],
        "predicted_activity_id":
            oof_pred[known_rows],
        "fold": oof_fold[known_rows],
        **{
            name: oof_scores[name][known_rows]
            for name in SCORES
        },
    })

    test_frame = pd.DataFrame({
        "test_row_index": np.arange(len(y_test)),
        "subject_id": s_test,
        "true_activity_id": y_test,
        "closed_prediction": test_pred,
        **test_scores,
    })

    oof_frame.to_csv(
        CACHE / f"unknown_{unknown:02d}_oof.csv",
        index=False
    )

    test_frame.to_csv(
        CACHE / f"unknown_{unknown:02d}_test.csv",
        index=False
    )

    np.savez_compressed(
        CACHE / f"unknown_{unknown:02d}_arrays.npz",
        known_classes=known_classes,
        oof_rows=known_rows,
        oof_prob=oof_prob[known_rows],
        oof_logits=oof_logits[known_rows],
        test_prob=test_prob,
        test_logits=test_logits,
    )

    # Verify reproduction of original Part A.
    archived = pd.read_csv(
        ROOT / "results/logistic_regression"
        / "predictions"
        / f"unknown_{unknown:02d}.csv"
    )

    for target in TARGETS:
        old = archived.loc[
            np.isclose(
                archived[
                    "target_known_acceptance"
                ].fillna(-1),
                target
            )
        ].sort_values("test_row_index")

        original_threshold = next(
            t["novelty_threshold"]
            for t in settings["thresholds"]
            if np.isclose(
                t["target_known_acceptance"],
                target
            )
        )

        new_threshold = np.quantile(
            oof_scores["msp"][known_rows],
            target
        )

        reproduced = np.where(
            test_scores["msp"] > new_threshold,
            0,
            test_pred
        )

        agreement = np.mean(
            reproduced
            == old["predicted_label_id"].to_numpy()
        )

        parity_rows.append({
            "unknown_class": unknown,
            "target": target,
            "original_threshold":
                original_threshold,
            "recomputed_threshold":
                new_threshold,
            "threshold_abs_difference":
                abs(
                    new_threshold
                    - original_threshold
                ),
            "max_score_abs_difference":
                np.max(np.abs(
                    test_scores["msp"]
                    - old["novelty_score"].to_numpy()
                )),
            "prediction_agreement":
                agreement,
        })

        if agreement < 0.999:
            raise RuntimeError(
                f"Part A reproduction failed: "
                f"LOCO {unknown}, target {target}, "
                f"agreement {agreement}"
            )

    # E2 and E3: evaluate all fixed configurations.
    for name in SCORES:
        for strategy in CALIBRATIONS:
            for target in TARGETS:
                (
                    reject,
                    adjusted,
                    thresholds,
                    oof_acceptance
                ) = calibration(
                    oof_scores[name][known_rows],
                    oof_pred[known_rows],
                    test_scores[name],
                    test_pred,
                    target,
                    strategy,
                    known_classes,
                )

                pred = np.where(
                    reject, 0, test_pred
                )

                row = {
                    "unknown_class": int(unknown),
                    "score": name,
                    "calibration": strategy,
                    "target": target,
                    "C": C,
                    "oof_acceptance":
                        oof_acceptance,
                    **evaluate(
                        pred, adjusted, unknown
                    ),
                }

                metric_rows.append(row)

                for c, threshold in thresholds.items():
                    threshold_rows.append({
                        "unknown_class": unknown,
                        "score": name,
                        "calibration": strategy,
                        "target": target,
                        "predicted_class": c,
                        "threshold": threshold,
                        "oof_support": int(
                            (
                                oof_pred[known_rows]
                                == c
                            ).sum()
                        ),
                    })

                for c in known_classes:
                    selected = y_test == c

                    class_acceptance_rows.append({
                        "unknown_class": unknown,
                        "score": name,
                        "calibration": strategy,
                        "target": target,
                        "known_class": c,
                        "support": int(selected.sum()),
                        "acceptance": float(
                            (~reject[selected]).mean()
                        ),
                    })

                if target == 0.95:
                    print(
                        f"  {name:<12} "
                        f"{strategy:<19} "
                        f"KA={row['known_acceptance']:.2%} "
                        f"UR={row['unknown_recall']:.2%} "
                        f"F1={row['open_macro_f1']:.4f}",
                        flush=True
                    )

    # E1 follow-up: feature-space separation.
    for group, mask in [
        ("known", y_test != unknown),
        ("unknown", y_test == unknown),
    ]:
        distances = test_scores["mahalanobis"][mask]

        geometry_rows.append({
            "unknown_class": unknown,
            "group": group,
            "support": int(mask.sum()),
            "mean_distance": distances.mean(),
            "median_distance": np.median(distances),
            "q25_distance":
                np.quantile(distances, 0.25),
            "q75_distance":
                np.quantile(distances, 0.75),
        })


metrics = pd.DataFrame(metric_rows)
thresholds = pd.DataFrame(threshold_rows)
parity = pd.DataFrame(parity_rows)
geometry = pd.DataFrame(geometry_rows)
class_acceptance = pd.DataFrame(
    class_acceptance_rows
)

assert len(metrics) == 12 * 5 * 3 * 3

metrics.to_csv(
    OUT3 / "all_loco_metrics.csv",
    index=False
)

thresholds.to_csv(
    OUT3 / "calibration_thresholds.csv",
    index=False
)

class_acceptance.to_csv(
    OUT3 / "known_class_acceptance.csv",
    index=False
)

parity.to_csv(
    OUT2 / "baseline_reproduction.csv",
    index=False
)

geometry.to_csv(
    EXT / "results/01_detector_complementarity"
    / "feature_space_separation.csv",
    index=False
)

metric_names = [
    "oof_acceptance",
    "known_acceptance",
    "unknown_recall",
    "known_macro_f1",
    "known_only_macro_f1",
    "open_macro_f1",
    "auroc",
]

summary = (
    metrics.groupby(
        ["score", "calibration", "target"]
    )[metric_names]
    .mean()
    .reset_index()
)

summary.to_csv(
    OUT3 / "all_summary.csv",
    index=False
)

global_metrics = metrics.loc[
    metrics["calibration"] == "global"
]

global_summary = summary.loc[
    summary["calibration"] == "global"
]

global_metrics.to_csv(
    OUT2 / "loco_metrics.csv",
    index=False
)

global_summary.to_csv(
    OUT2 / "summary.csv",
    index=False
)

primary = summary.loc[
    np.isclose(summary["target"], 0.95)
]

primary.to_csv(
    OUT3 / "primary_summary.csv",
    index=False
)

config = {
    "scores": SCORES,
    "calibrations": CALIBRATIONS,
    "targets": TARGETS,
    "minimum_class_support":
        MIN_CLASS_SUPPORT,
    "threshold_shrinkage_strength":
        SHRINKAGE_STRENGTH,
    "covariance": "LedoitWolf shared within-class",
    "energy_temperature": 1.0,
    "class_conditional_offset_recalibration": True,
    "model_selection": "Frozen original Part A C",
    "test_role": "Post-presentation exploratory",
}

(OUT3 / "run_config.json").write_text(
    json.dumps(config, indent=2) + "\n"
)

print("\n" + "=" * 90)
print("PART A REPRODUCTION")
print("=" * 90)

print(
    "Minimum prediction agreement:",
    parity["prediction_agreement"].min()
)

print(
    "Maximum threshold difference:",
    parity["threshold_abs_difference"].max()
)

print(
    "Maximum novelty score difference:",
    parity["max_score_abs_difference"].max()
)

print("\n" + "=" * 90)
print("E2: GLOBAL CALIBRATION RESULTS")
print("=" * 90)

print(
    global_summary.round(4)
    .to_string(index=False)
)

print("\n" + "=" * 90)
print("E3: ALL PRIMARY CONFIGURATIONS")
print("=" * 90)

print(
    primary.sort_values(
        "open_macro_f1",
        ascending=False
    ).round(4).to_string(index=False)
)

print("\nElapsed seconds:",
      round(perf_counter() - start, 2))

print("E2: COMPLETE")
print("E3: COMPLETE")
