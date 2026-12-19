from pathlib import Path
from time import perf_counter
import json
import warnings

import numpy as np
import pandas as pd

from scipy.spatial.distance import cdist
from sklearn.covariance import LedoitWolf
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

warnings.filterwarnings(
    "error", category=ConvergenceWarning
)

ROOT = Path.cwd()
EXT = ROOT / "extensions/open_set_recognition"
RAW = ROOT.parent / "part_a_local/data/raw/HAPT"
OUT = EXT / "results/05_multiple_unknown_activities"

OUT.mkdir(parents=True, exist_ok=True)

CFG = json.loads(
    (EXT / "configs/e05_multiple_unknown.json").read_text()
)

SEED = CFG["random_seed"]
TARGETS = CFG["targets"]
C_GRID = CFG["logistic_regression_C"]
EPS = CFG["calibration"]["epsilon"]

ACTIVITIES = {
    1: "Walking",
    2: "Walking Upstairs",
    3: "Walking Downstairs",
    4: "Sitting",
    5: "Standing",
    6: "Laying",
    7: "Stand to Sit",
    8: "Sit to Stand",
    9: "Sit to Lie",
    10: "Lie to Sit",
    11: "Stand to Lie",
    12: "Lie to Stand",
}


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


def fit_lr(Z, labels, C):
    model = LogisticRegression(
        C=C,
        solver="lbfgs",
        max_iter=CFG["max_iter"],
        random_state=SEED,
    )
    return model.fit(Z, labels)


def lr_scores(model, Z):
    p = model.predict_proba(Z)

    return {
        "msp": 1 - p.max(axis=1),
        "entropy": -np.sum(
            p * np.log(np.clip(p, 1e-15, 1)),
            axis=1
        ),
    }


def fit_geometry(Z, labels, classes):
    centers = np.vstack([
        Z[labels == c].mean(axis=0)
        for c in classes
    ])

    lookup = {
        c: j for j, c in enumerate(classes)
    }

    indices = np.array([
        lookup[c] for c in labels
    ])

    residuals = Z - centers[indices]

    covariance = LedoitWolf(
        assume_centered=True
    ).fit(residuals)

    return centers, covariance.precision_


def geometry_scores(Z, centers, precision):
    return cdist(
        Z, centers,
        metric="mahalanobis",
        VI=precision
    ).min(axis=1)


def svm_scores(Z, labels, evaluate, classes):
    scores = []

    for c in classes:
        model = OneClassSVM(**CFG["ocsvm"])

        model.fit(Z[labels == c])

        scores.append(
            model.decision_function(
                evaluate
            ).reshape(-1)
        )

    return np.column_stack(scores)


def percentile(reference, values):
    return np.searchsorted(
        np.sort(reference),
        values,
        side="right"
    ) / len(reference)


def regularized_thresholds(
    scores, predicted, classes, target
):
    global_threshold = np.quantile(
        scores, target
    )

    thresholds = {}

    for c in classes:
        local = scores[predicted == c]
        n = len(local)

        if n < CFG["calibration"][
            "minimum_class_support"
        ]:
            thresholds[c] = global_threshold
            continue

        weight = n / (
            n + CFG["calibration"][
                "shrinkage_strength"
            ]
        )

        thresholds[c] = (
            weight * np.quantile(local, target)
            + (1 - weight) * global_threshold
        )

    assigned = np.array([
        thresholds[c] for c in predicted
    ])

    offset = np.quantile(
        scores - assigned, target
    )

    return {
        c: value + offset
        for c, value in thresholds.items()
    }


metrics = []
selection = []
prediction_frames = []
fold_frames = []
threshold_rows = []

start = perf_counter()

for pair_number, pair in enumerate(
    CFG["pairs"], start=1
):
    pair_start = perf_counter()

    withheld = pair["classes"]
    group = pair["group"]

    pair_id = "_".join(
        f"{c:02d}" for c in withheld
    )

    classes = np.array([
        c for c in range(1, 13)
        if c not in withheld
    ])

    print("\n" + "=" * 70, flush=True)

    print(
        f"PAIR {pair_number}/{len(CFG['pairs'])}: "
        f"{ACTIVITIES[withheld[0]]} + "
        f"{ACTIVITIES[withheld[1]]}",
        flush=True
    )

    train_rows = np.flatnonzero(
        ~np.isin(y, withheld)
    )

    Xk = X[train_rows]
    yk = y[train_rows]
    sk = subjects[train_rows]

    assert set(np.unique(yk)) == set(classes)

    splitter = StratifiedGroupKFold(
        n_splits=CFG["n_group_folds"],
        shuffle=True,
        random_state=SEED
    )

    splits = list(
        splitter.split(Xk, yk, groups=sk)
    )

    n = len(yk)

    fold_assignment = np.zeros(n, dtype=int)

    fold_cache = []

    candidate_scores = {
        C: [] for C in C_GRID
    }

    # Select C exclusively on known development folds.
    for fold, (tr, va) in enumerate(
        splits, start=1
    ):
        assert not set(sk[tr]) & set(sk[va])
        assert set(np.unique(yk[tr])) == set(classes)
        assert np.all(fold_assignment[va] == 0)

        fold_assignment[va] = fold

        scaler = StandardScaler().fit(Xk[tr])

        Ztr = scaler.transform(Xk[tr])
        Zva = scaler.transform(Xk[va])

        fold_cache.append(
            (tr, va, Ztr, Zva)
        )

        print(
            f"  LR selection fold {fold}",
            flush=True
        )

        for C in C_GRID:
            model = fit_lr(
                Ztr, yk[tr], C
            )

            prediction = model.predict(Zva)

            score = f1_score(
                yk[va],
                prediction,
                labels=classes,
                average="macro",
                zero_division=0
            )

            candidate_scores[C].append(score)

    assert np.all(fold_assignment > 0)

    mean_scores = {
        C: np.mean(values)
        for C, values in candidate_scores.items()
    }

    best_C = sorted(
        C_GRID,
        key=lambda C: (-mean_scores[C], C)
    )[0]

    for C in C_GRID:
        selection.append({
            "pair": pair_id,
            "group": group,
            "C": C,
            "fold_1_f1": candidate_scores[C][0],
            "fold_2_f1": candidate_scores[C][1],
            "fold_3_f1": candidate_scores[C][2],
            "mean_macro_f1": mean_scores[C],
            "selected": C == best_C,
        })

    print(
        f"  Selected C={best_C}, "
        f"CV F1={mean_scores[best_C]:.4f}",
        flush=True
    )

    oof = {
        name: np.full(n, np.nan)
        for name in [
            "msp", "entropy", "mahalanobis"
        ]
    }

    oof_pred = np.zeros(n, dtype=int)

    oof_svm = np.full(
        (n, len(classes)), np.nan
    )

    # Refit selected models to generate OOF scores.
    for fold, cached in enumerate(
        fold_cache, start=1
    ):
        tr, va, Ztr, Zva = cached

        print(
            f"  Calibration fold {fold}",
            flush=True
        )

        model = fit_lr(
            Ztr, yk[tr], best_C
        )

        oof_pred[va] = model.predict(Zva)

        for name, score in lr_scores(
            model, Zva
        ).items():
            oof[name][va] = score

        centers, precision = fit_geometry(
            Ztr, yk[tr], classes
        )

        oof["mahalanobis"][va] = geometry_scores(
            Zva, centers, precision
        )

        oof_svm[va] = svm_scores(
            Ztr, yk[tr], Zva, classes
        )

    assert np.isfinite(oof_svm).all()
    assert np.all(np.isin(oof_pred, classes))

    for scores in oof.values():
        assert np.isfinite(scores).all()

    # OCSVM normalization from own-class OOF scores.
    medians = []
    scales = []

    for j, c in enumerate(classes):
        own = oof_svm[yk == c, j]

        q25, q75 = np.quantile(
            own, [0.25, 0.75]
        )

        medians.append(np.median(own))
        scales.append(max(q75 - q25, EPS))

    medians = np.asarray(medians)
    scales = np.asarray(scales)

    oof["ocsvm"] = -(
        (oof_svm - medians) / scales
    ).max(axis=1)

    # Final models trained on all known development data.
    print("  Final model fitting", flush=True)

    scaler = StandardScaler().fit(Xk)

    Zk = scaler.transform(Xk)
    Zt = scaler.transform(Xt)

    model = fit_lr(
        Zk, yk, best_C
    )

    closed_pred = model.predict(Zt)

    test = lr_scores(model, Zt)

    centers, precision = fit_geometry(
        Zk, yk, classes
    )

    test["mahalanobis"] = geometry_scores(
        Zt, centers, precision
    )

    test_svm = svm_scores(
        Zk, yk, Zt, classes
    )

    test["ocsvm"] = -(
        (test_svm - medians) / scales
    ).max(axis=1)

    # Fixed maximum-percentile fusion.
    fusion_members = [
        "entropy", "mahalanobis", "ocsvm"
    ]

    fusion_name = "entropy_mahalanobis_ocsvm_max"

    oof[fusion_name] = np.column_stack([
        percentile(oof[name], oof[name])
        for name in fusion_members
    ]).max(axis=1)

    test[fusion_name] = np.column_stack([
        percentile(oof[name], test[name])
        for name in fusion_members
    ]).max(axis=1)

    known = ~np.isin(yt, withheld)

    truth = np.where(known, yt, 0)

    assert np.all(np.isin(closed_pred, classes))

    fold_frames.append(pd.DataFrame({
        "pair": pair_id,
        "row_index": train_rows,
        "subject_id": sk,
        "true_activity_id": yk,
        "fold": fold_assignment,
        "closed_prediction": oof_pred,
        **oof,
    }))

    # Evaluate all frozen configurations.
    for detector in CFG["detectors"]:
        for target in TARGETS:
            if detector == "entropy_regularized":
                thresholds = regularized_thresholds(
                    oof["entropy"],
                    oof_pred,
                    classes,
                    target
                )

                oof_threshold = np.array([
                    thresholds[c]
                    for c in oof_pred
                ])

                test_threshold = np.array([
                    thresholds[c]
                    for c in closed_pred
                ])

                calibration = (
                    oof["entropy"] - oof_threshold
                )

                scores = (
                    test["entropy"] - test_threshold
                )

                threshold = 0.0

                for c, value in thresholds.items():
                    threshold_rows.append({
                        "pair": pair_id,
                        "detector": detector,
                        "target": target,
                        "predicted_class": c,
                        "threshold": value,
                    })

            else:
                calibration = oof[detector]
                scores = test[detector]

                threshold = np.quantile(
                    calibration, target
                )

                threshold_rows.append({
                    "pair": pair_id,
                    "detector": detector,
                    "target": target,
                    "predicted_class": "global",
                    "threshold": threshold,
                })

            rejected = scores > threshold

            prediction = np.where(
                rejected, 0, closed_pred
            )

            recall_1 = np.mean(
                rejected[yt == withheld[0]]
            )

            recall_2 = np.mean(
                rejected[yt == withheld[1]]
            )

            row = {
                "pair": pair_id,
                "group": group,
                "unknown_1": withheld[0],
                "unknown_2": withheld[1],
                "unknown_1_support":
                    int(np.sum(yt == withheld[0])),
                "unknown_2_support":
                    int(np.sum(yt == withheld[1])),
                "detector": detector,
                "target": target,
                "selected_C": best_C,
                "oof_acceptance":
                    np.mean(calibration <= threshold),
                "known_acceptance":
                    np.mean(~rejected[known]),
                "unknown_recall_pooled":
                    np.mean(rejected[~known]),
                "unknown_recall_macro":
                    (recall_1 + recall_2) / 2,
                "unknown_1_recall": recall_1,
                "unknown_2_recall": recall_2,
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
                "auroc":
                    roc_auc_score(~known, scores),
            }

            metrics.append(row)

            prediction_frames.append(
                pd.DataFrame({
                    "pair": pair_id,
                    "detector": detector,
                    "target": target,
                    "test_row_index":
                        np.arange(len(yt)),
                    "subject_id": st,
                    "true_activity_id": yt,
                    "evaluation_label_id": truth,
                    "predicted_label_id": prediction,
                    "novelty_score": scores,
                    "threshold": threshold,
                    "was_rejected": rejected,
                })
            )

            if np.isclose(target, 0.95):
                print(
                    f"  {detector:35s} "
                    f"KA={row['known_acceptance']:.4f} "
                    f"UR={row['unknown_recall_macro']:.4f} "
                    f"F1={row['open_macro_f1']:.4f}",
                    flush=True
                )

    # Preserve intermediate results after each pair.
    pd.DataFrame(metrics).to_csv(
        OUT / "pair_metrics.csv",
        index=False
    )

    pd.DataFrame(selection).to_csv(
        OUT / "lr_selection.csv",
        index=False
    )

    pd.DataFrame(threshold_rows).to_csv(
        OUT / "thresholds.csv",
        index=False
    )

    print(
        f"  Pair completed in "
        f"{perf_counter() - pair_start:.2f}s",
        flush=True
    )

metrics = pd.DataFrame(metrics)

assert len(metrics) == (
    len(CFG["pairs"])
    * len(CFG["detectors"])
    * len(TARGETS)
)

fields = [
    "oof_acceptance",
    "known_acceptance",
    "unknown_recall_pooled",
    "unknown_recall_macro",
    "known_macro_f1",
    "known_only_macro_f1",
    "open_macro_f1",
    "auroc",
]

summary = (
    metrics.groupby(["detector", "target"])[fields]
    .mean()
    .reset_index()
)

primary = summary.loc[
    np.isclose(summary["target"], 0.95)
].sort_values(
    "open_macro_f1", ascending=False
)

summary.to_csv(
    OUT / "summary.csv", index=False
)

primary.to_csv(
    OUT / "primary_summary.csv", index=False
)

pd.concat(
    prediction_frames,
    ignore_index=True
).to_csv(
    OUT / "predictions.csv.gz",
    index=False,
    compression="gzip"
)

pd.concat(
    fold_frames,
    ignore_index=True
).to_csv(
    OUT / "oof_scores.csv.gz",
    index=False,
    compression="gzip"
)

print("\nPRIMARY E5 RESULTS")
print(primary.round(4).to_string(index=False))

print("\nALL E5 RESULTS")
print(summary.round(4).to_string(index=False))

print("\nPER-PAIR PRIMARY RESULTS")

print(
    metrics.loc[
        np.isclose(metrics["target"], 0.95),
        [
            "pair",
            "detector",
            "known_acceptance",
            "unknown_1_recall",
            "unknown_2_recall",
            "unknown_recall_macro",
            "open_macro_f1",
            "auroc",
        ]
    ].round(4).to_string(index=False)
)

print(
    "\nTotal elapsed seconds:",
    round(perf_counter() - start, 2)
)

print("E5: COMPLETE")
