from pathlib import Path
from time import perf_counter
import json

import joblib
import numpy as np
import pandas as pd

from scipy.spatial.distance import cdist
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path.cwd()
EXT = ROOT / "extensions/open_set_recognition"
RAW = ROOT.parent / "part_a_local/data/raw/HAPT"
FOLDS = ROOT / "data/preprocessed/3-fold"

CACHE = (
    EXT / "results/02_alternative_novelty_scores"
    / "model_cache"
)

OUT = EXT / "results/09_robust_geometry"
SCORES = OUT / "score_cache"

OUT.mkdir(parents=True, exist_ok=True)
SCORES.mkdir(parents=True, exist_ok=True)

TARGETS = [0.90, 0.95, 0.98]
SEEDS = [42, 43, 44, 45, 46]

RIDGES = [0.01, 0.10, 0.50]
PCA_DIMS = [32, 64, 128, 256]

METHODS = [
    "mahalanobis",
    "diagonal",
    "ridge_0.01",
    "ridge_0.10",
    "ridge_0.50",
    "pca_32",
    "pca_64",
    "pca_128",
    "pca_256",
]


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

    assert X.shape == (len(y), 561)
    assert len(y) == len(subjects)
    assert np.isfinite(X).all()

    return X, y, subjects


X, y, subjects = load_split("Train")
Xt, yt, st = load_split("Test")

assert X.shape == (7767, 561)
assert Xt.shape == (3162, 561)
assert not set(subjects) & set(st)


def fit_geometry(bundle, X_train, labels):
    scaler = bundle["lr"].named_steps[
        "standardscaler"
    ]

    Z = scaler.transform(X_train)

    classes = bundle["classes"]
    centers = bundle["centers"]
    precision = bundle["precision"]

    np.testing.assert_array_equal(
        np.unique(labels), classes
    )

    expected_centers = np.stack([
        Z[labels == c].mean(axis=0)
        for c in classes
    ])

    np.testing.assert_allclose(
        expected_centers, centers,
        atol=1e-8, rtol=1e-8
    )

    # Decompose the original precision matrix.
    # Distances are then computed as Euclidean
    # distances in a whitened feature space.
    precision = (
        precision + precision.T
    ) / 2

    eigenvalues, V = np.linalg.eigh(
        precision
    )

    assert np.all(eigenvalues > 0)

    covariance_eigenvalues = (
        1.0 / eigenvalues
    )

    covariance_mean = np.mean(
        covariance_eigenvalues
    )

    diagonal_variance = (
        V ** 2
    ) @ covariance_eigenvalues

    assert np.all(diagonal_variance > 0)

    full_scalings = {
        "mahalanobis": np.sqrt(eigenvalues)
    }

    for alpha in RIDGES:
        values = (
            (1 - alpha)
            * covariance_eigenvalues
            + alpha * covariance_mean
        )

        full_scalings[
            f"ridge_{alpha:.2f}"
        ] = 1.0 / np.sqrt(values)

    # Fit PCA strictly on known training data.
    # Smaller dimensions use the nested leading
    # components of the same PCA decomposition.
    pca = PCA(
        n_components=max(PCA_DIMS),
        svd_solver="full"
    ).fit(Z)

    projection = pca.components_.T

    projected_train = Z @ projection
    projected_centers = centers @ projection

    center_indices = np.searchsorted(
        classes, labels
    )

    pca_models = {}

    for dim in PCA_DIMS:
        P = projected_train[:, :dim]
        M = projected_centers[:, :dim]

        residuals = P - M[
            center_indices
        ]

        covariance = LedoitWolf(
            assume_centered=True
        ).fit(residuals)

        precision_pca = (
            covariance.precision_
            + covariance.precision_.T
        ) / 2

        L = np.linalg.cholesky(
            precision_pca
        )

        pca_models[dim] = {
            "transform": L,
            "centers": M @ L,
            "shrinkage":
                covariance.shrinkage_,
        }

    return {
        "classes": classes,
        "centers": centers,
        "eigenvectors": V,
        "covariance_eigenvalues":
            covariance_eigenvalues,
        "full_scalings": full_scalings,
        "diagonal_scaling":
            1 / np.sqrt(diagonal_variance),
        "projected_full_centers":
            centers @ V,
        "pca_projection": projection,
        "pca_models": pca_models,
        "pca_explained_variance":
            pca.explained_variance_ratio_,
    }


def score_geometry(model, Z):
    results = {}

    # Reuse the eigenvector projection for
    # all full-dimensional ridge variants.
    projected = Z @ model["eigenvectors"]

    for name, scaling in (
        model["full_scalings"].items()
    ):
        U = projected * scaling

        M = (
            model["projected_full_centers"]
            * scaling
        )

        results[name] = cdist(
            U, M,
            metric="euclidean"
        ).min(axis=1)

    scaling = model["diagonal_scaling"]

    results["diagonal"] = cdist(
        Z * scaling,
        model["centers"] * scaling,
        metric="euclidean"
    ).min(axis=1)

    projected_pca = (
        Z @ model["pca_projection"]
    )

    for dim, entry in (
        model["pca_models"].items()
    ):
        U = (
            projected_pca[:, :dim]
            @ entry["transform"]
        )

        results[f"pca_{dim}"] = cdist(
            U,
            entry["centers"],
            metric="euclidean"
        ).min(axis=1)

    assert set(results) == set(METHODS)

    for values in results.values():
        assert np.isfinite(values).all()

    return results


def conditions():
    yield "clean", 0.0, -1

    for level in [0.10, 0.20]:
        for seed in SEEDS:
            yield "gaussian_noise", level, seed

    for level in [0.10, 0.25]:
        for seed in SEEDS:
            yield "random_mask", level, seed


def corrupt(Z, condition, severity, seed):
    result = Z.copy()

    if condition == "clean":
        return result

    rng = np.random.default_rng(seed)

    if condition == "gaussian_noise":
        result += (
            severity
            * rng.standard_normal(Z.shape)
        )

    elif condition == "random_mask":
        order = rng.permutation(
            Z.shape[1]
        )

        count = round(
            severity * Z.shape[1]
        )

        result[:, order[:count]] = 0.0

    else:
        raise ValueError(condition)

    return result


def evaluate(
    unknown, classes, prediction,
    novelty, threshold
):
    known = yt != unknown

    truth = np.where(
        known, yt, 0
    )

    rejected = novelty > threshold

    pred = np.where(
        rejected, 0, prediction
    )

    macro_acceptance = np.mean([
        np.mean(~rejected[yt == c])
        for c in classes
    ])

    return {
        "known_acceptance":
            np.mean(~rejected[known]),

        "known_macro_acceptance":
            macro_acceptance,

        "unknown_recall":
            np.mean(rejected[~known]),

        "known_macro_f1":
            f1_score(
                truth, pred,
                labels=classes,
                average="macro",
                zero_division=0
            ),

        "known_only_macro_f1":
            f1_score(
                truth[known], pred[known],
                labels=classes,
                average="macro",
                zero_division=0
            ),

        "open_macro_f1":
            f1_score(
                truth, pred,
                labels=[0, *classes],
                average="macro",
                zero_division=0
            ),

        "auroc":
            roc_auc_score(
                ~known, novelty
            ),
    }


metrics = []
parity = []
geometry_rows = []

start = perf_counter()

all_conditions = list(conditions())
assert len(all_conditions) == 21

for unknown in range(1, 13):
    loco_start = perf_counter()

    print(
        f"\nLOCO {unknown:02d}",
        flush=True
    )

    known_rows = np.flatnonzero(
        y != unknown
    )

    classes = np.array([
        c for c in range(1, 13)
        if c != unknown
    ])

    loco_dir, = FOLDS.glob(
        f"LOCO{unknown}-*"
    )

    oof = {
        name: np.full(len(y), np.nan)
        for name in METHODS
    }

    seen = np.zeros(
        len(y), dtype=int
    )

    for fold in [1, 2, 3]:
        print(
            f"  Geometry fit fold {fold}",
            flush=True
        )

        folder = loco_dir / f"fold_{fold}"

        tr = np.loadtxt(
            folder / "Train/row_index_train.txt",
            dtype=int
        ).reshape(-1)

        va = np.loadtxt(
            folder / "Validation/row_index_val.txt",
            dtype=int
        ).reshape(-1)

        assert not set(subjects[tr]) & set(subjects[va])
        assert np.all(seen[va] == 0)

        np.testing.assert_array_equal(
            np.sort(np.concatenate([tr, va])),
            known_rows
        )

        bundle = joblib.load(
            CACHE
            / f"unknown_{unknown:02d}_fold_{fold}.joblib"
        )

        geometry = fit_geometry(
            bundle, X[tr], y[tr]
        )

        scaler = bundle["lr"].named_steps[
            "standardscaler"
        ]

        Z = scaler.transform(X[va])

        calculated = score_geometry(
            geometry, Z
        )

        for name in METHODS:
            oof[name][va] = calculated[name]

        seen[va] = fold

    assert np.all(seen[known_rows] > 0)
    assert np.all(seen[y == unknown] == 0)

    oof = {
        name: values[known_rows]
        for name, values in oof.items()
    }

    ao = pd.read_csv(
        CACHE / f"unknown_{unknown:02d}_oof.csv"
    ).sort_values("row_index")

    np.testing.assert_array_equal(
        ao["row_index"], known_rows
    )

    np.testing.assert_array_equal(
        ao["subject_id"],
        subjects[known_rows]
    )

    np.testing.assert_array_equal(
        ao["true_activity_id"],
        y[known_rows]
    )

    np.testing.assert_array_equal(
        ao["fold"],
        seen[known_rows]
    )

    # Verify the fast distance implementation
    # against the original archived OOF scores.
    oof_error = float(np.max(
        np.abs(
            oof["mahalanobis"]
            - ao["mahalanobis"].to_numpy()
        )
    ))

    assert oof_error <= 1e-5, oof_error

    print(
        "  OOF geometry reproduction: PASS",
        flush=True
    )

    print(
        "  Fitting final geometric detectors",
        flush=True
    )

    bundle = joblib.load(
        CACHE / f"unknown_{unknown:02d}_final.joblib"
    )

    geometry = fit_geometry(
        bundle,
        X[known_rows],
        y[known_rows]
    )

    scaler = bundle["lr"].named_steps[
        "standardscaler"
    ]

    classifier = bundle["lr"].named_steps[
        "logisticregression"
    ]

    Zt = scaler.transform(Xt)

    at = pd.read_csv(
        CACHE / f"unknown_{unknown:02d}_test.csv"
    ).sort_values("test_row_index")

    np.testing.assert_array_equal(
        at["test_row_index"],
        np.arange(len(yt))
    )

    np.testing.assert_array_equal(
        at["true_activity_id"], yt
    )

    np.testing.assert_array_equal(
        at["subject_id"], st
    )

    thresholds = {
        name: {
            q: float(np.quantile(oof[name], q))
            for q in TARGETS
        }
        for name in METHODS
    }

    for dim in PCA_DIMS:
        geometry_rows.append({
            "unknown_class": unknown,
            "pca_dimensions": dim,
            "explained_variance": float(
                geometry[
                    "pca_explained_variance"
                ][:dim].sum()
            ),
            "shrinkage": geometry[
                "pca_models"
            ][dim]["shrinkage"],
        })

    # Preserve the clean OOF scores for E10.
    pd.DataFrame({
        "row_index": known_rows,
        "subject_id": subjects[known_rows],
        "true_activity_id": y[known_rows],
        "fold": seen[known_rows],
        "predicted_activity_id":
            ao["predicted_activity_id"].to_numpy(),
        **oof,
    }).to_csv(
        SCORES / f"unknown_{unknown:02d}_oof.csv",
        index=False
    )

    for condition, severity, seed in all_conditions:
        Z = corrupt(
            Zt, condition, severity, seed
        )

        predicted = classifier.predict(Z)

        result_scores = score_geometry(
            geometry, Z
        )

        if condition == "clean":
            np.testing.assert_array_equal(
                predicted,
                at["closed_prediction"]
            )

            test_error = float(np.max(
                np.abs(
                    result_scores["mahalanobis"]
                    - at["mahalanobis"].to_numpy()
                )
            ))

            assert test_error <= 1e-5, test_error

            parity.append({
                "unknown_class": unknown,
                "oof_max_absolute_difference":
                    oof_error,
                "test_max_absolute_difference":
                    test_error,
            })

            pd.DataFrame({
                "test_row_index":
                    np.arange(len(yt)),
                "subject_id": st,
                "true_activity_id": yt,
                "closed_prediction": predicted,
                **result_scores,
            }).to_csv(
                SCORES
                / f"unknown_{unknown:02d}_test.csv",
                index=False
            )

            print(
                "  Clean score reproduction: PASS",
                flush=True
            )

        for name in METHODS:
            for target in TARGETS:
                threshold = thresholds[
                    name
                ][target]

                result = evaluate(
                    unknown,
                    classes,
                    predicted,
                    result_scores[name],
                    threshold
                )

                metrics.append({
                    "unknown_class": unknown,
                    "condition": condition,
                    "severity": severity,
                    "seed": seed,
                    "detector": name,
                    "target": target,
                    "threshold": threshold,
                    "oof_acceptance": np.mean(
                        oof[name] <= threshold
                    ),
                    **result,
                })

    df = pd.DataFrame(metrics)

    df.to_csv(
        OUT / "loco_metrics.csv",
        index=False
    )

    pd.DataFrame(parity).to_csv(
        OUT / "score_parity.csv",
        index=False
    )

    print(
        "  LOCO completed in "
        f"{perf_counter() - loco_start:.2f}s",
        flush=True
    )


metrics = pd.DataFrame(metrics)

assert len(metrics) == (
    12 * 21 * 9 * 3
)

assert not metrics.duplicated([
    "unknown_class",
    "condition",
    "severity",
    "seed",
    "detector",
    "target",
]).any()

fields = [
    "oof_acceptance",
    "known_acceptance",
    "known_macro_acceptance",
    "unknown_recall",
    "known_macro_f1",
    "known_only_macro_f1",
    "open_macro_f1",
    "auroc",
]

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

primary = summary.loc[
    np.isclose(summary["target"], 0.95)
]

clean = primary.loc[
    primary["condition"] == "clean"
].sort_values(
    "open_macro_f1",
    ascending=False
)

robustness = primary.pivot(
    index="detector",
    columns=["condition", "severity"],
    values="open_macro_f1"
)

per_loco.to_csv(
    OUT / "seed_averaged_loco_metrics.csv",
    index=False
)

summary.to_csv(
    OUT / "summary.csv",
    index=False
)

primary.to_csv(
    OUT / "primary_summary.csv",
    index=False
)

robustness.to_csv(
    OUT / "primary_robustness_table.csv"
)

pd.DataFrame(geometry_rows).to_csv(
    OUT / "pca_explained_variance.csv",
    index=False
)

# Verify that original Mahalanobis also
# reproduces E6 under identical corruptions.
e6 = pd.read_csv(
    EXT / "results/06_sensor_robustness/loco_metrics.csv"
)

keys = [
    "unknown_class",
    "condition",
    "severity",
    "seed",
    "target",
]

reference = e6.loc[
    e6["detector"] == "mahalanobis"
]

reproduced = metrics.loc[
    metrics["detector"] == "mahalanobis"
]

matched = reproduced.merge(
    reference,
    on=keys,
    suffixes=("_e9", "_e6"),
    validate="one_to_one"
)

assert len(matched) == 12 * 21 * 3

audit = []

for field in [
    "known_acceptance",
    "unknown_recall",
    "known_macro_f1",
    "open_macro_f1",
    "auroc",
]:
    diff = np.abs(
        matched[field + "_e9"]
        - matched[field + "_e6"]
    )

    audit.append({
        "metric": field,
        "max_absolute_difference": diff.max(),
        "mean_absolute_difference": diff.mean(),
    })

audit = pd.DataFrame(audit)

audit.to_csv(
    OUT / "e6_metric_parity.csv",
    index=False
)

config = {
    "methods": METHODS,
    "ridge_values": RIDGES,
    "pca_dimensions": PCA_DIMS,
    "pca_solver": "full",
    "random_seeds": SEEDS,
    "targets": TARGETS,
    "conditions": all_conditions,
    "model_training": "Known development only",
    "classifier": "Frozen original Part A",
    "calibration": "Clean known OOF",
    "recalibration_under_corruption": False,
}

(OUT / "run_config.json").write_text(
    json.dumps(config, indent=2) + "\n"
)

print("\nCLEAN DATA RESULTS")

print(
    clean.round(4).to_string(index=False)
)

print("\nROBUSTNESS RESULTS: OPEN-SET F1")

print(
    robustness.round(4).to_string()
)

print("\nALL PRIMARY OPERATING-POINT RESULTS")

print(
    primary[
        [
            "condition",
            "severity",
            "detector",
            "known_acceptance",
            "known_macro_acceptance",
            "unknown_recall",
            "open_macro_f1",
            "auroc",
        ]
    ].round(4).to_string(index=False)
)

print("\nE6 METRIC REPRODUCTION")

print(
    audit.to_string(index=False)
)

print("\nEvaluation configurations:", len(metrics))
print("Elapsed seconds:", round(perf_counter() - start, 2))

if audit["max_absolute_difference"].max() > 1e-4:
    raise RuntimeError(
        "E6 parity discrepancy; results saved for investigation."
    )

print("E6 parity: PASS")
print("E9: COMPLETE")
