from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

ROOT = Path.cwd()
EXT = ROOT / "extensions/open_set_recognition"

RAW = ROOT.parent / "part_a_local/data/raw/HAPT"
FOLDS = ROOT / "data/preprocessed/3-fold"

OUT = EXT / "results/04_hybrid_recognition/ocsvm_cache"
OUT.mkdir(parents=True, exist_ok=True)

A_CACHE = (
    EXT / "results/02_alternative_novelty_scores/model_cache"
)

TARGETS = [0.90, 0.95, 0.98]
EPS = 1e-8

X = np.loadtxt(RAW / "Train/X_train.txt")
y = np.loadtxt(
    RAW / "Train/y_train.txt", dtype=int
).reshape(-1)

subjects = np.loadtxt(
    RAW / "Train/subject_id_train.txt", dtype=int
).reshape(-1)

Xt = np.loadtxt(RAW / "Test/X_test.txt")

yt = np.loadtxt(
    RAW / "Test/y_test.txt", dtype=int
).reshape(-1)

st = np.loadtxt(
    RAW / "Test/subject_id_test.txt", dtype=int
).reshape(-1)

assert X.shape == (7767, 561)
assert Xt.shape == (3162, 561)
assert not set(subjects) & set(st)


def fit_score(train, labels, evaluate, classes):
    scaler = StandardScaler().fit(train)

    train_scaled = scaler.transform(train)
    eval_scaled = scaler.transform(evaluate)

    columns = []

    for c in classes:
        model = OneClassSVM(
            kernel="rbf",
            gamma="scale",
            nu=0.05,
        )

        model.fit(train_scaled[labels == c])

        columns.append(
            model.decision_function(
                eval_scaled
            ).reshape(-1)
        )

    return np.column_stack(columns)


audit = []
start = perf_counter()

for unknown in range(1, 13):
    print(f"\nLOCO {unknown:02d}", flush=True)

    classes = np.array([
        c for c in range(1, 13)
        if c != unknown
    ])

    known = np.flatnonzero(y != unknown)

    loco_dir, = FOLDS.glob(f"LOCO{unknown}-*")

    oof = np.full((len(y), 11), np.nan)
    fold_id = np.zeros(len(y), dtype=int)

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

        assert not set(subjects[tr]) & set(subjects[va])
        assert np.all(y[tr] != unknown)
        assert np.all(y[va] != unknown)
        assert np.all(fold_id[va] == 0)

        np.testing.assert_array_equal(
            np.sort(np.concatenate([tr, va])),
            known
        )

        print(f"  Fold {fold}", flush=True)

        oof[va] = fit_score(
            X[tr], y[tr], X[va], classes
        )

        fold_id[va] = fold

    assert np.isfinite(oof[known]).all()

    medians = []
    scales = []

    for j, c in enumerate(classes):
        own = oof[y == c, j]

        median = np.median(own)

        q25, q75 = np.quantile(
            own, [0.25, 0.75]
        )

        medians.append(median)
        scales.append(max(q75 - q25, EPS))

    medians = np.asarray(medians)
    scales = np.asarray(scales)

    normalized = (
        oof[known] - medians
    ) / scales

    novelty = -normalized.max(axis=1)

    print("  Final model", flush=True)

    test_raw = fit_score(
        X[known], y[known], Xt, classes
    )

    test_normalized = (
        test_raw - medians
    ) / scales

    test_novelty = -test_normalized.max(axis=1)

    archived = pd.read_csv(
        ROOT / "results/one_class_svm/predictions"
        / f"unknown_{unknown:02d}.csv"
    )

    for target in TARGETS:
        old = archived.loc[
            np.isclose(
                archived["target_known_acceptance"],
                target
            )
        ].sort_values("sample_index")

        np.testing.assert_array_equal(
            old["sample_index"],
            np.arange(len(yt))
        )

        np.testing.assert_array_equal(
            old["true_activity_id"], yt
        )

        np.testing.assert_array_equal(
            old["subject_id"], st
        )

        threshold = np.quantile(novelty, target)

        old_threshold = old[
            "rejection_threshold"
        ].iloc[0]

        old_scores = old[
            "novelty_score"
        ].to_numpy()

        rejected = test_novelty > threshold

        old_rejected = (
            old["predicted_activity_id"]
            .to_numpy() == 0
        )

        agreement = np.mean(
            rejected == old_rejected
        )

        score_error = np.max(
            np.abs(test_novelty - old_scores)
        )

        audit.append({
            "unknown_class": unknown,
            "target": target,
            "original_threshold": old_threshold,
            "reconstructed_threshold": threshold,
            "threshold_abs_difference":
                abs(threshold - old_threshold),
            "max_score_abs_difference": score_error,
            "rejection_agreement": agreement,
        })

        print(
            f"  Target={target:.2f} "
            f"agreement={agreement:.6f} "
            f"score_error={score_error:.3e}",
            flush=True
        )

    oof_frame = pd.DataFrame({
        "row_index": known,
        "subject_id": subjects[known],
        "true_activity_id": y[known],
        "fold": fold_id[known],
        "novelty_score": novelty,
    })

    a_oof = pd.read_csv(
        A_CACHE / f"unknown_{unknown:02d}_oof.csv"
    ).sort_values("row_index")

    for column in [
        "row_index", "subject_id",
        "true_activity_id", "fold"
    ]:
        np.testing.assert_array_equal(
            oof_frame[column], a_oof[column]
        )

    oof_frame.to_csv(
        OUT / f"unknown_{unknown:02d}_oof.csv",
        index=False
    )

    pd.DataFrame({
        "test_row_index": np.arange(len(yt)),
        "subject_id": st,
        "true_activity_id": yt,
        "novelty_score": test_novelty,
    }).to_csv(
        OUT / f"unknown_{unknown:02d}_test.csv",
        index=False
    )

    np.savez_compressed(
        OUT / f"unknown_{unknown:02d}_scores.npz",
        classes=classes,
        known_rows=known,
        oof_raw=oof[known],
        test_raw=test_raw,
        medians=medians,
        scales=scales,
    )

    pd.DataFrame(audit).to_csv(
        OUT / "reproduction_audit.csv",
        index=False
    )

audit = pd.DataFrame(audit)

print("\nREPRODUCTION SUMMARY")
print(audit.to_string(index=False))

print(
    "\nMinimum rejection agreement:",
    audit["rejection_agreement"].min()
)

print(
    "Maximum threshold difference:",
    audit["threshold_abs_difference"].max()
)

print(
    "Maximum score difference:",
    audit["max_score_abs_difference"].max()
)

print(
    "Elapsed seconds:",
    round(perf_counter() - start, 2)
)

passed = (
    audit["rejection_agreement"].min() >= 0.999
    and audit["threshold_abs_difference"].max() <= 1e-4
    and audit["max_score_abs_difference"].max() <= 1e-4
)

if not passed:
    raise RuntimeError(
        "OCSVM reproduction requires investigation. "
        "Diagnostic results have been saved."
    )

print("OCSVM REPRODUCTION: PASS")
