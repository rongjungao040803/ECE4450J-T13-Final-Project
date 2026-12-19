from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path.cwd()
EXT = ROOT / "extensions/open_set_recognition"

OUT0 = EXT / "results/00_baseline_verification"
OUT1 = EXT / "results/01_detector_complementarity"

OUT0.mkdir(parents=True, exist_ok=True)
OUT1.mkdir(parents=True, exist_ok=True)

RAW = ROOT.parent / "part_a_local/data/raw/HAPT/Test"

METHODS = {
    "A": "logistic_regression",
    "B": "pooled_knn_lr",
    "C": "one_class_svm",
}

TARGETS = [0.90, 0.95, 0.98]
CLASSES = list(range(1, 13))

NAMES = {
    0: "Unknown",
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


def normalize_name(s):
    return "".join(c for c in str(s).lower() if c.isalnum())


LABEL_MAP = {
    normalize_name(name): idx
    for idx, name in NAMES.items()
}


def encode_labels(series):
    result = series.map(
        lambda x: LABEL_MAP.get(normalize_name(x))
    )

    if result.isna().any():
        raise ValueError(
            f"Unrecognized labels: "
            f"{series[result.isna()].unique()}"
        )

    return result.to_numpy(dtype=int)


raw_y = np.loadtxt(
    RAW / "y_test.txt", dtype=int
).reshape(-1)

raw_subjects = np.loadtxt(
    RAW / "subject_id_test.txt", dtype=int
).reshape(-1)

assert len(raw_y) == 3162
assert len(np.unique(raw_subjects)) == 9
assert set(raw_y) == set(CLASSES)


def load_predictions(method, unknown, target):
    path = (
        ROOT / "results" / METHODS[method]
        / "predictions" / f"unknown_{unknown:02d}.csv"
    )

    df = pd.read_csv(path)

    df = df.loc[
        np.isclose(
            df["target_known_acceptance"].fillna(-1),
            target
        )
    ].copy()

    if method == "C":
        df = df.rename(
            columns={"sample_index": "test_row_index"}
        )

    df = df.sort_values("test_row_index")

    assert len(df) == len(raw_y), (method, unknown, target)
    assert df["test_row_index"].is_unique

    np.testing.assert_array_equal(
        df["test_row_index"].to_numpy(),
        np.arange(len(raw_y))
    )

    np.testing.assert_array_equal(
        df["true_activity_id"].to_numpy(),
        raw_y
    )

    np.testing.assert_array_equal(
        df["subject_id"].to_numpy(),
        raw_subjects
    )

    assert (df["unknown_class_id"] == unknown).all()

    expected = np.where(raw_y == unknown, 0, raw_y)

    np.testing.assert_array_equal(
        encode_labels(df["evaluation_label"]),
        expected
    )

    if method == "A":
        pred = df["predicted_label_id"].to_numpy(dtype=int)
    else:
        pred = encode_labels(df["predicted_label"])

    score = df["novelty_score"].to_numpy(dtype=float)
    threshold = df["rejection_threshold"].to_numpy(dtype=float)

    assert np.isfinite(score).all()
    assert np.isfinite(threshold).all()
    assert np.allclose(threshold, threshold[0])

    rejected = df["was_rejected"].astype(str).str.lower()

    assert rejected.isin(
        ["true", "false", "0", "1"]
    ).all()

    rejected = rejected.isin(["true", "1"]).to_numpy()

    np.testing.assert_array_equal(rejected, pred == 0)
    np.testing.assert_array_equal(rejected, score > threshold)

    return {
        "pred": pred,
        "score": score,
        "reject": rejected,
    }


def detection_metrics(reject, unknown):
    is_unknown = raw_y == unknown
    is_known = ~is_unknown

    return {
        "known_acceptance": float(
            (~reject[is_known]).mean()
        ),
        "unknown_recall": float(
            reject[is_unknown].mean()
        ),
        "known_rejected": int(
            reject[is_known].sum()
        ),
        "unknown_detected": int(
            reject[is_unknown].sum()
        ),
        "known_support": int(is_known.sum()),
        "unknown_support": int(is_unknown.sum()),
    }


def classification_metrics(pred, unknown):
    y_eval = np.where(raw_y == unknown, 0, raw_y)
    known_labels = [c for c in CLASSES if c != unknown]

    return {
        "known_macro_f1": f1_score(
            y_eval, pred,
            labels=known_labels,
            average="macro",
            zero_division=0
        ),
        "open_macro_f1": f1_score(
            y_eval, pred,
            labels=[0] + known_labels,
            average="macro",
            zero_division=0
        ),
    }


baseline_rows = []
combination_rows = []
overlap_rows = []
pattern_rows = []
failure_rows = []

print("Starting baseline verification and detector analysis")
print(f"Test samples: {len(raw_y)}")
print(f"Test subjects: {len(np.unique(raw_subjects))}")

for unknown in CLASSES:
    print(
        f"LOCO {unknown:02d}: {NAMES[unknown]}",
        flush=True
    )

    for target in TARGETS:
        data = {
            m: load_predictions(m, unknown, target)
            for m in METHODS
        }

        masks = {
            m: data[m]["reject"]
            for m in METHODS
        }

        is_unknown = raw_y == unknown

        # E0: independently recompute baseline metrics.
        for m in METHODS:
            baseline_rows.append({
                "method": m,
                "unknown_class": unknown,
                "activity": NAMES[unknown],
                "target": target,
                **detection_metrics(masks[m], unknown),
                **classification_metrics(
                    data[m]["pred"], unknown
                ),
                "auroc": roc_auc_score(
                    is_unknown,
                    data[m]["score"]
                ),
            })

        # E1: pairwise detector agreement.
        for a, b in combinations(METHODS, 2):
            for group, selection in [
                ("known", ~is_unknown),
                ("unknown", is_unknown),
            ]:
                ra = masks[a][selection]
                rb = masks[b][selection]

                intersection = (ra & rb).sum()
                union = (ra | rb).sum()

                overlap_rows.append({
                    "unknown_class": unknown,
                    "activity": NAMES[unknown],
                    "target": target,
                    "pair": f"{a}+{b}",
                    "group": group,
                    "support": int(selection.sum()),
                    "both_reject": int(intersection),
                    "only_first": int((ra & ~rb).sum()),
                    "only_second": int((~ra & rb).sum()),
                    "neither_reject": int((~ra & ~rb).sum()),
                    "jaccard": (
                        intersection / union
                        if union else np.nan
                    ),
                })

        # All pairwise OR and AND combinations.
        for a, b in combinations(METHODS, 2):
            for rule, reject in [
                ("OR", masks[a] | masks[b]),
                ("AND", masks[a] & masks[b]),
            ]:
                combination_rows.append({
                    "combination": f"{a}+{b}_{rule}",
                    "unknown_class": unknown,
                    "activity": NAMES[unknown],
                    "target": target,
                    **detection_metrics(reject, unknown),
                })

        votes = np.stack(
            [masks[m] for m in METHODS]
        ).sum(axis=0)

        # Three-detector voting.
        for required in [1, 2, 3]:
            combination_rows.append({
                "combination": f"ABC_{required}of3",
                "unknown_class": unknown,
                "activity": NAMES[unknown],
                "target": target,
                **detection_metrics(
                    votes >= required, unknown
                ),
            })

        # Unknown sample detection patterns.
        for code in range(8):
            pattern = (
                int(bool(code & 4)),
                int(bool(code & 2)),
                int(bool(code & 1)),
            )

            selected = (
                (masks["A"] == pattern[0])
                & (masks["B"] == pattern[1])
                & (masks["C"] == pattern[2])
            )

            pattern_rows.append({
                "unknown_class": unknown,
                "activity": NAMES[unknown],
                "target": target,
                "A_reject": pattern[0],
                "B_reject": pattern[1],
                "C_reject": pattern[2],
                "unknown_count": int(
                    (selected & is_unknown).sum()
                ),
                "known_count": int(
                    (selected & ~is_unknown).sum()
                ),
            })

        # Which labels receive falsely accepted unknowns?
        if np.isclose(target, 0.95):
            for m in METHODS:
                missed = is_unknown & ~masks[m]
                labels, counts = np.unique(
                    data[m]["pred"][missed],
                    return_counts=True
                )

                for label, count in zip(labels, counts):
                    failure_rows.append({
                        "method": m,
                        "unknown_class": unknown,
                        "unknown_activity": NAMES[unknown],
                        "predicted_activity": NAMES[label],
                        "count": int(count),
                        "fraction_of_unknown": (
                            count / is_unknown.sum()
                        ),
                    })


baseline = pd.DataFrame(baseline_rows)
combined = pd.DataFrame(combination_rows)
overlap = pd.DataFrame(overlap_rows)
patterns = pd.DataFrame(pattern_rows)
failures = pd.DataFrame(failure_rows)

baseline_metrics = [
    "known_acceptance",
    "unknown_recall",
    "known_macro_f1",
    "open_macro_f1",
    "auroc",
]

baseline_summary = (
    baseline.groupby(["method", "target"])[baseline_metrics]
    .mean()
    .reset_index()
)

combination_summary = (
    combined.groupby(["combination", "target"])[
        ["known_acceptance", "unknown_recall"]
    ]
    .mean()
    .reset_index()
)

baseline.to_csv(
    OUT0 / "recomputed_loco_metrics.csv", index=False
)

baseline_summary.to_csv(
    OUT0 / "recomputed_summary.csv", index=False
)

combined.to_csv(
    OUT1 / "combination_by_activity.csv", index=False
)

combination_summary.to_csv(
    OUT1 / "combination_summary.csv", index=False
)

overlap.to_csv(
    OUT1 / "pairwise_overlap.csv", index=False
)

patterns.to_csv(
    OUT1 / "detection_patterns.csv", index=False
)

failures.to_csv(
    OUT1 / "false_acceptance_patterns.csv", index=False
)

primary = baseline.loc[
    np.isclose(baseline["target"], 0.95)
]

recall_table = primary.pivot(
    index=["unknown_class", "activity"],
    columns="method",
    values="unknown_recall"
)

union = combined.loc[
    np.isclose(combined["target"], 0.95)
    & (combined["combination"] == "ABC_1of3")
].set_index(["unknown_class", "activity"])

recall_table["ABC_union"] = union["unknown_recall"]

recall_table["union_gain_over_best"] = (
    recall_table["ABC_union"]
    - recall_table[["A", "B", "C"]].max(axis=1)
)

recall_table["missed_by_all"] = (
    1 - recall_table["ABC_union"]
)

recall_table.to_csv(
    OUT1 / "primary_activity_comparison.csv"
)

print("\n" + "=" * 80)
print("E0: RECOMPUTED BASELINE METRICS")
print("=" * 80)
print(baseline_summary.round(4).to_string(index=False))

print("\n" + "=" * 80)
print("E1: PRIMARY DETECTOR COMBINATIONS")
print("=" * 80)

print(
    combination_summary.loc[
        np.isclose(combination_summary["target"], 0.95)
    ].sort_values(
        "unknown_recall", ascending=False
    ).round(4).to_string(index=False)
)

print("\n" + "=" * 80)
print("E1: UNKNOWN RECALL BY ACTIVITY (%)")
print("=" * 80)
print((recall_table * 100).round(2).to_string())

print("\nMean missed-by-all rate:",
      round(recall_table["missed_by_all"].mean() * 100, 2),
      "%")

print("\nAll sample alignment assertions passed.")
print("E0 metric recomputation: COMPLETE")
print("E1 detector complementarity: COMPLETE")
