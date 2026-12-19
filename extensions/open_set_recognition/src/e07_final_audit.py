from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

EXT = Path("extensions/open_set_recognition")
R = EXT / "results"
OUT = R / "07_final_synthesis"
FIG = EXT / "figures"

OUT.mkdir(parents=True, exist_ok=True)

checks = [
    ("E0", "00_baseline_verification/recomputed_loco_metrics.csv", 108),
    ("E1", "01_detector_complementarity/combination_by_activity.csv", 324),
    ("E2", "02_alternative_novelty_scores/loco_metrics.csv", 180),
    ("E3", "03_class_conditional_calibration/all_loco_metrics.csv", 540),
    ("E4.1", "04_hybrid_recognition/hybrid_loco_metrics.csv", 216),
    ("E4.2", "04_hybrid_recognition/fusion_loco_metrics.csv", 900),
    ("E5", "05_multiple_unknown_activities/pair_metrics.csv", 144),
    ("E6", "06_sensor_robustness/loco_metrics.csv", 8208),
]

audit = []

for experiment, filename, expected in checks:
    df = pd.read_csv(R / filename)

    passed = len(df) == expected

    audit.append({
        "experiment": experiment,
        "expected_rows": expected,
        "actual_rows": len(df),
        "passed": passed,
    })

    print(
        f"{experiment:5s} "
        f"{len(df):5d}/{expected:5d} "
        f"{'PASS' if passed else 'FAIL'}"
    )

pd.DataFrame(audit).to_csv(
    OUT / "completeness_audit.csv",
    index=False
)

assert all(row["passed"] for row in audit)

e3 = pd.read_csv(
    R / "03_class_conditional_calibration/all_loco_metrics.csv"
)

e4 = pd.read_csv(
    R / "04_hybrid_recognition/fusion_loco_metrics.csv"
)

e5 = pd.read_csv(
    R / "05_multiple_unknown_activities/primary_summary.csv"
)

e6 = pd.read_csv(
    R / "06_sensor_robustness/loco_metrics.csv"
)

assert not e6.duplicated([
    "unknown_class", "condition", "severity",
    "seed", "detector", "target"
]).any()

assert (e6.groupby("unknown_class").size() == 684).all()

clean = e6.loc[
    e6["condition"] == "clean"
].copy()

assert len(clean) == 216

mapping = {
    "msp": ("E3", "msp", "global"),
    "entropy": ("E3", "entropy", "global"),
    "entropy_regularized": ("E3", "entropy", "regularized"),
    "mahalanobis": ("E3", "mahalanobis", "global"),
    "ocsvm": ("E4", "ocsvm", None),
    "entropy_mahalanobis_ocsvm_max": (
        "E4", "entropy+mahalanobis+ocsvm_max", None
    ),
}

fields = [
    "known_acceptance",
    "unknown_recall",
    "known_macro_f1",
    "open_macro_f1",
    "auroc",
]

parity = []

for detector, (source, method, calibration) in mapping.items():
    if source == "E3":
        reference = e3.loc[
            (e3["score"] == method)
            & (e3["calibration"] == calibration)
        ]
    else:
        reference = e4.loc[
            e4["method"] == method
        ]

    measured = clean.loc[
        clean["detector"] == detector
    ]

    joined = measured.merge(
        reference,
        on=["unknown_class", "target"],
        suffixes=("_e6", "_reference"),
        validate="one_to_one"
    )

    assert len(joined) == 36

    for field in fields:
        diff = np.abs(
            joined[field + "_e6"]
            - joined[field + "_reference"]
        )

        parity.append({
            "detector": detector,
            "metric": field,
            "max_absolute_difference": diff.max(),
            "mean_absolute_difference": diff.mean(),
        })

parity = pd.DataFrame(parity)

parity.to_csv(
    OUT / "clean_metric_parity.csv",
    index=False
)

print("\nCLEAN METRIC PARITY")
print(parity.to_string(index=False))

# Allow small numerical differences but expose
# all discrepancies in the saved audit.
assert parity["max_absolute_difference"].max() <= 1e-4

# Primary robustness summary.
robustness = pd.read_csv(
    R / "06_sensor_robustness/primary_summary.csv"
)

labels = {
    "msp": "MSP",
    "entropy": "Entropy",
    "entropy_regularized": "Regularized entropy",
    "mahalanobis": "Mahalanobis",
    "ocsvm": "OCSVM + LR",
    "entropy_mahalanobis_ocsvm_max": "Triple fusion",
}

colors = {
    "msp": "#64748b",
    "entropy": "#c58b39",
    "entropy_regularized": "#287b87",
    "mahalanobis": "#a84e54",
    "ocsvm": "#526da5",
    "entropy_mahalanobis_ocsvm_max": "#8262a8",
}

for condition, xlabel, filename in [
    (
        "gaussian_noise",
        "Gaussian noise standard deviation",
        "e06_noise_robustness"
    ),
    (
        "random_mask",
        "Fraction of features masked",
        "e06_masking_robustness"
    ),
]:
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4.5)
    )

    for detector in labels:
        d = robustness.loc[
            (robustness["detector"] == detector)
            & robustness["condition"].isin([
                "clean", condition
            ])
        ].sort_values("severity")

        for ax, metric, ylabel in [
            (axes[0], "open_macro_f1", "Open-set macro-F1"),
            (axes[1], "known_acceptance", "Known acceptance"),
        ]:
            ax.plot(
                d["severity"], d[metric],
                marker="o",
                label=labels[detector],
                color=colors[detector],
                linewidth=2
            )

            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_ylim(0, 1.03)
            ax.grid(alpha=0.2)

    axes[0].legend(fontsize=8)

    fig.tight_layout()

    for suffix in ["png", "svg"]:
        fig.savefig(
            FIG / f"{filename}.{suffix}", dpi=300
        )

    plt.close(fig)

# Multiple-unknown recognition comparison.
fig, ax = plt.subplots(figsize=(9, 4.5))

e5 = e5.sort_values("unknown_recall_macro")

ax.barh(
    e5["detector"].map(labels),
    e5["unknown_recall_macro"] * 100,
    color=[
        colors[name]
        for name in e5["detector"]
    ]
)

ax.set_xlabel("Macro unknown recall (%)")
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

for suffix in ["png", "svg"]:
    fig.savefig(
        FIG / f"e05_multiple_unknown_recall.{suffix}",
        dpi=300
    )

plt.close(fig)

print("\nE7 COMPLETENESS AND CLEAN PARITY: PASS")
print("E7 FIGURES: COMPLETE")
