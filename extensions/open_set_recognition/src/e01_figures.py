from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

EXT = Path("extensions/open_set_recognition")
OUT = EXT / "figures"

OUT.mkdir(parents=True, exist_ok=True)

baseline = pd.read_csv(
    EXT / "results/00_baseline_verification"
    / "recomputed_summary.csv"
)

combined = pd.read_csv(
    EXT / "results/01_detector_complementarity"
    / "combination_summary.csv"
)

activity = pd.read_csv(
    EXT / "results/01_detector_complementarity"
    / "primary_activity_comparison.csv"
)

# Figure 1: Per-activity complementarity
fig, ax = plt.subplots(figsize=(12, 5))

x = np.arange(len(activity))
width = 0.19

for i, method in enumerate(
    ["A", "B", "C", "ABC_union"]
):
    ax.bar(
        x + (i - 1.5) * width,
        activity[method] * 100,
        width,
        label=method
    )

ax.set_xticks(x)
ax.set_xticklabels(
    activity["activity"],
    rotation=40,
    ha="right"
)

ax.set_ylabel("Unknown recall (%)")
ax.set_ylim(0, 108)
ax.legend(ncol=4)
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

for suffix in ["png", "svg"]:
    fig.savefig(
        OUT / f"e01_activity_complementarity.{suffix}",
        dpi=300
    )

plt.close(fig)

# Figure 2: Detection and acceptance trade-off
fig, ax = plt.subplots(figsize=(8, 6))

for method, group in baseline.groupby("method"):
    group = group.sort_values("known_acceptance")

    ax.plot(
        group["known_acceptance"] * 100,
        group["unknown_recall"] * 100,
        marker="o",
        label=method
    )

for method in [
    "A+B_OR",
    "B+C_OR",
    "ABC_1of3",
    "ABC_2of3"
]:
    group = combined.loc[
        combined["combination"] == method
    ].sort_values("known_acceptance")

    ax.plot(
        group["known_acceptance"] * 100,
        group["unknown_recall"] * 100,
        marker="s",
        linestyle="--",
        label=method
    )

ax.set_xlabel("Actual known acceptance (%)")
ax.set_ylabel("Unknown recall (%)")
ax.legend(fontsize=8)
ax.grid(alpha=0.2)

fig.tight_layout()

for suffix in ["png", "svg"]:
    fig.savefig(
        OUT / f"e01_detection_tradeoff.{suffix}",
        dpi=300
    )

plt.close(fig)

print("Generated extension figures:")

for path in sorted(OUT.glob("e01_*")):
    print(path)
