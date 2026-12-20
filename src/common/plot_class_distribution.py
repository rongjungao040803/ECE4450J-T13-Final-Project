"""Plot the official HAPT class distributions as publication-ready vector figures.

Run with the ece4450j environment: python -m src.common.plot_class_distribution
"""

import matplotlib.pyplot as plt
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import font_manager

matplotlib.use("Agg")


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data/raw/HAPT"
OUTPUT_DIR = PROJECT_ROOT / "figures"
CLASS_IDS = np.arange(1, 13)
FONT = "Times New Roman"
INK = "#162A34"
MUTED = "#576772"
BASIC_COLOR = "#285A70"
TRANSITION_COLOR = "#B16B42"
GUIDE = "#DCE3E6"


def read_distribution(data_dir):
    """Read the original labels, before LOCO exclusion or fold construction."""
    activities = {}
    with (data_dir / "activity_labels.txt").open(encoding="utf-8") as handle:
        for line in handle:
            class_id, name = line.split()
            name = name.lower()
            separator = " " if int(class_id) <= 6 else "-"
            activities[int(class_id)] = name.replace(
                "_", separator).capitalize()
    if set(activities) != set(CLASS_IDS):
        raise ValueError("Expected exactly the 12 HAPT activity labels.")

    counts = {}
    for split in ("Train", "Test"):
        labels = np.loadtxt(data_dir / split /
                            f"y_{split.lower()}.txt", dtype=int, ndmin=1)
        if set(np.unique(labels)) != set(CLASS_IDS):
            raise ValueError(f"Unexpected activity IDs in {split}.")
        counts[split] = np.bincount(labels, minlength=13)[CLASS_IDS]
    counts["Combined"] = counts["Train"] + counts["Test"]
    return [activities[cid] for cid in CLASS_IDS], counts


def configure_typography():
    for weight in ("normal", "bold"):
        font_manager.findfont(font_manager.FontProperties(
            family=FONT, weight=weight), fallback_to_default=False)
    plt.rcParams.update({
        "font.family": FONT,
        "font.size": 13,
        "text.color": INK,
        "svg.fonttype": "path",  # vector outlines preserve Times New Roman in SVG viewers
        "pdf.fonttype": 42,
        "pdf.use14corefonts": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def plot_distribution(names, counts):
    configure_typography()
    fig, axes = plt.subplots(1, 4, figsize=(11.6, 5.4),
                             gridspec_kw={"width_ratios": [1.65, 2.8, 2.8, 2.8], "wspace": 0.13})
    fig.subplots_adjust(left=0.044, right=0.974, top=0.89, bottom=0.09)
    fig.suptitle("HAPT Class Distribution",
                 x=0.5, y=0.952,
                 fontsize=19, weight="bold",
                 ha="center", va="top")
    # fig.text(0.044, 0.890, "Official participant-separated training and test partitions",
    #          fontsize=13, color=MUTED, ha="left", va="top")

    rows = np.r_[np.arange(6), np.arange(7, 13)]
    colors = [BASIC_COLOR] * 6 + [TRANSITION_COLOR] * 6
    fractions = {name: values / values.sum() * 100 for name,
                 values in counts.items()}
    max_share = max(values.max() for values in fractions.values())
    scale_max = np.ceil(max_share / 5) * 5
    bar_width = 0.45
    for ax in axes:
        ax.set(xlim=(0, 1), ylim=(13.35, -2.6))
        ax.set_axis_off()

    label_ax = axes[0]
    label_ax.text(0, -2.35, "Activity", fontsize=15,
                  weight="bold", va="center")
    label_ax.text(0, -0.91, "BASIC ACTIVITIES", fontsize=10.5,
                  weight="bold", color=BASIC_COLOR, va="center")
    label_ax.text(0, 6.13, "POSTURAL TRANSITIONS", fontsize=10.5,
                  weight="bold", color=TRANSITION_COLOR, va="center")
    for name, y in zip(names, rows):
        label_ax.text(0, y, name, va="center", fontsize=13.5)

    total = counts["Combined"].sum()
    titles = {"Train": "Training", "Test": "Test", "Combined": "Combined"}
    for ax, (name, values) in zip(axes[1:], counts.items()):
        n = values.sum()
        share = fractions[name]
        ax.text(0, -2.35, titles[name], fontsize=15,
                weight="bold", va="center")
        ax.text(0, -1.71, f"{n:,} windows  |  {100 * n / total:.2f}% of all", fontsize=11.5,
                color=MUTED, va="center")
        ax.text(0, -0.91, "Share", fontsize=10.5, color=MUTED, va="center")
        ax.text(0.72, -0.91, "Count", fontsize=10.5,
                color=MUTED, va="center", ha="right")
        ax.text(0.995, -0.91, "%", fontsize=10.5,
                color=MUTED, va="center", ha="right")

        for bottom, top in ((-0.48, 5.48), (6.52, 12.48)):
            ax.vlines([0, bar_width / 2, bar_width], bottom,
                      top, color=GUIDE, linewidth=0.65, zorder=0)
        ax.barh(rows, share / scale_max * bar_width, height=0.58,
                color=colors, edgecolor="none", zorder=1)
        for y, count, percent in zip(rows, values, share):
            ax.text(0.72, y, f"{count:,}", ha="right",
                    va="center", fontsize=12.8)
            ax.text(0.995, y, f"{percent:.2f}",
                    ha="right", va="center", fontsize=12.8)
        for x, fraction, alignment in ((0, 0, "left"), (bar_width / 2, 0.5, "center"), (bar_width, 1, "right")):
            ax.text(x, 12.94, f"{fraction * scale_max:g}%",
                    color=MUTED, fontsize=10.0, ha=alignment, va="center")

    # fig.text(0.044, 0.038, f"Bars and percentages use each partition's own total. Combined includes all {total:,} windows.",
    #          fontsize=11.0, color=MUTED, ha="left", va="center")
    return fig


def main():
    names, counts = read_distribution(DATA_DIR)
    fig = plot_distribution(names, counts)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("svg", "pdf"):
        # The PDF companion allows the same vector artwork to be included by pdfLaTeX.
        target = OUTPUT_DIR / f"dataset_class_distribution.{extension}"
        fig.savefig(target, facecolor="white")
        print(f"Saved {target}")
    plt.close(fig)


if __name__ == "__main__":
    main()
