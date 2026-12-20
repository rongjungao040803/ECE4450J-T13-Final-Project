"""Draw the four-model threshold sensitivity comparison for HAPT.

Run in the ece4450j environment:
    python src/common/plot_threshold_sensitivity.py

The curves use the reported equal-weight means over all 12 LOCO runs.
"""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
TARGETS = np.array([0.90, 0.95, 0.98])
TARGET_PERCENT = TARGETS * 100

# (model key, figure label, summary file, method filter)
MODELS = (
    ("lr_prob", "LR + probability threshold",
     "logistic_regression/summary.csv", "logistic_regression"),
    ("pooled_knn_lr", "Improved pooled kNN + LR",
     "pooled_knn_lr/threshold_sensitivity.csv", None),
    ("ocsvm", "One-class SVM",
     "one_class_svm/summary.csv", "one_class_svm"),
    ("ocsvm_opt", "Optimized OCSVM",
     "one_class_svm_optimization/nu005_g05__max/optimized_summary.csv", None),
)

# Verified repository summary rows at commit 32f62b306b32116de08d488e61c59a589440a559.
# Each tuple holds (target, mean known acceptance, mean unknown recall).
# Used only for a method whose summary file is missing locally.
SNAPSHOT_RESULTS = {
    "lr_prob": (
        (0.9, 0.9000840672704502, 0.2517407089043031),
        (0.95, 0.9472549630212374, 0.16488746683584476),
        (0.98, 0.9767146628750064, 0.10930281752249689),
    ),
    "pooled_knn_lr": (
        (0.9, 0.9334942101375513, 0.57926087513298),
        (0.95, 0.9736593432160924, 0.3934682089865365),
        (0.98, 0.9914098003673136, 0.21467908706934802),
    ),
    "ocsvm": (
        (0.9, 0.9408720533699771, 0.2092101979214425),
        (0.95, 0.9650276196985988, 0.15999900977327933),
        (0.98, 0.986047277086027, 0.11029669391170703),
    ),
    "ocsvm_opt": (
        (0.9, 0.9435414085917935, 0.19499798294652385),
        (0.95, 0.9668194127552238, 0.15611282059144346),
        (0.98, 0.9855919193004046, 0.10742527544301818),
    ),
}

INK = "#203544"
MUTED = "#64747F"
GRID = "#E3E9EC"
PRIMARY = "#EDF2F5"
STYLES = {
    "lr_prob": {"color": "#426B9E", "marker": "o", "linestyle": "-", "markersize": 8.0},
    "pooled_knn_lr": {"color": "#24847D", "marker": "D", "linestyle": "-", "markersize": 8.0},
    "ocsvm": {"color": "#BC813B", "marker": "s", "linestyle": (0, (5, 2.6)), "markersize": 9.0},
    "ocsvm_opt": {"color": "#85669B", "marker": "^", "linestyle": (0, (1.5, 2.1)), "markersize": 7.5},
}


def configure_fonts():
    font_dir = Path("C:/Windows/Fonts")
    for name in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
        if (font_dir / name).is_file():
            font_manager.fontManager.addfont(font_dir / name)
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 13,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#A2AFB7",
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
        "svg.hashsalt": "hapt-threshold-sensitivity",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def load_results():
    data = {}
    for key, _, relative_path, method in MODELS:
        path = RESULTS / relative_path
        if path.is_file():
            rows = []
            with path.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    if method is not None and row.get("method") != method:
                        continue
                    target_string = row.get("target_known_acceptance", "")
                    if not target_string:
                        continue
                    target = float(target_string)
                    if target in TARGETS:
                        rows.append((target, float(row["known_acceptance_rate_mean"]),
                                     float(row["unknown_recall_mean"])))
            values = np.asarray(sorted(rows), dtype=float)
            source = path.relative_to(ROOT)
        else:
            values = np.asarray(SNAPSHOT_RESULTS[key], dtype=float)
            source = "verified GitHub snapshot"

        if values.shape != (3, 3) or not np.array_equal(values[:, 0], TARGETS):
            raise ValueError(f"{key}: expected exactly one row for each target (90%, 95%, 98%).")
        if not np.isfinite(values).all() or np.any((values[:, 1:] < 0) | (values[:, 1:] > 1)):
            raise ValueError(f"{key}: invalid acceptance or recall.")
        print(f"{key}: {source}")
        data[key] = values[:, 1:] * 100
    return data


def style_axes(ax, title, yticks, ylim):
    ax.set_title(title, loc="left", pad=15, fontsize=19, fontweight="bold", color=INK)
    ax.set_xlim(89.25, 98.75)
    ax.set_ylim(*ylim)
    ax.set_xticks(TARGET_PERCENT, ["90%", "95%", "98%"])
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xlabel("Target known acceptance", fontsize=15.5, labelpad=9)
    ax.tick_params(axis="both", which="major", length=0, pad=7, labelsize=14)
    ax.get_xticklabels()[1].set_fontweight("bold")
    ax.get_xticklabels()[1].set_color(INK)
    ax.set_axisbelow(True)
    ax.axvspan(94.63, 95.37, color=PRIMARY, zorder=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(0.9)
        ax.spines[spine].set_color("#9BA9B2")


def plot_curves(ax, results, metric_column):
    # Draw all values at the real targets. Open SVM markers keep overlapping
    # observations visible when the three lower curves nearly coincide.
    for key, _, _, _ in MODELS:
        style = STYLES[key]
        open_marker = key in {"ocsvm", "ocsvm_opt"}
        ax.plot(
            TARGET_PERCENT, results[key][:, metric_column],
            color=style["color"], linestyle=style["linestyle"],
            marker=style["marker"], markersize=style["markersize"],
            markerfacecolor="none" if open_marker else style["color"],
            markeredgecolor=style["color"] if open_marker else "white",
            markeredgewidth=1.7 if open_marker else 0.8,
            linewidth=2.35, solid_capstyle="round", dash_capstyle="round",
            zorder=6 if key == "ocsvm_opt" else 4,
        )


def model_legend(fig):
    handles = []
    for key, label, _, _ in MODELS:
        style = STYLES[key]
        open_marker = key in {"ocsvm", "ocsvm_opt"}
        handle = Line2D(
            [0], [0], label=label, linewidth=2.35, color=style["color"],
            linestyle=style["linestyle"], marker=style["marker"],
            markersize=style["markersize"],
            markerfacecolor="none" if open_marker else style["color"],
            markeredgecolor=style["color"] if open_marker else "white",
            markeredgewidth=1.7 if open_marker else 0.8,
        )
        handles.append(handle)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.98),
               ncol=4, frameon=False, fontsize=14.5, handlelength=2.25,
               handletextpad=0.58, columnspacing=1.45, borderaxespad=0)


def draw_threshold_comparison(results):
    configure_fonts()
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), facecolor="white")
    fig.subplots_adjust(left=0.082, right=0.978, top=0.78, bottom=0.188, wspace=0.25)

    style_axes(axes[0], "(a) Known Acceptance Rate", np.arange(90, 101, 2), (88.5, 100.5))
    axes[0].plot([89.25, 98.75], [89.25, 98.75],
                 color="#84949D", linestyle=(0, (3.3, 3.0)), linewidth=1.35, zorder=2)
    axes[0].annotate("Nominal target", xy=(92.0, 92.0), xytext=(92.8, 90.1),
                     fontsize=12.4, color=MUTED, ha="left", va="center",
                     arrowprops={"arrowstyle": "-", "color": "#84949D", "lw": 0.8})
    plot_curves(axes[0], results, 0)

    style_axes(axes[1], "(b) Unknown Recall", np.arange(0, 61, 10), (0, 64))
    plot_curves(axes[1], results, 1)

    # Identical legend and primary-target band link the two operating curves.
    model_legend(fig)
    fig.text(0.5, 0.045, "Mean over 12 LOCO runs   |   Shaded region marks the primary 95% target",
             ha="center", va="center", fontsize=12.4, color=MUTED)
    return fig


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    results = load_results()
    fig = draw_threshold_comparison(results)
    for extension in ("pdf", "svg"):
        output = FIGURES / f"threshold_sensitivity_comparison.{extension}"
        fig.savefig(output, facecolor="white")
        print(f"Saved {output}")
    plt.close(fig)


if __name__ == "__main__":
    main()

