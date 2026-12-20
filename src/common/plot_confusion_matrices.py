"""Plot matched 95% confusion matrices for the four HAPT open-set models.

Run in the ece4450j environment:
    python src/common/plot_confusion_matrices.py

Each confusion matrix pools the 12 LOCO evaluations. The withheld class is
mapped to Unknown within each run, and the displayed values are row percentages.
"""
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
TARGET = 0.95
N_TEST = 3162
CLASS_IDS = [*range(1, 13), 0]
CLASS_NAMES = [
    "Walking", "Walking upstairs", "Walking downstairs", "Sitting",
    "Standing", "Laying", "Stand-to-sit", "Sit-to-stand", "Sit-to-lie",
    "Lie-to-sit", "Stand-to-lie", "Lie-to-stand", "Unknown",
]
SHORT_NAMES = [
    "Walk", "Up", "Down", "Sit", "Stand", "Lay",
    "St→Si", "Si→St", "Si→Li", "Li→Si", "St→Li", "Li→St", "Unk.",
]
TEST_SUPPORT = np.array([496, 471, 420, 508, 556, 545, 23, 10, 32, 25, 49, 27])

MODELS = (
    ("lr_probability", "(a) LR + probability threshold",
     "logistic_regression/predictions", "logistic_regression"),
    ("pooled_knn_lr", "(b) Improved pooled kNN + LR",
     "pooled_knn_lr/predictions", "pooled_knn_lr"),
    ("one_class_svm", "(c) One-class SVM",
     "one_class_svm/predictions", "one_class_svm"),
    ("optimized_ocsvm", "(d) Optimized one-class SVM",
     "one_class_svm_optimization/nu005_g05__max/optimized_predictions",
     "one_class_svm"),
)

# Compact count snapshots from the project's GitHub results on main
# (commit 32f62b306b32116de08d488e61c59a589440a559).
# Source: https://github.com/rongjungao040803/ECE4450J-T13-Final-Project/tree/main/results
# The threshold, SVM and optimized-SVM snapshots were aggregated from all
# 3162 saved predictions at target 0.95 in each of the 12 LOCO files.
# The pooled kNN snapshot is the repository's primary_confusion_matrix_counts.csv.
# Complete local prediction sets take precedence over these offline snapshots.
SNAPSHOT_COUNTS = {
    "lr_probability": [
        [5372, 0, 24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 60],
        [107, 4689, 0, 0, 0, 0, 5, 0, 0, 0, 4, 0, 376],
        [57, 83, 4176, 0, 0, 0, 0, 0, 0, 0, 0, 0, 304],
        [0, 9, 0, 4736, 385, 11, 0, 0, 0, 0, 0, 0, 447],
        [0, 0, 0, 100, 5826, 0, 4, 0, 0, 0, 0, 0, 186],
        [0, 0, 0, 0, 68, 5831, 0, 0, 0, 0, 0, 0, 96],
        [0, 0, 0, 19, 7, 0, 169, 0, 0, 0, 6, 0, 52],
        [0, 0, 0, 0, 0, 0, 0, 104, 0, 0, 0, 0, 6],
        [0, 0, 0, 0, 0, 0, 1, 0, 199, 0, 75, 0, 77],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 178, 0, 46, 51],
        [1, 1, 0, 11, 1, 0, 0, 0, 65, 2, 359, 1, 98],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 29, 16, 171, 81],
        [306, 603, 192, 1000, 487, 4, 11, 0, 34, 48, 34, 51, 392],
    ],
    "pooled_knn_lr": [
        [5411, 11, 33, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
        [246, 4880, 16, 0, 1, 0, 9, 0, 0, 0, 21, 0, 8],
        [84, 193, 4324, 0, 0, 0, 0, 0, 0, 0, 0, 0, 19],
        [0, 4, 0, 4943, 569, 8, 9, 0, 0, 0, 1, 0, 54],
        [5, 0, 0, 195, 5898, 0, 11, 0, 0, 0, 0, 0, 7],
        [0, 0, 0, 0, 27, 5800, 0, 0, 0, 0, 0, 0, 168],
        [0, 3, 0, 1, 11, 0, 151, 0, 0, 0, 13, 0, 74],
        [0, 0, 0, 0, 0, 0, 0, 35, 0, 0, 0, 0, 75],
        [0, 0, 0, 1, 0, 0, 3, 1, 186, 0, 55, 0, 106],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 136, 0, 54, 85],
        [1, 0, 0, 12, 1, 0, 0, 0, 90, 0, 232, 0, 203],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 48, 5, 123, 121],
        [379, 635, 292, 548, 494, 6, 65, 1, 12, 17, 33, 11, 669],
    ],
    "one_class_svm": [
        [4807, 69, 488, 0, 0, 0, 1, 0, 0, 0, 0, 2, 89],
        [67, 4603, 109, 0, 0, 0, 271, 0, 0, 0, 48, 57, 26],
        [903, 584, 2925, 0, 0, 0, 22, 0, 0, 0, 0, 4, 182],
        [0, 0, 0, 4578, 393, 271, 4, 12, 12, 0, 18, 76, 224],
        [0, 0, 0, 1342, 4386, 53, 16, 2, 1, 0, 22, 63, 231],
        [0, 0, 0, 0, 0, 5547, 0, 1, 0, 0, 3, 66, 378],
        [0, 0, 0, 0, 0, 0, 187, 3, 14, 0, 18, 9, 22],
        [0, 0, 0, 0, 0, 0, 11, 87, 0, 0, 0, 1, 11],
        [0, 0, 0, 0, 0, 0, 2, 0, 197, 0, 129, 1, 23],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 166, 0, 107, 1],
        [0, 0, 0, 0, 0, 0, 2, 0, 100, 1, 404, 13, 19],
        [0, 0, 0, 0, 0, 0, 10, 0, 0, 57, 21, 198, 11],
        [406, 265, 422, 498, 275, 212, 188, 2, 34, 28, 66, 58, 708],
    ],
    "optimized_ocsvm": [
        [4515, 288, 544, 0, 0, 0, 3, 0, 0, 0, 0, 34, 72],
        [39, 4271, 95, 0, 0, 0, 335, 0, 0, 0, 30, 388, 23],
        [1009, 537, 2772, 0, 0, 0, 38, 0, 0, 0, 0, 123, 141],
        [0, 0, 0, 4653, 358, 228, 0, 11, 9, 4, 2, 96, 227],
        [0, 0, 0, 1564, 4141, 106, 6, 2, 8, 0, 3, 69, 217],
        [0, 0, 0, 0, 0, 5541, 0, 0, 0, 0, 2, 61, 391],
        [0, 0, 0, 0, 0, 0, 170, 4, 21, 0, 11, 27, 20],
        [0, 0, 0, 0, 0, 0, 12, 75, 0, 0, 0, 12, 11],
        [0, 0, 0, 0, 0, 0, 3, 0, 193, 0, 131, 3, 22],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 126, 0, 148, 1],
        [0, 0, 0, 1, 0, 0, 25, 0, 134, 1, 334, 26, 18],
        [0, 0, 0, 0, 0, 0, 11, 0, 0, 38, 12, 225, 11],
        [333, 323, 350, 506, 275, 217, 206, 4, 29, 23, 37, 181, 678],
    ],
}

INK = "#223846"
MUTED = "#5A6D77"
BASIC = "#285A70"
TRANSITION = "#A06935"
UNKNOWN = "#A24F4D"
GRID = "#FFFFFF"


def configure_typography():
    font_dir = Path("C:/Windows/Fonts")
    for name in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
        if (font_dir / name).is_file():
            font_manager.fontManager.addfont(font_dir / name)
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 12,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#CBD6DA",
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
        "svg.hashsalt": "hapt-confusion-95",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def canonical_label(value):
    return re.sub(r"[\s_-]+", "", str(value).strip().lower())


LABEL_TO_ID = {canonical_label(label): cid for cid, label in zip(CLASS_IDS, CLASS_NAMES)}


def label_ids(values):
    ids = values.map(lambda value: LABEL_TO_ID.get(canonical_label(value)))
    if ids.isna().any():
        raise ValueError(f"Unexpected activity labels: {values[ids.isna()].unique()}")
    return ids.to_numpy(dtype=int)


def matrix_indices(ids):
    ids = np.asarray(ids, dtype=int)
    if not np.isin(ids, CLASS_IDS).all():
        raise ValueError(f"Invalid evaluation label IDs: {np.unique(ids)}")
    return np.where(ids == 0, 12, ids - 1)


def read_loco_predictions(path, method, withheld, official_labels):
    header = pd.read_csv(path, nrows=0).columns
    sample_col = "test_row_index" if "test_row_index" in header else "sample_index"
    usecols = [
        "method", "unknown_class_id", "target_known_acceptance", sample_col,
        "true_activity_id", "evaluation_label", "predicted_label",
    ]
    pred_col = next(
        (col for col in ("predicted_label_id", "predicted_activity_id") if col in header),
        None,
    )
    if pred_col is not None:
        usecols.append(pred_col)
    if "evaluation_label_id" in header:
        usecols.append("evaluation_label_id")

    rows = pd.read_csv(path, usecols=usecols)
    selected = rows.loc[
        (rows["method"] == method)
        & np.isclose(rows["target_known_acceptance"], TARGET)
        & (rows["unknown_class_id"] == withheld)
    ].sort_values(sample_col)
    sample_ids = selected[sample_col].to_numpy(dtype=int)
    if not np.array_equal(sample_ids, np.arange(N_TEST)):
        raise ValueError(f"Missing or duplicated test windows in {path} at target {TARGET}.")

    original = selected["true_activity_id"].to_numpy(dtype=int)
    if not np.array_equal(np.bincount(original, minlength=13)[1:], TEST_SUPPORT):
        raise ValueError(f"Unexpected test class support in {path}.")
    if official_labels is not None and not np.array_equal(original, official_labels):
        raise ValueError(f"Saved test labels differ from the original HAPT order: {path}.")

    actual = np.where(original == withheld, 0, original)
    predicted = label_ids(selected["predicted_label"])
    if not np.array_equal(label_ids(selected["evaluation_label"]), actual):
        raise ValueError(f"Evaluation labels do not match LOCO mapping in {path}.")
    if "evaluation_label_id" in selected and not np.array_equal(
        selected["evaluation_label_id"].to_numpy(dtype=int), actual
    ):
        raise ValueError(f"Evaluation label IDs do not match LOCO mapping in {path}.")
    if pred_col is not None and not np.array_equal(
        selected[pred_col].to_numpy(dtype=int), predicted
    ):
        raise ValueError(f"Prediction IDs and labels disagree in {path}.")
    if np.any(predicted == withheld):
        raise ValueError(f"Model predicted the withheld activity in {path}.")

    matrix = np.zeros((13, 13), dtype=np.int64)
    np.add.at(matrix, (matrix_indices(actual), matrix_indices(predicted)), 1)
    return matrix


def validate_counts(matrix, model):
    expected = np.r_[11 * TEST_SUPPORT, N_TEST]
    if matrix.shape != (13, 13) or np.any(matrix < 0):
        raise ValueError(f"Invalid confusion matrix for {model}.")
    if not np.array_equal(matrix.sum(axis=1), expected):
        raise ValueError(f"Incorrect pooled row supports for {model}.")


def load_confusion_counts():
    official_path = ROOT / "data" / "raw" / "HAPT" / "Test" / "y_test.txt"
    official_labels = np.loadtxt(official_path, dtype=int) if official_path.is_file() else None
    matrices = {}
    for key, _, relative_path, method in MODELS:
        paths = [RESULTS / relative_path / f"unknown_{cid:02d}.csv" for cid in range(1, 13)]
        if all(path.is_file() for path in paths):
            counts = np.zeros((13, 13), dtype=np.int64)
            for cid, path in enumerate(paths, 1):
                counts += read_loco_predictions(path, method, cid, official_labels)
            print(f"{key}: recomputed from 12 local prediction files")
        else:
            counts = np.asarray(SNAPSHOT_COUNTS[key], dtype=np.int64)
            print(f"{key}: using the verified GitHub count snapshot")
        validate_counts(counts, key)
        if not np.array_equal(counts, SNAPSHOT_COUNTS[key]):
            print(f"{key}: local results differ from the archived snapshot")
        print(f"  total={counts.sum():,}, pooled unknown recall={100*counts[-1,-1]/N_TEST:.2f}%")
        matrices[key] = counts
    return matrices


def heatmap(ax, counts, title, cmap, norm):
    shares = counts / counts.sum(axis=1, keepdims=True) * 100
    cell_edges = np.arange(14) - 0.5
    ax.pcolormesh(cell_edges, cell_edges, shares, cmap=cmap, norm=norm,
                  shading="flat", edgecolors=GRID, linewidth=0.55,
                  antialiased=False, rasterized=False)
    ax.set_title(title, loc="left", fontsize=16.4, fontweight="bold", pad=11, color=INK)
    ax.set_xticks(np.arange(13), SHORT_NAMES, rotation=37, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(13), CLASS_NAMES)
    ax.tick_params(axis="both", which="major", length=0, labelsize=11.4, pad=4)
    ax.tick_params(axis="both", which="minor", length=0)
    colors = [BASIC] * 6 + [TRANSITION] * 6 + [UNKNOWN]
    for labels in (ax.get_xticklabels(), ax.get_yticklabels()):
        for tick, color in zip(labels, colors):
            tick.set_color(color)

    for boundary, color in ((5.5, "#A7BFC2"), (11.5, "#CE9D76")):
        ax.axhline(boundary, color=color, linewidth=1.25)
        ax.axvline(boundary, color=color, linewidth=1.25)
    for spine in ax.spines.values():
        spine.set_linewidth(0.9)
        spine.set_color("#B8C9CC")

    for row, col in np.ndindex(shares.shape):
        value = shares[row, col]
        if value < 0.1:
            continue
        color = "white" if value >= 63 else (MUTED if value < 5 else INK)
        label = "100" if np.isclose(value, 100) else f"{value:.1f}"
        ax.text(col, row, label, ha="center", va="center",
                fontsize=11.2, color=color,
                fontweight="bold" if row == col else "normal")
    ax.set_xlim(-0.5, 12.5)
    ax.set_ylim(12.5, -0.5)
    ax.set_aspect("equal")


def draw_confusion_matrices(matrices):
    configure_typography()
    cmap = LinearSegmentedColormap.from_list("hapt_teal", [
        (0.00, "#F5F8F8"), (0.10, "#D9ECEB"), (0.30, "#9DCEC8"),
        (0.55, "#60A5A5"), (0.78, "#287A86"), (1.00, "#123D55"),
    ])
    norm = Normalize(vmin=0, vmax=100)
    fig_width, fig_height = 12.8, 10.8
    square = 4.04
    fig = plt.figure(figsize=(fig_width, fig_height), facecolor="white")

    positions = ((0.126, 0.556), (0.563, 0.556), (0.126, 0.105), (0.563, 0.105))
    for (key, title, _, _), (x, y) in zip(MODELS, positions):
        ax = fig.add_axes([x, y, square / fig_width, square / fig_height])
        heatmap(ax, matrices[key], title, cmap, norm)

    fig.text(0.505, 0.986, "95% known-acceptance target", ha="center", va="top",
             fontsize=18.3, color=INK, fontweight="bold")
    fig.text(0.018, 0.510, "True evaluation label", rotation=90,
             ha="center", va="center", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.505, 0.040, "Predicted label", ha="center", va="center",
             fontsize=14, fontweight="bold", color=INK)
    fig.text(0.505, 0.016,
             "Row-normalized counts pooled over 12 LOCO runs (Unknown is window-weighted). "
             "Cells below 0.1% are unlabelled.",
             ha="center", va="center", fontsize=11.6, color=MUTED)

    cax = fig.add_axes([0.922, 0.248, 0.015, 0.542])
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    colorbar.solids.set_rasterized(False)
    colorbar.set_ticks(np.arange(0, 101, 20))
    colorbar.ax.tick_params(labelsize=12, length=3, color=MUTED)
    colorbar.outline.set_edgecolor("#B8C9CC")
    colorbar.outline.set_linewidth(0.8)
    colorbar.set_label("Row-normalized share (%)", fontsize=13, labelpad=11, color=INK)
    return fig


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    matrices = load_confusion_counts()
    fig = draw_confusion_matrices(matrices)
    for suffix in ("pdf", "svg"):
        path = FIGURES / f"confusion_matrices_95.{suffix}"
        fig.savefig(path, facecolor="white")
        print(f"Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()

