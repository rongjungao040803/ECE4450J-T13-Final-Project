"""Illustrate the three score terms used by the Route B novelty gate.

Run with the project environment:
    python src/pooled_knn_lr/plot_route_b_components.py

The neighborhood geometry is illustrative. Equations and settings follow
route_b_pooled_knn_lr_best.ipynb.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon

from plot_route_b_architecture import (
    BLUE, BLUE_DARK, BLUE_LIGHT, GOLD, GOLD_LIGHT, INK, MUTED, TEAL,
    TEAL_DARK, TEAL_LIGHT, WHITE, box, configure_fonts, label, point, wire,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "figures"
PANEL = 7.0
GAP = 0.18
MARGIN = 0.13

TEAL_EDGE = "#A9CDC5"
BLUE_EDGE = "#B2C7E1"
GOLD_EDGE = "#DEC498"
TEAL_BG = "#F4FAF8"
BLUE_BG = "#F3F6FB"
GOLD_BG = "#FCF8F0"
DISTANCE = "#789892"


def panel_base(ax, title, subtitle, color, background, edge):
    ax.set(xlim=(0, PANEL), ylim=(0, PANEL), aspect="equal")
    ax.set_axis_off()
    box(ax, 0.035, 0.035, 6.93, 6.93, face=background, edge=edge,
        radius=0.19, lw=1.05, z=0)
    label(ax, 0.32, 6.60, title, 21, color=color, bold=True, align="left")
    label(ax, 0.33, 6.14, subtitle, 13.1, color=MUTED, align="left")


def radius_ring(ax, xy, radius, edge, face):
    ax.add_patch(Circle(xy, radius, ec=edge, fc=face, lw=1.0,
                        linestyle=(0, (4, 2.5)), zorder=3))


def distance_line(ax, a, b, color=DISTANCE, dashed=False):
    wire(ax, [a, b], color=color, lw=1.10, dashed=dashed, arrow=False, z=5)


def draw_pool(ax):
    panel_base(ax, "(a) Pooled KNN", "Estimate local support in the pooled LDA space.",
               TEAL_DARK, TEAL_BG, TEAL_EDGE)

    # The shared pool is shown through one query and three illustrative classes.
    box(ax, 0.30, 3.56, 6.40, 2.27, face=WHITE, edge=TEAL_EDGE, radius=0.14)
    label(ax, 0.52, 5.58, "All 11 known classes", 14.4, color=TEAL_DARK,
          bold=True, align="left")
    label(ax, 4.10, 5.58, "Sorted distances", 14.4, color=TEAL_DARK,
          bold=True, align="left")
    q = (1.94, 4.64)
    nearest = [(1.52, 4.62, TEAL), (2.25, 4.18, BLUE), (2.47, 5.07, GOLD)]
    radius_ring(ax, q, 0.685, "#8FBEB3", "#E9F5F0")
    for x, y, color in nearest:
        distance_line(ax, q, (x, y))
        point(ax, x, y, color, size=37)
    for x, y, color in [
        (0.84, 4.91, TEAL), (1.00, 4.22, TEAL), (1.21, 5.23, GOLD),
        (2.87, 4.28, BLUE), (3.10, 4.80, BLUE), (2.94, 5.20, GOLD),
    ]:
        point(ax, x, y, color, size=28)
    point(ax, *q, INK, size=72, marker="D")
    label(ax, 1.63, 4.83, r"$d_{(1)}$", 12.7, color=TEAL_DARK)
    label(ax, 2.40, 4.38, r"$d_{(2)}$", 12.7, color=BLUE_DARK)
    label(ax, 2.42, 5.22, r"$d_{(3)}$", 12.7, color=GOLD)
    point(ax, 0.61, 3.80, INK, size=32, marker="D")
    label(ax, 0.77, 3.80, "Query", 11.7, color=MUTED, align="left")
    point(ax, 1.83, 3.80, TEAL, size=25)
    label(ax, 1.99, 3.80, "Reference", 11.7, color=MUTED, align="left")
    wire(ax, [(3.28, 4.63), (3.89, 4.63)], color=TEAL, lw=1.45)

    # Sorted illustrative Euclidean distances, with the first three highlighted.
    lengths = (0.60, 0.82, 1.13, 1.48)
    for index, length in enumerate(lengths):
        y = 5.16 - index * 0.36
        label(ax, 4.10, y, rf"$d_{{({index + 1})}}$", 13.0, align="left")
        box(ax, 4.72, y - 0.090, 1.55, 0.18, face="#EFF3F3", edge="none",
            radius=0.04, lw=0)
        box(ax, 4.72, y - 0.090, length, 0.18,
            face=TEAL if index < 3 else "#B2C3C6", edge="none", radius=0.04, lw=0, z=5)
    label(ax, 5.23, 3.80, "Euclidean distance, k = 3", 11.8, color=MUTED)

    label(ax, 3.50, 3.25, "Two distance summaries", 15.8, color=TEAL_DARK, bold=True)
    for x in (0.30, 3.57):
        box(ax, x, 1.76, 3.13, 1.24, face=WHITE, edge=TEAL_EDGE, radius=0.12)
    label(ax, 1.865, 2.73, "Mean distance", 15.2, color=TEAL_DARK, bold=True)
    label(ax, 1.865, 2.20, r"$d_k=\frac{1}{k}\sum_{i=1}^{k}d_{(i)}$", 16.4)
    label(ax, 5.135, 2.73, "Kth distance", 15.2, color=TEAL_DARK, bold=True)
    label(ax, 5.135, 2.22, r"$d_k=d_{(k)}$", 20.0)
    wire(ax, [(1.865, 1.76), (1.865, 1.56), (3.50, 1.56), (3.50, 1.34)],
         color=TEAL, lw=1.2)
    wire(ax, [(5.135, 1.76), (5.135, 1.56), (3.50, 1.56)],
         color=TEAL, lw=1.2, arrow=False)

    box(ax, 0.30, 0.30, 6.40, 1.04, face=TEAL_LIGHT, edge=TEAL_EDGE, radius=0.13)
    label(ax, 1.92, 1.06, "Base novelty score", 14.1, color=TEAL_DARK, bold=True)
    label(ax, 1.92, 0.62, r"$\log(d_k+\epsilon)$", 19.5, color=INK)
    ax.plot([3.57, 3.57], [0.49, 1.16], c=TEAL_EDGE, lw=1.0, zorder=4)
    label(ax, 5.07, 1.00, "k = 3, 9, 21, 35", 13.6, color=TEAL_DARK, bold=True)
    label(ax, 5.07, 0.63, "Selected by proxy-class CV", 11.9, color=MUTED)


def draw_transition(ax):
    panel_base(ax, "(b) Transition credit", "Protect rare transitions with cross-subject evidence.",
               GOLD, GOLD_BG, GOLD_EDGE)

    box(ax, 0.30, 3.79, 6.40, 2.04, face=WHITE, edge=GOLD_EDGE, radius=0.14)
    label(ax, 0.52, 5.58, "Route to the nearest class", 14.2, color=GOLD,
          bold=True, align="left")
    q = (1.91, 4.75)
    a = (1.54, 4.93)
    b = (2.29, 4.34)
    competitor = (3.16, 5.10)
    radius_ring(ax, q, 0.64, "#CDA765", "#FAF1DD")
    distance_line(ax, q, a, GOLD)
    distance_line(ax, q, b, GOLD)
    distance_line(ax, q, competitor, BLUE, dashed=True)
    for x, y in [(0.98, 4.66), (1.18, 5.21), (0.95, 4.14)]:
        point(ax, x, y, "#D9B977", size=24)
    for x, y in [(3.50, 4.93), (3.39, 5.32)]:
        point(ax, x, y, BLUE, size=24)
    point(ax, *a, GOLD, size=45, marker="o")
    point(ax, *b, GOLD, size=45, marker="s")
    point(ax, *competitor, BLUE, size=40)
    point(ax, *q, INK, marker="D", size=71)
    label(ax, 1.56, 4.64, r"$d_1$", 13.0, color=GOLD)
    label(ax, 2.44, 4.55, r"$d_{\rm cross}$", 12.5, color=GOLD)
    label(ax, 2.69, 5.07, r"$d_2$", 13.0, color=BLUE_DARK)
    label(ax, 1.46, 4.13, r"$R_c$", 13.0, color=GOLD)
    label(ax, 3.05, 4.00, "Next class", 11.3, color=BLUE_DARK)

    ax.plot([3.77, 3.77], [4.04, 5.40], c="#E7D9BF", lw=0.9, zorder=4)
    label(ax, 3.99, 5.58, "Same-class support", 13.7, bold=True,
          color=GOLD, align="left")
    point(ax, 4.11, 5.14, GOLD, size=34, marker="o")
    label(ax, 4.29, 5.14, "Subject A", 12.0, align="left")
    point(ax, 5.36, 5.14, GOLD, size=34, marker="s")
    label(ax, 5.54, 5.14, "Subject B", 12.0, align="left")
    label(ax, 3.99, 4.76, r"Class radius $R_c$", 13.5, color=GOLD, bold=True, align="left")
    label(ax, 3.99, 4.29, "90th percentile of\ncross-subject nearest\nneighbor distances",
          11.8, color=MUTED, align="left")

    # The class-level features are converted into the three factors of the credit.
    cards = (
        (0.30, "Local support", r"$\rho=d_{\rm cross}/R_c$",
         "Small ratio gives\nstrong support", 13.4),
        (2.50, "Class gap", r"$g=(d_2+\epsilon)/(d_1+\epsilon)$",
         "Large gap gives\nstrong evidence", 12.0),
        (4.70, "Class rarity", r"$r_c=\log_2(N_{\rm med}/N_c)$",
         "Transition counts\nClipped to [−1, 1]", 12.0),
    )
    for x, title, formula, detail, formula_size in cards:
        box(ax, x, 2.03, 2.00, 1.44, face=WHITE, edge=GOLD_EDGE, radius=0.11)
        label(ax, x + 1.0, 3.22, title, 14.1, color=GOLD, bold=True)
        label(ax, x + 1.0, 2.80, formula, formula_size)
        label(ax, x + 1.0, 2.34, detail, 11.4, color=MUTED)
        wire(ax, [(x + 1.0, 3.79), (x + 1.0, 3.47)], color=GOLD, lw=1.0)

    label(ax, 3.50, 1.79,
          r"$S=\mathrm{clip}_{[0,1]}[(1.35-\rho/t)/0.8],\quad"
          r"G=\mathrm{clip}_{[0,1]}[(g-1)/0.10]$",
          12.0, color=INK)
    label(ax, 3.50, 1.50, "t is the cutoff; optional 9-neighbor LDA/PCA votes scale G.",
          11.4, color=GOLD)
    box(ax, 0.30, 0.30, 6.40, 1.04, face=GOLD_LIGHT, edge=GOLD_EDGE, radius=0.13)
    label(ax, 3.50, 1.10, "Credit subtracted from the novelty score", 14.2,
          color=GOLD, bold=True)
    label(ax, 3.50, 0.74, r"$\Delta_{\rm tr}=\alpha(1+0.35r_c)SG\,I_{\rm tr}$", 19.0)
    label(ax, 3.50, 0.44, "Applied only when the nearest class is a transition.",
          11.6, color=MUTED)


def draw_auxiliary(ax):
    panel_base(ax, "(c) Auxiliary term", "Complement the LDA score with additional geometry.",
               BLUE_DARK, BLUE_BG, BLUE_EDGE)

    box(ax, 0.30, 3.76, 3.13, 2.07, face=WHITE, edge=BLUE_EDGE, radius=0.13)
    box(ax, 3.57, 3.76, 3.13, 2.07, face=WHITE, edge=BLUE_EDGE, radius=0.13)
    label(ax, 1.865, 5.58, "PCA neighborhood", 14.8, bold=True, color=BLUE_DARK)
    label(ax, 1.865, 5.27, r"48-D, scaling by $\lambda_j^{-1/4}$", 12.2, color=MUTED)
    q = (1.82, 4.59)
    pca_refs = [(1.21, 4.68, 0.31), (2.05, 4.87, 0.25), (2.49, 4.44, 0.35)]
    for x, y, radius in pca_refs:
        radius_ring(ax, (x, y), radius, "#A1B7D7", "#EAF0FA")
        distance_line(ax, q, (x, y), BLUE)
        point(ax, x, y, BLUE, size=30)
    point(ax, *q, INK, size=69, marker="D")
    label(ax, 1.51, 4.44, r"$d_i$", 13.0, color=BLUE_DARK)
    label(ax, 2.79, 4.66, r"$R_i$", 13.0, color=BLUE_DARK)
    label(ax, 1.865, 3.99, "Nine nearest references", 11.8, color=MUTED)

    label(ax, 5.135, 5.58, "LDA residual", 14.8, bold=True, color=BLUE_DARK)
    label(ax, 5.135, 5.27, "Within-class whitened space", 12.2, color=MUTED)
    ax.add_patch(Polygon([(3.96, 4.32), (5.62, 4.10), (6.36, 4.57), (4.72, 4.80)],
                         closed=True, fc="#E0EAF7", ec="#91AACD", lw=1.0, zorder=4))
    distance_line(ax, (4.13, 4.36), (5.82, 4.15), "#B6C9E2")
    distance_line(ax, (4.69, 4.69), (6.15, 4.50), "#B6C9E2")
    projected, original = (5.30, 4.44), (5.30, 5.06)
    point(ax, 4.59, 4.42, "#8EA8CC", size=22)
    point(ax, 5.92, 4.47, "#8EA8CC", size=22)
    distance_line(ax, original, projected, BLUE, dashed=True)
    point(ax, *projected, BLUE, size=32)
    point(ax, *original, INK, size=60, marker="D")
    label(ax, 5.61, 4.84, r"$r(x)$", 13.7, color=BLUE_DARK)
    label(ax, 5.135, 3.99, "LDA subspace", 11.8, color=MUTED)

    label(ax, 3.50, 3.50, r"$R_i$ is the 9th-neighbor radius among other subjects.",
          12.0, color=MUTED)
    box(ax, 0.30, 2.67, 6.40, 0.63, face=WHITE, edge=BLUE_EDGE, radius=0.12)
    label(ax, 0.52, 2.985, "PCA density", 14.5, bold=True, color=BLUE_DARK, align="left")
    label(ax, 4.62, 2.985, r"$\log[\mathrm{mean}(d_i/R_i)+\epsilon]$", 15.5)

    box(ax, 0.30, 1.38, 6.40, 1.15, face=WHITE, edge=BLUE_EDGE, radius=0.12)
    label(ax, 0.52, 2.29, "PCA + residual", 14.3, bold=True, color=BLUE_DARK, align="left")
    label(ax, 4.63, 2.28, r"$0.6a_{\rm PCA}+0.4a_{\rm res}$", 17.2)
    label(ax, 1.89, 1.90, r"$a_{\rm PCA}=\log[(\bar d+\epsilon)/R_{\rm med}]$", 13.0)
    label(ax, 5.12, 1.90, r"$a_{\rm res}=\log[(r(x)+\epsilon)/r_{\rm med}]$", 13.0)
    label(ax, 3.50, 1.57, "d̄ is the mean PCA distance; medians use training data.",
          11.2, color=MUTED)

    box(ax, 0.30, 0.30, 6.40, 0.91, face=BLUE_LIGHT, edge=BLUE_EDGE, radius=0.13)
    label(ax, 0.56, 0.94, "Auxiliary score", 14.3, bold=True, color=BLUE_DARK, align="left")
    label(ax, 5.30, 0.94, r"$+\gamma a(x)$", 19.0, color=BLUE_DARK)
    label(ax, 3.50, 0.55, "Select one variant or disable it for each LOCO.",
          12.1, color=MUTED)


def draw_components():
    configure_fonts()
    total_width = 3 * PANEL + 2 * GAP + 2 * MARGIN
    total_height = PANEL + 2 * MARGIN
    fig = plt.figure(figsize=(14.8, 14.8 * total_height / total_width), facecolor=WHITE)
    for index, draw in enumerate((draw_pool, draw_transition, draw_auxiliary)):
        left = MARGIN + index * (PANEL + GAP)
        ax = fig.add_axes([left / total_width, MARGIN / total_height,
                           PANEL / total_width, PANEL / total_height])
        draw(ax)
    return fig


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig = draw_components()
    for extension in ("pdf", "svg"):
        path = OUTPUT / f"route_b_gate_components.{extension}"
        fig.savefig(path, facecolor=WHITE)
        print(f"Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
