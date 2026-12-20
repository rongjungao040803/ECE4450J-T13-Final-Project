"""Draw the Route B architecture as an IEEE double-column vector figure.

Run from any directory with the project's Python environment:
    python src/pooled_knn_lr/plot_route_b_architecture.py

The small point clouds and probability bars are schematic illustrations.
Model settings and connections follow route_b_pooled_knn_lr_best.ipynb.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "figures"
WIDTH, HEIGHT = 20.8, 7.9
BOTTOM = -0.35

INK = "#203244"
MUTED = "#516777"
LINE = "#78909D"
TEAL = "#247C78"
TEAL_DARK = "#176461"
TEAL_LIGHT = "#E8F4F1"
BLUE = "#3D639A"
BLUE_DARK = "#294D81"
BLUE_LIGHT = "#EDF3FA"
GOLD = "#A57330"
GOLD_LIGHT = "#FBF2E1"
RED = "#AA5450"
RED_LIGHT = "#FBEDEC"
WHITE = "#FFFFFF"
CLASSES = ["#3B938B", "#7598C9", "#D9A75A", "#9A8FBE", "#A2B7B6"]


def configure_fonts():
    # Register the installed faces explicitly so the Windows PDF and SVG
    # backends use Times New Roman rather than a generic serif substitute.
    windows_fonts = Path("C:/Windows/Fonts")
    for filename in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
        path = windows_fonts / filename
        if path.is_file():
            font_manager.fontManager.addfont(path)
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    mpl.rcParams.update({
        "font.family": "Times New Roman",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "mathtext.default": "it",
        "mathtext.fallback": None,
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
        "svg.hashsalt": "route-b-architecture",
        "axes.unicode_minus": False,
        "savefig.facecolor": WHITE,
    })


def box(ax, x, y, w, h, *, face=WHITE, edge=LINE, radius=0.12, lw=1.05, z=2):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0.018,rounding_size={radius}",
        facecolor=face, edgecolor=edge, linewidth=lw, zorder=z,
    )
    ax.add_patch(patch)
    return patch


def label(ax, x, y, s, size=14, *, color=INK, bold=False, align="center", z=8):
    ax.text(
        x, y, s, ha=align, va="center", fontsize=size, color=color,
        fontweight="bold" if bold else "normal", linespacing=1.12, zorder=z,
    )


def wire(ax, points, *, color=LINE, lw=1.35, dashed=False, arrow=True, z=4):
    """Draw a clean orthogonal connector with a single terminal arrowhead."""
    style = (0, (3, 2.3)) if dashed else "-"
    if len(points) > 2:
        xy = np.asarray(points[:-1])
        ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw, ls=style,
                solid_capstyle="round", solid_joinstyle="round", zorder=z)
    if arrow:
        ax.add_patch(FancyArrowPatch(
            points[-2], points[-1], arrowstyle="-|>", mutation_scale=11,
            lw=lw, color=color, linestyle=style, shrinkA=0, shrinkB=0,
            zorder=z,
        ))
    else:
        p, q = points[-2:]
        ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw,
                ls=style, solid_capstyle="round", zorder=z)


def node(ax, x, y, color, radius=0.042):
    ax.add_patch(Circle((x, y), radius, fc=color, ec=WHITE, lw=0.45, zorder=6))


def point(ax, x, y, color, *, size=27, marker="o", z=7):
    ax.scatter(x, y, s=size, marker=marker, c=color, edgecolors=WHITE,
               linewidths=0.65, zorder=z)


def feature_vector(ax, x, y, w=1.38, h=0.60):
    """A compact view of the original engineered feature vector."""
    colors = [TEAL, "#A0CECA", "#70ACA7", BLUE, "#92ABCD",
              "#C5D3E8", GOLD, "#E2BE81", "#BAC7D1"]
    for index, color in enumerate(colors):
        offset = index * w / len(colors)
        box(ax, x + offset, y, w / len(colors) - 0.032, h,
            face=color, edge="none", radius=0.036, lw=0, z=5)
    for offset in (0.16, 0.31, 0.46):
        ax.plot([x, x + w - 0.032], [y + offset, y + offset],
                color=WHITE, lw=0.55, alpha=0.9, zorder=6)


def lda_icon(ax, x, y):
    """Discriminant coordinates with labeled class neighborhoods."""
    groups = [
        (0.20, 0.20, TEAL, [(0, 0), (0.18, 0.03),
         (0.10, 0.16), (-0.09, 0.10)]),
        (0.77, 0.53, BLUE, [(0, 0), (0.14, 0.10),
         (0.21, -0.02), (-0.10, 0.08)]),
        (1.35, 0.19, GOLD, [(0, 0), (0.15, 0.14),
         (0.20, -0.01), (-0.08, 0.12)]),
    ]
    for cx, cy, color, offsets in groups:
        ax.add_patch(Ellipse((x + cx + 0.06, y + cy + 0.06), 0.43, 0.33,
                             angle=12, ec=color, fc=mpl.colors.to_rgba(color, 0.10),
                             lw=0.75, zorder=5))
        for dx, dy in offsets:
            point(ax, x + cx + dx, y + cy + dy, color, size=19)


def pca_icon(ax, x, y):
    """Orthogonal view of a cloud and its dominant projection direction."""
    ax.add_patch(Ellipse((x + 0.82, y + 0.34), 1.41, 0.43, angle=17,
                         fc="#E1EAF6", ec="#A9BEDB", lw=0.9, zorder=5))
    wire(ax, [(x + 0.10, y + 0.12), (x + 1.60, y + 0.58)],
         color=BLUE, lw=1.15, z=6)
    for dx, dy in [(0.20, 0.14), (0.33, 0.35), (0.50, 0.18),
                   (0.70, 0.43), (0.88, 0.30), (1.03, 0.53),
                   (1.23, 0.41), (1.42, 0.55)]:
        point(ax, x + dx, y + dy, "#708FB9", size=18)


def pooled_icon(ax, x, y):
    query = (x + 0.48, y + 0.46)
    ax.add_patch(Circle(query, 0.40, ec="#99C4BC", fc="#E4F3EF",
                        lw=1, ls=(0, (3, 2)), zorder=5))
    points = [(0.25, 0.62, TEAL), (0.61, 0.73, BLUE),
              (0.61, 0.21, GOLD), (0.15, 0.23, TEAL),
              (0.93, 0.55, BLUE), (0.30, 0.99, GOLD)]
    for i, (dx, dy, color) in enumerate(points):
        if i < 3:
            wire(ax, [query, (x + dx, y + dy)], color="#7B9D99",
                 lw=0.85, arrow=False, z=6)
        point(ax, x + dx, y + dy, color, size=28)
    point(ax, *query, INK, size=55, marker="D")


def support_icon(ax, x, y):
    query = (x + 0.43, y + 0.48)
    ax.add_patch(Circle(query, 0.36, ec="#CEAA6C", fc="#FAF0DA",
                        lw=1, ls=(0, (3, 2)), zorder=5))
    for dx, dy, marker in [(0.19, 0.63, "o"), (0.65, 0.30, "s")]:
        wire(ax, [query, (x + dx, y + dy)], color=GOLD,
             lw=0.85, arrow=False, z=6)
        point(ax, x + dx, y + dy, GOLD, marker=marker, size=38)
    point(ax, x + 0.90, y + 0.78, BLUE, size=31)
    point(ax, *query, INK, size=55, marker="D")


def auxiliary_icon(ax, x, y):
    for dx, dy, radius in [(0.19, 0.30, 0.17), (0.40, 0.61, 0.20),
                           (0.69, 0.41, 0.22), (0.79, 0.73, 0.15)]:
        ax.add_patch(Circle((x + dx, y + dy), radius, ec="#97B1D3",
                            fc="#EEF3FA", lw=0.78, zorder=5))
        point(ax, x + dx, y + dy, BLUE, size=20)
    point(ax, x + 0.43, y + 0.37, INK, size=55, marker="D")


def score_card(ax, y, title, detail, color, icon, detail_size=11.5, title_size=13.5):
    box(ax, 6.96, y, 3.12, 1.25, face=WHITE, edge=color, radius=0.12)
    icon(ax, 7.08, y + 0.11)
    label(ax, 8.08, y + 0.95, title, title_size,
          color=color, bold=True, align="left")
    label(ax, 8.08, y + 0.43, detail, detail_size, color=INK, align="left")


def probability_bars(ax, x, y, width=1.9):
    """An illustrative eleven-class softmax, with no measured probabilities."""
    height = [0.23, 0.38, 0.19, 0.27, 0.72, 0.15,
              0.31, 0.12, 0.22, 0.16, 0.25]
    spacing = width / len(height)
    for i, value in enumerate(height):
        box(ax, x + i * spacing, y, spacing * 0.65, value,
            face=BLUE if i == 4 else "#C0D1E6", edge="none",
            radius=0.025, lw=0, z=5)
    ax.plot([x - 0.02, x + width], [y, y], c="#A2B5CF", lw=0.8, zorder=5)


def training_strip(ax):
    box(ax, 0.22, -0.14, 12.38, 1.66, face="#F4FAF8",
        edge="#D2E7E2", radius=0.16, lw=0.9, z=1)
    box(ax, 12.79, -0.14, 7.78, 1.66, face="#F1F5FA",
        edge="#D8E3F0", radius=0.16, lw=0.9, z=1)

    label(ax, 0.53, 1.20, "Stage 1   Gate tuning and calibration",
          15.8, bold=True, color=TEAL_DARK, align="left")
    label(ax, 0.53, 0.47,
          "For each LOCO, use subject-grouped 3-fold CV (seed 42) and four proxy-unknown classes\n"
          "to select k (3, 9, 21, 35) and mean or kth distance by partial AUROC (FPR ≤ 3%). Calibrate thresholds\n"
          "for 90%, 95%, and 98% known acceptance using out-of-fold scores.",
          12.7, color=INK, align="left")

    label(ax, 13.10, 1.20, "Stage 2   Classifier tuning",
          15.8, bold=True, color=BLUE_DARK, align="left")
    label(ax, 13.10, 0.47,
          "Compare 36 combinations of regularization strength,\n"
          "penalty and class weights using 3-fold subject-grouped CV.\n"
          "Select the model with the highest known out-of-fold Macro-F1.",
          12.7, color=INK, align="left")


def draw_architecture():
    configure_fonts()
    fig = plt.figure(
        figsize=(13.0, 13.0 * (HEIGHT - BOTTOM) / WIDTH), facecolor=WHITE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, WIDTH), ylim=(BOTTOM, HEIGHT), aspect="equal")
    ax.set_axis_off()

    # Broad stage shading establishes the hierarchy without heavy outlines.
    box(ax, 2.38, 2.25, 12.48, 5.14, face="#F4FAF8",
        edge="#D2E7E2", radius=0.19, lw=1, z=0)
    box(ax, 15.16, 2.46, 5.41, 3.25, face="#F1F5FA",
        edge="#D8E3F0", radius=0.19, lw=1, z=0)
    label(ax, 2.67, 7.08, "Stage 1   Improved pooled KNN novelty detection",
          17.6, color=TEAL_DARK, bold=True, align="left")
    label(ax, 15.47, 5.43, "Stage 2   Known classification",
          15.5, color=BLUE_DARK, bold=True, align="left")

    # The original HAPT feature vector and StandardScaler.
    box(ax, 0.24, 3.62, 1.81, 1.88, edge="#B8C8D0", radius=0.15)
    label(ax, 1.145, 5.20, "HAPT input", 14.1, bold=True)
    feature_vector(ax, 0.45, 4.36)
    label(ax, 1.145, 3.98, "561 features", 14.1)
    box(ax, 2.62, 4.10, 1.15, 0.91, face=TEAL_LIGHT, edge="#8BB9B0")
    label(ax, 3.195, 4.72, "Z-score", 13.5, color=TEAL_DARK, bold=True)
    label(ax, 3.195, 4.38, "Scale", 12.0, color=TEAL_DARK)
    wire(ax, [(2.05, 4.56), (2.62, 4.56)], color=TEAL)

    # Two views of the same standardized vector.
    box(ax, 4.06, 5.18, 2.25, 1.57, face=WHITE, edge="#84B5AC")
    label(ax, 5.19, 6.52, "Regularized LDA", 12.2, bold=True, color=TEAL_DARK)
    lda_icon(ax, 4.36, 5.50)
    label(ax, 5.19, 5.38, "10 Dimensions", 10.3, color=MUTED)
    box(ax, 4.06, 2.55, 2.25, 1.57, face=WHITE, edge="#A6BAD6")
    label(ax, 5.19, 3.88, "PCA (optional)", 13.1, bold=True, color=BLUE_DARK)
    pca_icon(ax, 4.33, 2.83)
    label(ax, 5.19, 2.74, "48 Dimensions", 10.0, color=MUTED)
    wire(ax, [(3.77, 4.56), (3.90, 4.56),
         (3.90, 5.965), (4.06, 5.965)], color=TEAL)
    wire(ax, [(3.90, 4.56), (3.90, 3.335), (4.06, 3.335)],
         color=BLUE, dashed=True)
    node(ax, 3.90, 4.56, TEAL)

    # Three complementary terms in a single novelty score.
    score_card(ax, 5.34, "Pooled KNN",
               "11 known classes\nMean or kth", TEAL_DARK, pooled_icon)
    score_card(ax, 3.90, "Transition credit",
               "Cross-subject\nsupport for rare\ntransitions", GOLD, support_icon, 11.0, 12.0)
    score_card(ax, 2.46, "Auxiliary term",
               "PCA density or\nPCA + residual", BLUE_DARK, auxiliary_icon, 11.5)

    wire(ax, [(6.31, 5.965), (6.96, 5.965)], color=TEAL)
    wire(ax, [(6.49, 5.965), (6.49, 4.525), (6.96, 4.525)], color=TEAL)
    node(ax, 6.49, 5.965, TEAL)
    wire(ax, [(6.49, 4.525), (6.49, 3.36), (6.96, 3.36)],
         color=TEAL, dashed=True, lw=1.1)
    node(ax, 6.49, 4.525, TEAL)
    wire(ax, [(6.31, 3.335), (6.39, 3.335), (6.39, 2.90), (6.96, 2.90)],
         color=BLUE)
    wire(ax, [(7.57, 3.71), (7.57, 3.90)], color=BLUE, dashed=True, lw=1.05)

    # The terms enter the very same scalar score, with no parallel decisions.
    box(ax, 10.76, 3.76, 2.04, 1.58, face=WHITE,
        edge="#7FAFA7", radius=0.15, lw=1.3)
    label(ax, 11.78, 5.00, "Novelty score", 14.0, bold=True, color=TEAL_DARK)
    label(ax, 11.78, 4.53, r"$u=\log(d_k+\epsilon)$", 14.7)
    label(ax, 11.78, 4.15, r"$+\gamma a(x)-\Delta_{\rm tr}(x)$", 14.4)
    wire(ax, [(10.08, 5.965), (10.42, 5.965),
         (10.42, 4.82), (10.76, 4.82)], color=TEAL, lw=1.55)
    wire(ax, [(10.08, 4.525), (10.76, 4.525)], color=GOLD, lw=1.55)
    wire(ax, [(10.08, 3.085), (10.42, 3.085),
         (10.42, 4.15), (10.76, 4.15)], color=BLUE, lw=1.55)
    label(ax, 10.25, 6.15, r"$d_k$", 13.4, color=TEAL_DARK)
    label(ax, 10.28, 4.73, r"$\Delta_{\rm tr}$", 12.8, color=GOLD)
    label(ax, 10.35, 2.88, r"$a(x)$", 12.8, color=BLUE_DARK)

    # A single calibrated gate; the upward branch rejects the input.
    cx, cy = 13.91, 4.55
    diamond = Polygon([(cx, cy + 0.64), (cx + 0.89, cy),
                       (cx, cy - 0.64), (cx - 0.89, cy)],
                      closed=True, facecolor="#E4F1EE", edgecolor=TEAL,
                      lw=1.35, zorder=5)
    ax.add_patch(diamond)
    wire(ax, [(12.80, 4.55), (13.02, 4.55)], color=TEAL, lw=1.6)
    label(ax, cx, cy, r"$u>\theta_q$?", 17.6, bold=True, color=TEAL_DARK)
    label(ax, cx, 3.55, r"$\theta_q=Q_q(u_{\mathrm{known}}^{\mathrm{OOF}})$",
          13.1, color=MUTED)
    wire(ax, [(cx, cy + 0.64), (cx, 6.30), (16.58, 6.30)], color=RED, lw=1.6)
    label(ax, 14.22, 5.63, "Yes", 13.7, bold=True, color=RED)
    box(ax, 16.58, 5.89, 3.55, 0.82, face=RED_LIGHT, edge="#D7A7A3",
        radius=0.13, lw=1.2)
    label(ax, 16.91, 6.30, "×", 22, color=RED, bold=True)
    label(ax, 18.53, 6.31, "Unknown activity", 17.1, color=RED, bold=True)

    # For accepted inputs, classify the ORIGINAL 561 features through the
    # separately fitted Stage 2 scaler, not the LDA/PCA embeddings.
    wire(ax, [(cx + 0.89, cy), (15.47, cy)], color=BLUE, lw=1.6)
    label(ax, 15.06, 4.78, "No", 12.9, color=BLUE_DARK, bold=True)
    box(ax, 15.47, 2.88, 2.72, 2.18, edge="#9CB2D0", radius=0.14)
    label(ax, 16.83, 4.80, "Logistic regression",
          14.5, color=BLUE_DARK, bold=True)
    label(ax, 16.83, 4.42, "Independent scaler", 12.4, color=MUTED)
    probability_bars(ax, 15.88, 3.42)
    label(ax, 16.83, 3.12, "11-class softmax", 12.6, color=BLUE_DARK)
    wire(ax, [(18.19, 3.96), (18.60, 3.96)], color=BLUE, lw=1.55)
    box(ax, 18.60, 3.35, 1.73, 1.22, face=BLUE_LIGHT, edge="#A5BAD7")
    label(ax, 19.465, 4.24, "Known label", 13.0, bold=True, color=BLUE_DARK)
    label(ax, 19.465, 3.77, r"$\arg\max_c\ p_c$", 15.2, color=BLUE_DARK)
    wire(ax, [(1.145, 3.62), (1.145, 1.93), (16.83, 1.93), (16.83, 2.88)],
         color=BLUE, lw=1.45)
    ax.plot([5.08, 12.70], [1.93, 1.93], c=WHITE, lw=11, zorder=5)
    label(ax, 8.89, 1.93, "Original 561 features (accepted windows only)",
          14.0, color=BLUE_DARK, bold=True)

    # Tiny legend clarifies the optional correction and illustrative glyphs.
    wire(ax, [(11.35, 6.68), (11.80, 6.68)],
         color=TEAL, dashed=True, arrow=False)
    label(ax, 11.94, 6.68, "Optional path", 11.5, color=MUTED, align="left")
    point(ax, 11.42, 6.25, INK, size=38, marker="D")
    label(ax, 11.62, 6.25, "Query", 11.5, color=MUTED, align="left")
    point(ax, 12.56, 6.25, TEAL, size=25)
    label(ax, 12.73, 6.25, "Reference", 11.5, color=MUTED, align="left")

    training_strip(ax)
    return fig


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig = draw_architecture()
    for extension in ("pdf", "svg"):
        path = OUTPUT / f"route_b_architecture.{extension}"
        fig.savefig(path, facecolor=WHITE)
        print(f"Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
