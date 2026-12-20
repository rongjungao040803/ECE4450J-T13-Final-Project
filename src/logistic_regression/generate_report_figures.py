#!/usr/bin/env python3
"""Rebuild the two ECE4450J report figures as embedded-font vector PDFs.

Default: require actual Times New Roman faces. No silent font fallback.
The plotted values are transcribed from audited E21/E15 result CSVs.
"""
import argparse
from pathlib import Path
import subprocess
import shutil

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch, Patch

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, default=Path("."))
ap.add_argument("--font-dir", type=Path,
                default=Path("/System/Library/Fonts/Supplemental"))
ap.add_argument("--preview-liberation", action="store_true",
                help="Explicit non-Times preview only; do not use for submission.")
args = ap.parse_args()

if args.preview_liberation:
    paths = {s: Path("/usr/share/fonts/truetype/liberation2") / f"LiberationSerif-{v}.ttf"
             for s, v in zip(("regular", "bold", "italic", "bolditalic"),
                             ("Regular", "Bold", "Italic", "BoldItalic"))}
    if not all(p.is_file() for p in paths.values()):
        paths = {s: Path("/usr/share/fonts/truetype/liberation") / p.name for s, p in paths.items()}
    family = "Liberation Serif"
else:
    paths = {s: args.font_dir / ("Times New Roman" + suffix + ".ttf")
             for s, suffix in zip(("regular", "bold", "italic", "bolditalic"),
                                  ("", " Bold", " Italic", " Bold Italic"))}
    family = "Times New Roman"
for style, path in paths.items():
    if not path.is_file():
        raise SystemExit(f"Required font file missing: {path}\nUse --font-dir to specify the correct folder.")
    fp = fm.FontProperties(fname=path)
    if fp.get_name() != family:
        raise SystemExit(f"Wrong font in {path}: {fp.get_name()}")
    fm.fontManager.addfont(str(path))
    print(f"{style}: {fp.get_name()} | {path}")
    # This also catches competing font registrations if they resolve incorrectly.
    resolved = fm.findfont(fp, fallback_to_default=False)
    assert Path(resolved).resolve() == path.resolve()

def font(style="regular", size=None):
    return fm.FontProperties(fname=paths[style], size=size)

# The mathtext fonts are also explicitly taken from the same TTF files.
# This avoids STIX/Computer Modern for the equations.
plt.rcParams.update({
    "font.family": family,
    "font.size": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "pdf.use14corefonts": False,
    "text.usetex": False,
    "mathtext.fontset": "custom",
    "mathtext.rm": font().get_fontconfig_pattern(),
    "mathtext.it": font("italic").get_fontconfig_pattern(),
    "mathtext.bf": font("bold").get_fontconfig_pattern(),
    "mathtext.bfit": font("bolditalic").get_fontconfig_pattern(),
    "mathtext.cal": font("italic").get_fontconfig_pattern(),
    "mathtext.sf": font().get_fontconfig_pattern(),
    "mathtext.tt": font().get_fontconfig_pattern(),
    "mathtext.fallback": None,
    "axes.unicode_minus": True,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})

INK = "#243746"
BLUE = "#3C6091"
TEAL = "#237D78"
ORANGE = "#BD7C32"
GREY = "#85949E"
ARROW = "#657D89"
GRID = "#D7DFE4"
args.out.mkdir(parents=True, exist_ok=True)

def save(fig, name):
    file = args.out / name
    fig.savefig(file, format="pdf")
    plt.close(fig)
    print(f"Saved {file}")
    if shutil.which("pdffonts"):
        result = subprocess.check_output(["pdffonts", str(file)], text=True)
        print(result)
        found = [line.split()[0] for line in result.splitlines()[2:] if line.strip()]
        expected = "TimesNewRoman" if family == "Times New Roman" else "LiberationSerif"
        if not found or any(expected.lower() not in f.lower() for f in found):
            raise RuntimeError(f"Unexpected embedded font(s): {found}")

def pipeline():
    fig = plt.figure(figsize=(3.45, 2.55))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 248.4), ylim=(183.6, 0))
    ax.axis("off")

    def label(x, y, s, size=9.4):
        ax.text(x, y, s, ha="center", va="center",
                color=INK, fontproperties=font(size=size))

    def box(x, y, w, h, s, edge=BLUE, fill="#F4F7F8", size=9.4):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle="round,pad=0,rounding_size=4",
                     linewidth=0.9, edgecolor=edge, facecolor=fill))
        label(x+w/2, y+h/2, s, size)

    def arrow(x1,y1,x2,y2):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2), arrowstyle="-|>",
                     mutation_scale=8, lw=.8, color=ARROW, shrinkA=0, shrinkB=0))

    cx = 124.2
    ys = [3.6, 32.4, 61.2, 90.0]
    texts = ["Input window: 561 features", "Fitted standardization",
             "Multinomial logistic regression",
             r"Novelty score: $u=1-\max_{c}p_c$"]
    for y, s in zip(ys, texts):
        box(46.6, y, 155.2, 19.8, s)
    for y1, y2 in zip(ys, ys[1:]):
        arrow(cx, y1+19.8, cx, y2-0.8)
    arrow(cx, ys[-1]+19.8, cx, 117.2)
    ax.add_patch(Polygon([(cx,118.8),(165.5,137.7),(cx,156.6),(82.9,137.7)],
                         edgecolor=GREY, facecolor="#EFF2F4", linewidth=.9))
    label(cx,137.7,r"$u>\theta_q$?",10)
    label(70.1,131.6,"Yes",8.3)
    label(178.1,131.6,"No",8.3)
    ax.plot([82.9,57.5],[137.7,137.7],color=ARROW,lw=.8)
    ax.plot([165.5,190.9],[137.7,137.7],color=ARROW,lw=.8)
    arrow(57.5,137.7,57.5,160.9)
    arrow(190.9,137.7,190.9,160.9)
    box(15.0,161.0,85.0,19.8,"Unknown", ORANGE, "#F7F1E7")
    box(148.4,161.0,85.0,19.8,r"Known: $\arg\max_c p_c$",TEAL,"#E8F2EF",8.8)
    save(fig,"lr_rejection_pipeline.pdf")

# E21: paired_subject_bootstrap.csv, full / target .95 /
# E14_SVM_knn_entropy_max minus Part_A or Part_B.
# Triples are (delta, lower 95%, upper 95%); Part_B rows are inverted
# from the corresponding Part_B-minus-hybrid comparisons in the audit.
A = np.array([
    [.019486695944609833,.01380881254609152,.024393859045968778],
    [.0451311725798873,.02769542511370452,.062424088035495734],
    [.14109201073309158,.09163121092026447,.18315806494056167],
    [.01302462923375114,-.0001673723119486213,.0257908543313236],
    [.022067183980103322,.011531753633291517,.03230759681337714],
])*100
B = np.array([
    [-.006917684250244971,-.01608080416602299,.0015651356514262804],
    [.13000087290733187,.09457384700201646,.1762550483733224],
    [-.08748873141760016,-.14149883984273443,-.03926475561324812],
    [.1041131660694794,.07417871829011596,.14424893358689264],
    [.09740375114498123,.07065283494735339,.1330147921904162],
])*100

# E21 historical_evidence/sensor_experts.csv (E15 results):
# SVM, max_confidence_pca, target .95, open_macro_f1.
SENSOR = np.array([
    [.6650878745645749,.6674718121069937,.7464149083044423],
    [.1678399415477671,.1743787074847082,.6606122598479313],
])
CLEAN = .7822760770951532

def style_axis(ax):
    for side in ("top","right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom","left"):
        ax.spines[side].set_color(GREY)
        ax.spines[side].set_linewidth(.7)
    ax.tick_params(colors=INK, width=.7, length=3)
    for t in ax.get_xticklabels()+ax.get_yticklabels():
        t.set_fontproperties(font(size=8.5))
    ax.set_axisbelow(True)

def extension():
    fig = plt.figure(figsize=(7.16,3.38))
    a = fig.add_axes([.205,.18,.305,.65])
    b = fig.add_axes([.625,.18,.355,.65])
    metrics = ["Known acceptance","Macro known acceptance","Unknown recall",
               "Known Macro-F1","Open-set Macro-F1"]
    y = np.arange(5)
    a.set_yticks(y, metrics)
    a.set_ylim(4.6,-.6)
    a.set_xlim(-17,20)
    a.set_xticks(np.arange(-15,21,5))
    a.grid(axis="x",color=GRID,lw=.5)
    a.axvline(0,color=GREY,lw=.7,ls="--")
    for data, offset, color, marker in [(A,-.15,BLUE,"o"),(B,.15,TEAL,"D")]:
        v,lo,hi = data.T
        a.errorbar(v,y+offset,xerr=np.vstack([v-lo,hi-v]),fmt=marker,
                   color=color,markersize=4.5,elinewidth=1,capsize=2.3,
                   capthick=.9,zorder=3)
    a.set_xlabel("Change (percentage points)",fontproperties=font(size=9),color=INK)
    style_axis(a)
    a.tick_params(axis="y",length=0,pad=3)
    for t in a.get_xticklabels(): t.set_fontproperties(font(size=7.5))
    fig.text(.015,.94,"(a) Hybrid recognition",color=INK, fontproperties=font("bold",11),va="center")
    fig.legend(handles=[Line2D([0],[0],marker="o",color=BLUE,lw=1,markersize=5,label="vs. LR + threshold"),
                        Line2D([0],[0],marker="D",color=TEAL,lw=1,markersize=5,label="vs. Pooled kNN + LR")],
               loc="center left",bbox_to_anchor=(.015,.882),ncol=2,frameon=False,
               prop=font(size=7.7),handletextpad=.65,columnspacing=1.0,borderaxespad=0,
               labelcolor=INK,handlelength=1.5)

    x = np.arange(2)
    w = .24
    for j,(color,name) in enumerate(zip([ORANGE,GREY,TEAL],["Frozen","Recalibrated","Expert"])):
        bars = b.bar(x+(j-1)*w,SENSOR[:,j],width=.22,color=color,label=name,zorder=2)
        for bar, val in zip(bars,SENSOR[:,j]):
            inside = val > .73
            b.text(bar.get_x()+bar.get_width()/2,val+(-.012 if inside else .015),
                   f"{val:.3f}",ha="center",va="top" if inside else "bottom",color="white" if inside else INK,
                   fontproperties=font(size=7))
    b.axhline(CLEAN,color=BLUE,ls="--",lw=1)
    b.text(1.36,CLEAN+.027,f"Clean: {CLEAN:.3f}",color=BLUE,ha="right",va="bottom",
           fontproperties=font(size=7.5))
    b.set_xticks(x,["Accelerometer\nonly","Gyroscope\nonly"])
    b.set_xlim(-.46,1.46)
    b.set_ylim(0,.90)
    b.set_yticks(np.arange(0,.81,.2))
    b.grid(axis="y",color=GRID,lw=.5)
    b.set_ylabel("Open-set Macro-F1",color=INK,fontproperties=font(size=9))
    style_axis(b)
    fig.text(.575,.94,"(b) Sensor-loss recovery",color=INK,fontproperties=font("bold",11),va="center")
    fig.legend(handles=[Patch(facecolor=c,label=n) for c,n in zip([ORANGE,GREY,TEAL],["Frozen","Recalibrated","Expert"])],
               loc="center left",bbox_to_anchor=(.58,.882),ncol=3,frameon=False,
               prop=font(size=7.7),handletextpad=.65,columnspacing=.85,borderaxespad=0,
               labelcolor=INK,handlelength=1.1)
    fig.text(.5,.046,"95% known-acceptance calibration target  |  Mean over 12 LOCO runs",
             ha="center",va="center",color="#536C7D",fontproperties=font(size=8))
    save(fig,"extension_results_comparison.pdf")

pipeline()
extension()
