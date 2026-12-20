#!/usr/bin/env python3
"""ECE4450J Part A: full-width vector methodology figure.
Requires numpy + matplotlib and genuine Times New Roman (default macOS path).
No numerical values in the illustrative probability bars are experimental data.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, default=Path("."))
ap.add_argument("--font-dir", type=Path, default=Path("/System/Library/Fonts/Supplemental"))
ap.add_argument("--preview-liberation", action="store_true",
                help="Use Liberation Serif for layout testing only, not submission.")
args = ap.parse_args()
family = "Liberation Serif" if args.preview_liberation else "Times New Roman"
styles = ("regular", "bold", "italic", "bolditalic")
if args.preview_liberation:
    paths = {s: Path("/usr/share/fonts/truetype/liberation") / f"LiberationSerif-{v}.ttf"
             for s,v in zip(styles, ("Regular","Bold","Italic","BoldItalic"))}
    if not all(p.is_file() for p in paths.values()):
        paths = {s: Path("/usr/share/fonts/truetype/liberation2") / p.name for s,p in paths.items()}
else:
    paths = {s: args.font_dir / ("Times New Roman"+suffix+".ttf")
             for s,suffix in zip(styles, (""," Bold"," Italic"," Bold Italic"))}
for style,p in paths.items():
    if not p.is_file():
        raise SystemExit(f"Missing font: {p}. Specify --font-dir; no silent fallback.")
    f = fm.FontProperties(fname=p)
    if f.get_name() != family:
        raise SystemExit(f"Wrong font: {p} ({f.get_name()})")
    fm.fontManager.addfont(str(p))
    print(f"{style}: {f.get_name()} | {p}")
def ft(style="regular", size=8):
    return fm.FontProperties(fname=paths[style], size=size)
plt.rcParams.update({
    "font.family": family, "pdf.fonttype":42, "ps.fonttype":42,
    "pdf.use14corefonts":False, "text.usetex":False,
    "mathtext.fontset":"custom", "mathtext.rm":ft().get_fontconfig_pattern(),
    "mathtext.it":ft("italic").get_fontconfig_pattern(),
    "mathtext.bf":ft("bold").get_fontconfig_pattern(),
    "mathtext.bfit":ft("bolditalic").get_fontconfig_pattern(),
    "mathtext.cal":ft("italic").get_fontconfig_pattern(),
    "mathtext.sf":ft().get_fontconfig_pattern(),
    "mathtext.tt":ft().get_fontconfig_pattern(),
    "mathtext.fallback":None,
    "figure.facecolor":"white", "savefig.facecolor":"white",
})
# Coordinates are physical points at IEEE full-width size.
W,H = 515.52,192
fig = plt.figure(figsize=(W/72,H/72))
ax = fig.add_axes([0,0,1,1])
ax.set(xlim=(0,W), ylim=(H,0)); ax.axis("off")
INK="#263C4C"
TEAL="#196B66"; TEDGE="#A0C5BE"; TLIGHT="#F2F8F6"; TFILL="#E2F0EC"
GOLD="#A66C24"; GEDGE="#DFBD8B"; GLIGHT="#FCF7EF"; GFILL="#F8ECD6"
BLUE="#315A8B"; BEDGE="#ADC3DF"; BLIGHT="#F2F6FC"; BFILL="#E4EDF9"

def text(x,y,s,size=7.7,color=INK,style="regular",align="center"):
    ax.text(x,y,s,fontproperties=ft(style,size),ha=align,va="center",color=color)
def rect(x,y,w,h,edge,fill,r=3,lw=.65):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",
                 edgecolor=edge,facecolor=fill,linewidth=lw))
def arrow(x,y,xx,yy,color):
    ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle="-|>",mutation_scale=6,
                                 lw=.7,color=color,shrinkA=0,shrinkB=0))
def panel(x,w,title,subtitle,accent,edge,light):
    rect(x,3,w,H-6,edge,light,4)
    text(x+7,14,title,10.3,accent,"bold","left")
    text(x+7,27,subtitle,7.2,INK,"regular","left")
def line(x,y,xx,yy,color,lw=.75,ls="-"):
    ax.plot([x,xx],[y,yy],color=color,lw=lw,ls=ls,solid_capstyle="round")

# (a) Input, standardization, softmax probabilities and novelty score.
x=3; w=166; cx=x+w/2
panel(x,w,"(a) Logistic regression","Estimate probabilities over 11 known classes.",TEAL,TEDGE,TLIGHT)
rect(x+6,37,w-12,32,TEDGE,"white")
text(cx,44,"Feature standardization",8,TEAL,"bold")
text(cx,56,r"$z_j=(x_j-\mu_j)/\sigma_j$",9)
text(cx,65,"561 features; fit on training windows",6.5)
arrow(cx,69,cx,75,TEAL)
rect(x+6,76,w-12,60,TEDGE,"white")
text(cx,82,"Multinomial logistic regression",8,TEAL,"bold")
text(cx,102,r"$p_c=\frac{\exp(w_c^Tz+b_c)}{\sum_{j=1}^{11}\exp(w_j^Tz+b_j)}$",10.2)
# illustrative 11 class probabilities
probs=np.array([.06,.03,.11,.05,.035,.58,.025,.04,.03,.018,.017])
probs /= probs.sum()
for i,p in enumerate(probs):
    bx=x+15+i*12.8
    ax.add_patch(Rectangle((bx,128-p*18),9,p*18,facecolor=TEAL if i==5 else "#9CBFBA",edgecolor="none"))
line(x+13,128,x+w-13,128,TEDGE,.65)
text(cx,132,"Illustrative softmax output",6.4)
arrow(cx,136,cx,143,TEAL)
rect(x+6,144,w-12,38,TEDGE,TFILL)
text(cx,153,"Novelty score",8.3,TEAL,"bold")
text(cx,164,r"$u(x)=1-\max_cp_c(x)$",10)
text(cx,176,"Larger score = lower confidence",7)

# (b) Subject-grouped OOF calibration, no use of held-out class or test subjects.
x=175; w=166; cx=x+w/2
panel(x,w,"(b) Threshold calibration","Use known training subjects only.",GOLD,GEDGE,GLIGHT)
rect(x+6,37,w-12,40,GEDGE,"white")
text(cx,45,"Select regularization",8.3,GOLD,"bold")
text(cx,56,r"$C:\ 0.01,\ 0.1,\ 1,\ 10$",9.5)
text(cx,69,"Best mean known-class macro-F1",7)
arrow(cx,77,cx,83,GOLD)
rect(x+6,84,w-12,52,GEDGE,"white")
text(cx,92,"Three subject-grouped folds",8.1,GOLD,"bold")
for i in range(3):
    y=98+i*8
    text(x+25,y+3,f"Fold {i+1}",6.5,align="right")
    for j in range(3):
        xx=x+30+j*20
        rect(xx,y,18,6,GEDGE,GOLD if j==i else "#EFE1CB", 0.8,.35)
# legend under fold grid
rect(x+97,101,5,5,GEDGE,"#EFE1CB",.6,.35)
text(x+105,103.5,"Fit",6.6,align="left")
rect(x+97,112,5,5,GEDGE,GOLD,.6,.35)
text(x+105,114.5,"Validate",6.6,align="left")
text(cx,130,"Pool known-class OOF novelty scores",6.8)
arrow(cx,136,cx,143,GOLD)
rect(x+6,144,w-12,38,GEDGE,GFILL)
text(cx,152,"Empirical quantile",8.3,GOLD,"bold")
text(cx,163,r"$\theta_q=Q_q(\{u_i^{\mathrm{OOF}}\})$",10.3)
text(cx,175,r"$q=0.90,\ 0.95,\ 0.98$ (primary: 0.95)",7.1)

# (c) Test-time inference, using refitted scaler and model.
x=347; w=165.52; cx=x+w/2
panel(x,w,"(c) Open-set decision","Apply the calibrated threshold at test time.",BLUE,BEDGE,BLIGHT)
rect(x+6,37,w-12,31,BEDGE,"white")
text(cx,45,"Refit scaler and classifier",8.1,BLUE,"bold")
text(cx,57,"All known training windows",7.4)
arrow(cx,68,cx,74,BLUE)
rect(x+6,75,w-12,28,BEDGE,"white")
text(cx,83,"Test window",8.1,BLUE,"bold")
text(cx,95,r"Compute $p_c(x)$ and $u(x)$",8.5)
arrow(cx,103,cx,110,BLUE)
rect(cx-36,111,72,19,BEDGE,BFILL)
text(cx,120.5,r"$u(x)>\theta_q$?",10.5,BLUE)
left=x+42; right=x+w-42
line(cx,130,cx,136,BLUE)
line(left,136,right,136,BLUE)
arrow(left,136,left,148,BLUE); arrow(right,136,right,148,BLUE)
text(left+8,142,"Yes",6.7,BLUE,align="left")
text(right-8,142,"No",6.7,BLUE,align="right")
rect(x+6,149,72,33,GEDGE,GFILL)
rect(x+w-78,149,72,33,TEDGE,TFILL)
text(left,158,"Reject",8.3,GOLD,"bold")
text(left,171,"Unknown",9.1)
text(right,158,"Accept",8.3,TEAL,"bold")
text(right,171,r"$\arg\max_cp_c$",9)

args.out.mkdir(parents=True,exist_ok=True)
name="lr_methodology_PREVIEW.pdf" if args.preview_liberation else "lr_methodology.pdf"
out=args.out/name
fig.savefig(out)
plt.close(fig)
print(f"Saved {out}")
if shutil.which("pdffonts"):
    check=subprocess.check_output(["pdffonts",str(out)],text=True)
    print(check)
    expected=family.replace(" ","").lower()
    fonts=[row.split()[0] for row in check.splitlines()[2:] if row.strip()]
    if not fonts or any(expected not in f.lower() for f in fonts):
        raise RuntimeError(f"Unexpected embedded fonts: {fonts}")
