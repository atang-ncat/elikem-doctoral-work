"""Figures for Paper 1 from the committed report CSVs.

Usage: python src/figures_paper1.py -> papers/01-architecture-comparison/figures/*.pdf
Palette: blue, yellow, green, magenta (all-pairs CVD and normal-vision checks
pass); model identity is also carried by marker shape and axis labels.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from subjects import ROOT

REP = ROOT / "reports" / "models"
OUT = ROOT / "papers" / "01-architecture-comparison" / "figures"
MODELS = ["densenet121", "efficientnet_b0", "resnet18", "vit_b_16"]
NAMES = {"densenet121": "DenseNet121", "efficientnet_b0": "EfficientNet-B0",
         "resnet18": "ResNet18", "vit_b_16": "ViT-B/16"}
COLOR = dict(zip(MODELS, ["#2a78d6", "#eda100", "#008300", "#e87ba4"]))
MARK = dict(zip(MODELS, ["o", "s", "^", "D"]))
INK, INK2, GRID, BASE = "#0b0b0b", "#52514e", "#e4e3df", "#8a8984"
COH = {"age60": "Age ≥ 60 (primary, n = 166)", "full": "Full cohort (n = 347)"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
})


def fig_leakage(m):
    """Leaked vs grouped: image accuracy and subject 3-class balanced accuracy."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    metrics_ = [("image_accuracy", "Image accuracy"), ("3class_balanced_acc", "Subject 3-class bal. acc.")]
    for ax, c in zip(axes, ["age60", "full"]):
        x0 = np.arange(len(metrics_))
        for j, mod in enumerate(MODELS):
            for proto, fill in [("leaked", "none"), ("grouped", COLOR[mod])]:
                ys = [m.query("protocol==@proto and cohort==@c and model==@mod and metric==@k")["mean"].iloc[0]
                      for k, _ in metrics_]
                xs = x0 + (j - 1.5) * 0.11 + (0.5 if proto == "leaked" else 0) * 0
                ax.scatter(xs + (0.0 if proto == "grouped" else 0.0), ys, marker=MARK[mod], s=28,
                           facecolors=fill, edgecolors=COLOR[mod], linewidths=1.2, zorder=3,
                           label=f"{NAMES[mod]}" if (proto == "grouped" and c == "age60") else None)
                if proto == "grouped":
                    yl = [m.query("protocol=='leaked' and cohort==@c and model==@mod and metric==@k")["mean"].iloc[0]
                          for k, _ in metrics_]
                    for xx, a, b in zip(xs, ys, yl):
                        ax.plot([xx, xx], [a, b], color=COLOR[mod], lw=0.8, alpha=0.5, zorder=2)
        ax.set_xticks(x0, [lbl for _, lbl in metrics_])
        ax.set_xlim(-0.5, len(metrics_) - 0.5)
        ax.set_ylim(0.3, 1.04)
        ax.set_title(COH[c], color=INK, fontsize=8.5, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Score")
    h, l = axes[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], ls="", marker="o", mfc="none", mec=INK2),
          plt.Line2D([], [], ls="", marker="o", color=INK2)]
    l += ["image-level split (hollow)", "subject-grouped (filled)"]
    axes[0].legend(h, l, loc="upper center", bbox_to_anchor=(1.05, -0.14), ncol=3, fontsize=7.5)
    fig.savefig(OUT / "fig1_leakage.pdf")
    plt.close(fig)


def fig_baseline(p):
    """Paired difference vs the age + nWBV + eTIV baseline."""
    mets = [("binary", "auc", "Binary AUC"), ("3class", "balanced_acc", "3-class balanced acc."),
            ("3class", "recall_VMD", "Very Mild recall")]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.6), sharex="col", sharey=True)
    for i, c in enumerate(["age60", "full"]):
        for j, (t, k, lbl) in enumerate(mets):
            ax = axes[i, j]
            for y, mod in enumerate(MODELS[::-1]):
                r = p.query("cohort==@c and model==@mod and task==@t and metric==@k").iloc[0]
                ax.plot([r.ci_lo, r.ci_hi], [y, y], color=COLOR[mod], lw=2, solid_capstyle="round")
                ax.scatter([r["diff"]], [y], marker=MARK[mod], s=30, color=COLOR[mod],
                           edgecolors="white", linewidths=1, zorder=3)
            ax.axvline(0, color=BASE, lw=0.8, ls="--")
            ax.set_yticks(range(4), [NAMES[mm] for mm in MODELS[::-1]])
            ax.grid(axis="x", color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(lbl, color=INK, fontsize=8.5)
            if i == 1:
                ax.set_xlabel("Image model − baseline")
        axes[i, 0].text(-0.62, 0.5, COH[c].split(" (")[0], transform=axes[i, 0].transAxes,
                        rotation=90, va="center", ha="center", color=INK, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_vs_baseline.pdf")
    plt.close(fig)


def fig_confusion(conf):
    """Row-normalised confusion matrices, grouped, pooled over the four models."""
    cls = ["ND", "VMD", "MD"]
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.4))
    for ax, c in zip(axes, ["age60", "full"]):
        s = conf[conf.cohort == c].groupby(["true", "pred"])["count"].sum().unstack().loc[cls, cls]
        mat = s.to_numpy() / s.to_numpy().sum(1, keepdims=True)
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
        for a in range(3):
            for b in range(3):
                ax.text(b, a, f"{mat[a, b]:.2f}", ha="center", va="center",
                        color="white" if mat[a, b] > 0.55 else INK, fontsize=8)
        ax.set_xticks(range(3), ["Non-Dem.", "Very Mild", "Mild"])
        ax.set_yticks(range(3), ["Non-Dem.", "Very Mild", "Mild"])
        ax.set_xlabel("Predicted")
        ax.set_title(COH[c].split(" (")[0], color=INK, fontsize=8.5, loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("True")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_confusion.pdf")
    plt.close(fig)


def fig_reliability(rel):
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.6), sharey=True)
    for ax, c in zip(axes, ["age60", "full"]):
        ax.plot([0, 1], [0, 1], color=BASE, lw=0.8, ls="--")
        for mod in MODELS:
            s = rel.query("cohort==@c and model==@mod and n>=5")
            ax.plot(s.mean_p, s.frac_vmd, color=COLOR[mod], lw=1.5, marker=MARK[mod], ms=4,
                    label=NAMES[mod])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted P(Very Mild)")
        ax.set_title(COH[c].split(" (")[0], color=INK, fontsize=8.5, loc="left")
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Observed fraction Very Mild")
    axes[1].legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_reliability_vmd.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_leakage(pd.read_csv(REP / "metrics.csv"))
    fig_baseline(pd.read_csv(REP / "paired_vs_baseline.csv"))
    fig_confusion(pd.read_csv(REP / "secondary" / "confusion_grouped.csv"))
    fig_reliability(pd.read_csv(REP / "secondary" / "reliability_vmd.csv"))
    print("figures in", OUT)


if __name__ == "__main__":
    main()
