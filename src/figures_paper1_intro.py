"""Introduction figure for Paper 1: the two shortcuts in the OASIS-1 slice release.

  (a) identity: the same slice of one participant from two repeat runs is
      nearly identical; under a random image split one lands in training
      and the other in test
  (b) age: every participant under 60 is filed as Non-Demented
  (c) what this does to accuracy: Yagis et al. (2021) with random labels,
      and this work's leaked vs subject-grouped image accuracy

Usage: python src/figures_paper1_intro.py -> papers/01-architecture-comparison/figures/fig_problem.pdf
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figures_paper1_images import OUT, ZCMAP, path, zscore, zshow
from preprocess import process
from subjects import ROOT, load_subjects

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
LEAK, GROUP = "#eb6834", "#2a78d6"  # same as the split diagram
REP = ROOT / "reports" / "models" / "metrics.csv"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 300,
})


def off(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def corr(x, y, mx, my):
    u = mx | my
    return np.corrcoef(x[u], y[u])[0, 1]


def panel_identity(fig, gs, subj):
    s, other, k = "OAS1_0001", "OAS1_0010", 130
    za, ma = zscore(process(path(s, "ND", 1, k), 224)[0])
    zb, mb = zscore(process(path(s, "ND", 2, k), 224)[0])
    zc, mc = zscore(process(path(other, subj.loc[other, "label"], 1, k), 224)[0])
    kw = dict(cmap=ZCMAP, vmin=-2.5, vmax=2.5)
    sub = gs.subgridspec(1, 3, wspace=0.08)
    titles = [("Participant A, run 1", "training set", LEAK),
              ("Participant A, run 2", "test set", LEAK),
              ("Participant B, run 1", "same slice index", INK2)]
    axes = [fig.add_subplot(sub[0, i]) for i in range(3)]
    for ax, img, (t1, t2, c) in zip(axes, [za, zb, zc], titles):
        ax.imshow(zshow(img), **kw)
        off(ax)
        ax.set_title(f"{t1}\n{t2}", fontsize=7, color=INK, pad=3)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(c)
            sp.set_linewidth(1.4 if c == LEAK else 0.6)
    rab, rac = corr(za, zb, ma, mb), corr(za, zc, ma, mc)
    mid = (axes[0].get_position().x1 + axes[1].get_position().x0) / 2
    fig.text(mid, axes[0].get_position().y0 - 0.025, f"r = {rab:.2f}: near-identical", ha="center", va="top",
             fontsize=7, color=INK)
    axes[2].text(0.5, -0.04, f"r = {rac:.2f} vs A", transform=axes[2].transAxes,
                 ha="center", va="top", fontsize=7, color=INK)
    axes[0].text(-0.08, 1.33, "(a) The same person on both sides of a random image split",
                 transform=axes[0].transAxes, fontsize=8, color=INK, fontweight="bold", ha="left")
    return rab, rac


def panel_age(ax, subj):
    order = [("ND", "Non-Demented"), ("VMD", "Very Mild"), ("MD", "Mild"), ("MOD", "Moderate")]
    rng = np.random.default_rng(3)
    ax.axvspan(15, 60, color=GRID, lw=0, zorder=0)
    for i, (lab, name) in enumerate(order):
        a = subj.loc[subj["label"] == lab, "Age"].to_numpy()
        y = len(order) - 1 - i + rng.uniform(-0.28, 0.28, len(a))
        ax.scatter(a, y, s=7, color=INK2, alpha=0.75, lw=0, zorder=2)
    ax.set_yticks(range(len(order)), [f"{n} (n = {(subj['label'] == l).sum()})" for l, n in order][::-1])
    ax.set_xlim(15, 100)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel("Age (years)")
    ax.axvline(60, color=INK2, lw=0.8, ls="--", zorder=1)
    n_young = int(((subj["label"] == "ND") & (subj["Age"] < 60)).sum())
    ax.text(37.5, 1.25, f"Under 60:\n{n_young} participants,\nall Non-Demented", ha="center", va="center",
            fontsize=7, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title("(b) Age separates the classes", loc="left", fontsize=8, color=INK, fontweight="bold")


def panel_accuracy(ax):
    m = pd.read_csv(REP).query("metric == 'image_accuracy'")

    def rng(proto, coh):
        v = m.query("protocol == @proto and cohort == @coh")["mean"]
        return v.mean(), v.min(), v.max()

    bars = [  # (group x, label, value, lo, hi, colour, hatch)
        (0.0, "slice\nsplit", 0.96, None, None, LEAK, None),
        (1.0, "subject\nsplit", 0.50, None, None, GROUP, None),
        (2.6, "image\nsplit", *rng("leaked", "full"), LEAK, None),
        (3.6, "subject\nsplit", *rng("grouped", "full"), GROUP, None),
        (4.6, "subject\nsplit,\nage ≥ 60", *rng("grouped", "age60"), GROUP, "////"),
    ]
    for x, lab, v, lo, hi, c, h in bars:
        ax.bar(x, v, width=0.72, color=c if not h else "white", edgecolor=c, hatch=h, lw=1.2, zorder=2)
        if lo is not None:
            ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, zorder=3)
        txt = f"{v:.2f}" if lo is None else f"{lo:.2f}–{hi:.2f}"
        ax.text(x, (hi or v) + 0.03, txt, ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks([b[0] for b in bars], [b[1] for b in bars], fontsize=6.5)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Image accuracy")
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for x, t in [(0.5, "Random labels\n(Yagis et al.)"), (3.6, "Real labels, four models\n(this work)")]:
        ax.text(x, -0.42, t, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7, color=INK)
    ax.axvline(1.8, color=GRID, lw=0.8)
    ax.set_title("(c) What the shortcuts do to accuracy", loc="left", fontsize=8, color=INK, fontweight="bold")


def main():
    subj = load_subjects().set_index("subject")
    fig = plt.figure(figsize=(7.0, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], width_ratios=[1.0, 1.0], hspace=0.62, wspace=0.42)
    rab, rac = panel_identity(fig, gs[0, :], subj)
    panel_age(fig.add_subplot(gs[1, 0]), subj.reset_index())
    panel_accuracy(fig.add_subplot(gs[1, 1]))
    fig.savefig(OUT / "fig_problem.pdf")
    fig.savefig(OUT.parent / "fig_problem_preview.png", dpi=110)
    plt.close(fig)
    print(f"r same = {rab:.3f}, r other = {rac:.3f}")


if __name__ == "__main__":
    main()
