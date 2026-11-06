"""Real-image illustrations for Paper 2 (the review), from the pre-sliced OASIS-1
release that the Kaggle-based studies use (86,437 JPEGs, see data/README.md).

  fig_split_real.pdf    one participant's slices from four repeat scans, each
                        tile framed by where a random 80/20 image split puts it
  fig_classes_real.pdf  the same slices from five participants across the four
                        class folders, with age and CDR

Usage: python src/figures_paper2_images.py -> papers/02-evaluation-review/manuscript/figures/
OASIS data use: images are shown with the OASIS acknowledgement in the paper.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from subjects import ROOT

IMAGE_DIR = ROOT / "drive-folder" / "TestAT" / "Data"
OUT = ROOT / "papers" / "02-evaluation-review" / "manuscript" / "figures"
TRAIN, TEST, INK2 = "#2A78D6", "#EB6834", "#52514e"
SEED = 20261105

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                     "savefig.bbox": "tight", "savefig.dpi": 300})


def img(folder, subject, run, k, size=200):
    """Slice cropped to the head (pixels above a small threshold) and padded to a square."""
    a = np.asarray(Image.open(IMAGE_DIR / folder / f"{subject}_MR1_mpr-{run}_{k}.jpg").convert("L"))
    ys, xs = np.nonzero(a > 20)
    a = a[max(ys.min() - 3, 0):ys.max() + 4, max(xs.min() - 3, 0):xs.max() + 4]
    h, w = a.shape
    sq = np.zeros((max(h, w), max(h, w)), dtype=np.uint8)
    sq[(sq.shape[0] - h) // 2:(sq.shape[0] - h) // 2 + h, (sq.shape[1] - w) // 2:(sq.shape[1] - w) // 2 + w] = a
    return np.asarray(Image.fromarray(sq).resize((size, size), Image.BILINEAR))


def frame(ax, color, lw=3.0):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(color)
        s.set_linewidth(lw)


def fig_split():
    """OAS1_0312 (very mild dementia): runs x slice indices, framed train/test by a random image split."""
    subject, folder = "OAS1_0312", "Very mild Dementia"
    runs, ks = [1, 2, 3, 4], [105, 115, 125, 135, 145, 155]
    rng = np.random.default_rng(SEED)
    is_test = rng.random((len(runs), len(ks))) < 0.2
    fig, axes = plt.subplots(len(runs), len(ks), figsize=(6.3, 4.6))
    for i, run in enumerate(runs):
        for j, k in enumerate(ks):
            ax = axes[i, j]
            ax.imshow(img(folder, subject, run, k), cmap="gray", vmin=0, vmax=255)
            frame(ax, TEST if is_test[i, j] else TRAIN)
            if i == 0:
                ax.set_title(f"slice {k}", fontsize=7, color=INK2)
            if j == 0:
                ax.set_ylabel(f"repeat scan {run}", fontsize=7, color=INK2)
    fig.legend(handles=[plt.Line2D([], [], color=TRAIN, lw=3, label="training set"),
                        plt.Line2D([], [], color=TEST, lw=3, label="test set")],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(wspace=0.06, hspace=0.06, bottom=0.07)
    fig.savefig(OUT / "fig_split_real.pdf")
    plt.close(fig)
    # How many test tiles have the same slice index from another repeat scan in training?
    twins = sum(is_test[i, j] and any(not is_test[ii, j] for ii in range(len(runs)) if ii != i)
                for i in range(len(runs)) for j in range(len(ks)))
    return int(is_test.sum()), twins


def fig_classes():
    """Same two slice indices for five participants: young and old non-demented, very mild, mild, moderate."""
    cs = pd.read_csv(ROOT / "data" / "oasis_cross-sectional.csv").set_index("ID")
    people = [("OAS1_0126", "Non Demented", "Non-demented"), ("OAS1_0001", "Non Demented", "Non-demented"),
              ("OAS1_0312", "Very mild Dementia", "Very mild"), ("OAS1_0316", "Mild Dementia", "Mild"),
              ("OAS1_0308", "Moderate Dementia", "Moderate")]
    ks = [120, 145]
    fig, axes = plt.subplots(len(ks), len(people), figsize=(6.6, 3.1))
    for j, (subject, folder, name) in enumerate(people):
        row = cs.loc[f"{subject}_MR1"]
        cdr = "--" if pd.isna(row["CDR"]) else f"{row['CDR']:g}"
        for i, k in enumerate(ks):
            ax = axes[i, j]
            ax.imshow(img(folder, subject, 1, k), cmap="gray", vmin=0, vmax=255)
            frame(ax, "white", 0)
            if i == 0:
                ax.set_title(f"{name}\nage {int(row['Age'])}, CDR {cdr}", fontsize=7)
            if j == 0:
                ax.set_ylabel(f"slice {k}", fontsize=7, color=INK2)
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    fig.savefig(OUT / "fig_classes_real.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    n_test, twins = fig_split()
    fig_classes()
    print(f"split figure: {n_test} test tiles, {twins} with a same-index twin from another repeat scan in training")
