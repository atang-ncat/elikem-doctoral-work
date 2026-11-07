"""Image illustrations for Paper 1, built from the released JPEGs with the
same preprocessing code used for training (src/preprocess.py, src/data.py).

  fig_samples.pdf     four participants x five slice indices (raw JPEGs)
  fig_preprocess.pdf  one slice through every preprocessing step + augmentations
  fig_neardup.pdf     same slice of one participant from two repeat runs vs.
                      the same index in another participant, with correlations

Usage: python src/figures_paper1_images.py -> papers/01-architecture-comparison/figures/
OASIS data use: images are shown with the OASIS acknowledgement in the paper.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from data import augment_batch
from preprocess import IMAGE_DIR, MARGIN, head_mask, process
from subjects import ROOT, load_subjects

OUT = ROOT / "papers" / "01-architecture-comparison" / "figures"
INK, INK2 = "#0b0b0b", "#52514e"
FOLDER = {"ND": "Non Demented", "VMD": "Very mild Dementia", "MD": "Mild Dementia"}
NAME = {"ND": "Non-Demented", "VMD": "Very Mild", "MD": "Mild"}
EXAMPLES = ["OAS1_0004", "OAS1_0001", "OAS1_0003", "OAS1_0035"]
SLICES = [100, 115, 130, 145, 160]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                     "savefig.bbox": "tight", "savefig.dpi": 300})


def path(subject, label, run, k):
    return IMAGE_DIR / FOLDER[label] / f"{subject}_MR1_mpr-{run}_{k}.jpg"


def raw(subject, label, run, k):
    return np.asarray(Image.open(path(subject, label, run, k)).convert("L"), dtype=np.float32)


def zscore(u8):
    x = u8.astype(np.float32)
    m = x > 0
    v = x[m]
    out = np.zeros_like(x)
    out[m] = (v - v.mean()) / max(v.std(), 1e-3)
    return out, m


ZCMAP = matplotlib.colormaps["gray"].with_extremes(bad="black")


def zshow(img):
    return np.ma.masked_where(img == 0, img)


def off(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def fig_samples(subj):
    fig, axes = plt.subplots(len(EXAMPLES), len(SLICES), figsize=(7.0, 3.1))
    for i, s in enumerate(EXAMPLES):
        r = subj.loc[s]
        cdr = "not rated" if np.isnan(r["CDR"]) else f"CDR {r['CDR']:g}"
        for j, k in enumerate(SLICES):
            ax = axes[i, j]
            ax.imshow(raw(s, r["label"], 1, k), cmap="gray", vmin=0, vmax=255)
            off(ax)
            if i == 0:
                ax.set_title(f"slice {k}", color=INK, fontsize=8)
        axes[i, 0].set_ylabel(f"{NAME[r['label']]}\n{cdr}, age {int(r['Age'])}", color=INK,
                              fontsize=7.5, rotation=0, ha="right", va="center", labelpad=6)
    fig.subplots_adjust(wspace=0.03, hspace=0.04)
    fig.savefig(OUT / "fig_samples.pdf")
    plt.close(fig)


def fig_preprocess(subj):
    s, k = "OAS1_0001", 130
    lab = subj.loc[s, "label"]
    g = raw(s, lab, 1, k)
    m = head_mask(g)
    ys, xs = np.where(m)
    y0, y1 = max(ys.min() - MARGIN, 0), min(ys.max() + MARGIN + 1, g.shape[0])
    x0, x1 = max(xs.min() - MARGIN, 0), min(xs.max() + MARGIN + 1, g.shape[1])
    crop = np.where(m, g, 0)[y0:y1, x0:x1]
    h, w = crop.shape
    sq = np.zeros((max(h, w),) * 2, np.float32)
    sq[(sq.shape[0] - h) // 2:(sq.shape[0] - h) // 2 + h, (sq.shape[1] - w) // 2:(sq.shape[1] - w) // 2 + w] = crop
    u8, _ = process(path(s, lab, 1, k), 224)
    z, zm = zscore(u8)
    gen = torch.Generator().manual_seed(3)
    aug = augment_batch(torch.from_numpy(np.repeat(z[None, None], 2, 0)), gen).numpy()[:, 0]

    zkw = dict(cmap=ZCMAP, vmin=-2.5, vmax=2.5)
    rkw = dict(cmap="gray", vmin=0, vmax=255)
    panels = [(g, "(a) released JPEG, 496 × 248", rkw),
              (g, "(b) head mask and bounding box", rkw),
              (crop, "(c) crop, zero background", rkw),
              (sq, "(d) pad to square", rkw),
              (zshow(z), "(e) 224², z-score in mask", zkw),
              (zshow(aug[0]), "(f) augmentation", zkw),
              (zshow(aug[1]), "(g) another draw", zkw)]
    fig = plt.figure(figsize=(7.0, 3.3))
    gs = fig.add_gridspec(2, 12, height_ratios=[1.0, 1.25], hspace=0.25, wspace=0.3)
    slots = [gs[0, 0:4], gs[0, 4:8], gs[0, 8:12], gs[1, 0:3], gs[1, 3:6], gs[1, 6:9], gs[1, 9:12]]
    axes = [fig.add_subplot(sl) for sl in slots]
    for ax, (img, title, kw) in zip(axes, panels):
        ax.imshow(img, **kw)
        ax.set_title(title, color=INK, fontsize=7.5)
        off(ax)
    axes[1].contour(m, levels=[0.5], colors=["#eda100"], linewidths=0.8)
    axes[1].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#2a78d6", lw=0.8))
    fig.savefig(OUT / "fig_preprocess.pdf")
    plt.close(fig)


def fig_neardup(subj):
    s, other, k = "OAS1_0001", "OAS1_0010", 130
    a, _ = process(path(s, "ND", 1, k), 224)
    b, _ = process(path(s, "ND", 2, k), 224)
    c, _ = process(path(other, subj.loc[other, "label"], 1, k), 224)
    za, ma = zscore(a)
    zb, mb = zscore(b)
    zc, mc = zscore(c)

    def r(x, y, mx, my):
        u = mx | my
        return np.corrcoef(x[u], y[u])[0, 1]

    rab, rac = r(za, zb, ma, mb), r(za, zc, ma, mc)
    fig, axes = plt.subplots(1, 4, figsize=(6.4, 1.9))
    kw = dict(cmap=ZCMAP, vmin=-2.5, vmax=2.5)
    axes[0].imshow(zshow(za), **kw)
    axes[0].set_title(f"{s}, run 1\nslice {k} (train)", fontsize=7, color=INK)
    axes[1].imshow(zshow(zb), **kw)
    axes[1].set_title(f"{s}, run 2\nslice {k} (test)", fontsize=7, color=INK)
    axes[2].imshow(np.abs(za - zb), cmap="magma", vmin=0, vmax=3)
    axes[2].set_title(f"|run 1 − run 2|\nr = {rab:.2f}", fontsize=7, color=INK)
    axes[3].imshow(zshow(zc), **kw)
    axes[3].set_title(f"{other}, run 1\nslice {k}: r = {rac:.2f}", fontsize=7, color=INK)
    for ax in axes:
        off(ax)
    fig.subplots_adjust(wspace=0.06)
    fig.savefig(OUT / "fig_neardup.pdf")
    plt.close(fig)
    print(f"r same participant = {rab:.3f}; r other participant = {rac:.3f}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    subj = load_subjects().set_index("subject")
    fig_samples(subj)
    fig_preprocess(subj)
    fig_neardup(subj)


if __name__ == "__main__":
    main()


def thumbnails():
    """Image thumbnails for the methodology diagram (diagrams/pipeline.tex):
    preprocessed slices of one participant (thumb_*), released JPEGs of three
    participants (raw_*) and the preprocessing steps of one slice (pre_*)."""
    for k in [115, 130, 145]:
        u8, _ = process(path("OAS1_0001", "ND", 1, k), 224)
        z, m = zscore(u8)
        img = np.where(m, np.clip((z + 2.5) / 5 * 255, 0, 255), 0).astype(np.uint8)
        Image.fromarray(img).resize((112, 112), Image.BILINEAR).save(OUT / f"thumb_{k}.png")
    subj = load_subjects().set_index("subject")
    for s in ["OAS1_0004", "OAS1_0003", "OAS1_0035"]:
        g = raw(s, subj.loc[s, "label"], 1, 130).astype(np.uint8)
        Image.fromarray(g).resize((g.shape[1] // 2, g.shape[0] // 2), Image.BILINEAR).save(OUT / f"raw_{s}.png")
    s, k = "OAS1_0001", 130
    g = raw(s, "ND", 1, k)
    m = head_mask(g)
    ys, xs = np.where(m)
    y0, y1 = max(ys.min() - MARGIN, 0), min(ys.max() + MARGIN + 1, g.shape[0])
    x0, x1 = max(xs.min() - MARGIN, 0), min(xs.max() + MARGIN + 1, g.shape[1])
    crop = np.where(m, g, 0)[y0:y1, x0:x1]
    h, w = crop.shape
    sq = np.zeros((max(h, w),) * 2, np.float32)
    sq[(sq.shape[0] - h) // 2:(sq.shape[0] - h) // 2 + h, (sq.shape[1] - w) // 2:(sq.shape[1] - w) // 2 + w] = crop
    rgb = np.repeat(g.astype(np.uint8)[..., None], 3, -1)
    edge = m & ~np.roll(m, 1, 0) | m & ~np.roll(m, -1, 0) | m & ~np.roll(m, 1, 1) | m & ~np.roll(m, -1, 1)
    edge = edge | np.roll(edge, 1, 0) | np.roll(edge, 1, 1)
    rgb[edge] = (237, 161, 0)
    for name, img in [("pre_raw", g), ("pre_crop", crop), ("pre_pad", sq)]:
        a = img.astype(np.uint8)
        Image.fromarray(a).resize((a.shape[1] // 2, a.shape[0] // 2), Image.BILINEAR).save(OUT / f"{name}.png")
    Image.fromarray(rgb).resize((g.shape[1] // 2, g.shape[0] // 2), Image.BILINEAR).save(OUT / "pre_mask.png")


if __name__ == "__main__":
    thumbnails()
