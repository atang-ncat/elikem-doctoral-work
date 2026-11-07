"""Image illustrations for Paper 3, from the same preprocessing cache that the
frozen encoders saw (data/processed/cache_224, src/features.py).

  th_<subject>_r<run>_<slice>.png  thumbnails for the methodology diagram
  fig_retrieval.pdf                identity retrieval (M2) on real slices: query
                                   slice (first run), its nearest neighbour under
                                   frozen DINOv2 (same participant, another run),
                                   and the nearest slice of any other participant

Usage: python src/figures_paper3_images.py -> papers/03-vision-language/manuscript/figures/
OASIS data use: images are shown with the OASIS acknowledgement in the paper.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from data import load_index, open_cache
from subjects import ROOT

OUT = ROOT / "papers" / "03-vision-language" / "manuscript" / "figures"
INK, INK2 = "#0b0b0b", "#52514e"
SAME, OTHER = "#2A78D6", "#EB6834"
NAME = {"ND": "Non-Demented", "VMD": "Very Mild", "MD": "Mild"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42,
                     "savefig.bbox": "tight", "savefig.dpi": 300})


def row_of(idx, subject, session, run, k):
    r = idx[(idx.subject == subject) & (idx.session == session) & (idx.repeat == run) & (idx.slice == k)]
    assert len(r) == 1, (subject, session, run, k)
    return int(r.index[0])


def thumbnails(idx, cache):
    """Preprocessed slices: one participant per class at index 130 (run 1), and
    three runs of one participant (for the 'scan' and 'identity' panels)."""
    picks = [("OAS1_0001", 1), ("OAS1_0003", 1), ("OAS1_0035", 1),
             ("OAS1_0003", 2), ("OAS1_0003", 3)]
    for s, run in picks:
        for k in [115, 130, 145]:
            i = row_of(idx, s, 1, run, k)
            Image.fromarray(np.asarray(cache[i])).resize((112, 112), Image.BILINEAR).save(
                OUT / f"th_{s}_r{run}_{k}.png")


def retrieval(idx, cache, k=130, n_rows=3, seed=3):
    """For participants of three classes: query = first run at slice k; gallery =
    every slice at index k from all other runs (as in M2)."""
    f = np.load(ROOT / "data" / "features" / "dinov2.npy", mmap_mode="r")
    g = idx[idx.slice == k]
    first = (g.session == 1) & (g.repeat == 1)
    gal = g.index[~first].to_numpy()
    F = np.asarray(f[gal], np.float32)
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    subj_gal = idx.loc[gal, "subject"].to_numpy()
    rng = np.random.default_rng(seed)
    rows = []
    for lab in ["ND", "VMD", "MD"]:
        cand = g[first & (g.label == lab) & g.age60].subject.unique()
        s = rng.choice(np.sort(cand))
        q = row_of(idx, s, 1, 1, k)
        v = np.asarray(f[q], np.float32)
        sim = F @ (v / np.linalg.norm(v))
        best = int(np.argmax(sim))
        other = np.where(subj_gal != s)[0]
        best_o = other[int(np.argmax(sim[other]))]
        rows.append((s, lab, q, gal[best], sim[best], gal[best_o], sim[best_o]))
    fig, axes = plt.subplots(n_rows, 3, figsize=(5.4, 5.9))
    titles = ["Query (scan 1)", "Nearest slice\n(all other scans)", "Nearest slice of\nanother participant"]
    for r, (s, lab, q, nn, snn, no, sno) in enumerate(rows):
        same = idx.loc[nn, "subject"] == s
        for c, (i, txt, col) in enumerate([
                (q, f"{s}\n{NAME[lab]}, age {int(idx_age[s])}", INK2),
                (nn, f"{'same participant' if same else idx.loc[nn, 'subject']}, scan {idx.loc[nn, 'repeat']}\ncosine {snn:.3f}",
                 SAME if same else OTHER),
                (no, f"{idx.loc[no, 'subject']}\ncosine {sno:.3f}", OTHER)]):
            ax = axes[r, c]
            ax.imshow(np.asarray(cache[i]), cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(col if c else INK2); sp.set_linewidth(1.6 if c else 0.6)
            ax.set_xlabel(txt, fontsize=6.5, color=INK2, labelpad=2)
            if r == 0:
                ax.set_title(titles[c], fontsize=7.5, color=INK)
    fig.subplots_adjust(wspace=0.08, hspace=0.42)
    fig.savefig(OUT / "fig_retrieval.pdf")
    plt.close(fig)
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    idx, meta = load_index()
    cache = open_cache(meta)
    from subjects import load_subjects
    idx_age = load_subjects().set_index("subject")["Age"]
    thumbnails(idx, cache)
    for row in retrieval(idx, cache):
        print(row)
