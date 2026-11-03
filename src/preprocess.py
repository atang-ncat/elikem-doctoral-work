"""Preprocess every inventory image once into a uint8 cache (Data decisions 6-7).

Per image:
  1. grayscale (the JPEGs are RGB with identical channels);
  2. head mask: Gaussian blur, threshold above the corner background,
     opening, largest component, hole filling;
  3. crop to the head bounding box (+4 px), zero the background, pad to a
     square with zeros (keeps the 2:1 geometry, no squashing);
  4. resize to SIZE x SIZE;
  5. store with background = 0 and head pixels clipped to >= 1, so the head
     mask is recoverable at load time as `img > 0`.
Intensity z-scoring inside the mask happens at load time (src/data.py).

Rows of the cache are aligned with data/inventory/images.csv. Images not yet
on disk (Drive copy incomplete) are marked present = 0; rerun to fill them in.

Usage: python src/preprocess.py [--size 224] [--workers 64]
Writes data/processed/cache_<size>/{images.u8, index.csv, meta.json}.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

from subjects import ROOT

IMAGE_DIR = ROOT / "drive-folder" / "TestAT" / "Data"
INVENTORY = ROOT / "data" / "inventory" / "images.csv"
MARGIN = 4


def head_mask(g):
    corner = np.concatenate([g[:8, :8].ravel(), g[:8, -8:].ravel(),
                             g[-8:, :8].ravel(), g[-8:, -8:].ravel()])
    thr = max(15.0, np.percentile(corner, 99) + 5)
    m = ndi.binary_opening(ndi.gaussian_filter(g, 2) > thr, iterations=2)
    lab, n = ndi.label(m)
    if n == 0:
        return None
    m = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    return ndi.binary_fill_holes(m)


def process(path, size):
    g = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    m = head_mask(g)
    if m is None:
        return None, None
    ys, xs = np.where(m)
    y0, y1 = max(ys.min() - MARGIN, 0), min(ys.max() + MARGIN + 1, g.shape[0])
    x0, x1 = max(xs.min() - MARGIN, 0), min(xs.max() + MARGIN + 1, g.shape[1])
    crop = np.where(m, g, 0)[y0:y1, x0:x1]
    mcrop = m[y0:y1, x0:x1]
    h, w = crop.shape
    s = max(h, w)
    sq = np.zeros((s, s), np.float32)
    msq = np.zeros((s, s), bool)
    oy, ox = (s - h) // 2, (s - w) // 2
    sq[oy:oy + h, ox:ox + w] = crop
    msq[oy:oy + h, ox:ox + w] = mcrop
    img = np.asarray(Image.fromarray(sq).resize((size, size), Image.BILINEAR))
    mask = np.asarray(Image.fromarray(msq.astype(np.uint8) * 255).resize((size, size), Image.NEAREST)) > 0
    out = np.where(mask, np.clip(np.rint(img), 1, 255), 0).astype(np.uint8)
    return out, (int(y0), int(y1), int(x0), int(x1), float(mask.mean()))


def work(args):
    i, rel, size = args
    p = IMAGE_DIR / rel
    if not p.exists():
        return i, None, None
    try:
        return (i, *process(p, size))
    except OSError:  # partially downloaded / truncated JPEG
        return i, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()

    inv = pd.read_csv(INVENTORY)
    out = ROOT / "data" / "processed" / f"cache_{args.size}"
    out.mkdir(parents=True, exist_ok=True)
    shape = (len(inv), args.size, args.size)
    cache_path = out / "images.u8"
    mode = "r+" if cache_path.exists() else "w+"
    cache = np.memmap(cache_path, np.uint8, mode, shape=shape)

    index_path = out / "index.csv"
    if index_path.exists():
        idx = pd.read_csv(index_path)
        assert (idx["path"] == inv["path"]).all(), "inventory changed; delete the cache"
    else:
        idx = inv[["path", "subject"]].copy()
        for c in ["present", "y0", "y1", "x0", "x1"]:
            idx[c] = 0
        idx["head_frac"] = 0.0

    todo = [(i, rel, args.size) for i, rel in enumerate(inv["path"]) if not idx.at[i, "present"]]
    print(f"{len(todo)} images to process ({len(inv) - len(todo)} cached)")
    done = failed = 0
    with Pool(args.workers) as pool:
        for i, img, info in pool.imap_unordered(work, todo, chunksize=64):
            if img is None:
                failed += 1
                continue
            cache[i] = img
            idx.loc[i, ["present", "y0", "y1", "x0", "x1", "head_frac"]] = [1, *info]
            done += 1
    cache.flush()
    idx.to_csv(index_path, index=False, lineterminator="\n")
    inv_hash = (ROOT / "data" / "inventory" / "SHA256").read_text().split()[0]
    (out / "meta.json").write_text(json.dumps({
        "size": args.size, "n": len(inv), "present": int(idx["present"].sum()),
        "inventory_sha256": inv_hash, "margin": MARGIN}, indent=2))
    print(f"processed {done}, missing/unreadable {failed}, present {int(idx['present'].sum())}/{len(inv)}")


if __name__ == "__main__":
    main()
