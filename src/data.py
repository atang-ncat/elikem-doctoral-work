"""Image data for training: GPU-resident cache, subject-balanced sampling,
GPU augmentation, and fold logic for the grouped and leaked protocols.

Data decisions implemented here (docs/RESEARCH_PLAN.md):
  3  grouping unit = subject (folds from data/folds/folds.csv)
  4  each epoch draws a fixed number of images per training subject
  5  class weights from training-subject counts (used by train.py)
  7  per-image z-score inside the head mask; 1 channel -> 3
  10 small rotation / translation / scale, intensity jitter; no flips
  11 leaked control: image-level random folds, same preprocessing
"""

import json
import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from subjects import ROOT, load_subjects

CACHE = ROOT / "data" / "processed" / "cache_224"
FOLDS = ROOT / "data" / "folds" / "folds.csv"
LABELS = {"ND": 0, "VMD": 1, "MD": 2}  # Moderate (MOD) is never trained on


def load_index():
    meta = json.loads((CACHE / "meta.json").read_text())
    idx = pd.read_csv(CACHE / "index.csv")
    inv = pd.read_csv(ROOT / "data" / "inventory" / "images.csv")
    idx = idx.join(inv[["class", "session", "repeat", "slice"]])
    subj = load_subjects().set_index("subject")
    idx = idx.join(subj[["label", "age60"]], on="subject")
    return idx, meta


def open_cache(meta):
    n, s = meta["n"], meta["size"]
    return np.memmap(CACHE / "images.u8", np.uint8, "r", shape=(n, s, s))


def split(idx, protocol, cohort, repeat, fold, inner_frac=0.15, seed=0):
    """Return image-row arrays (train, inner_val, test) for one outer fold.

    grouped: subjects of outer fold `fold` are test; an inner validation set
             of training subjects (stratified by label) is held out for early
             stopping.
    leaked:  images are assigned to 5 folds at random (as TestAT/main.py's
             random_split did); inner validation is random images too.
    Test always includes Moderate subjects/images in the cohort (scored only
    as cases); train and inner_val never do.
    """
    rows = idx[(idx["present"] == 1) & ((cohort == "full") | idx["age60"])]
    rng = np.random.default_rng(seed + 1000 * repeat + fold)
    if protocol == "grouped":
        folds = pd.read_csv(FOLDS)
        fold_of = folds[folds["repeat"] == repeat].set_index("subject")["fold"]
        test = rows[rows["subject"].map(fold_of) == fold]
        trainable = rows[(rows["subject"].map(fold_of) != fold) & (rows["label"] != "MOD")]
        subs = trainable.groupby("subject")["label"].first()
        inner = []
        for _, g in subs.groupby(subs):
            k = max(1, round(len(g) * inner_frac))
            inner += list(rng.choice(g.index.to_numpy(), k, replace=False))
        val = trainable[trainable["subject"].isin(inner)]
        train = trainable[~trainable["subject"].isin(inner)]
    elif protocol == "leaked":
        img_fold = np.random.default_rng(seed + repeat).integers(0, 5, len(idx))
        f = pd.Series(img_fold, index=idx.index).loc[rows.index]
        test = rows[f == fold]
        trainable = rows[(f != fold) & (rows["label"] != "MOD")]
        is_val = rng.random(len(trainable)) < inner_frac
        val, train = trainable[is_val], trainable[~is_val]
    elif protocol == "leaked_matched":
        # Post hoc control (review of Paper 1, 2026-12): the leaked outer
        # split (same image folds, so the same test images as "leaked"), but
        # the grouped protocol's inner validation: a label-stratified 15% of
        # the training subjects, all of whose images leave the training set.
        img_fold = np.random.default_rng(seed + repeat).integers(0, 5, len(idx))
        f = pd.Series(img_fold, index=idx.index).loc[rows.index]
        test = rows[f == fold]
        trainable = rows[(f != fold) & (rows["label"] != "MOD")]
        subs = trainable.groupby("subject")["label"].first()
        inner = []
        for _, g in subs.groupby(subs):
            k = max(1, round(len(g) * inner_frac))
            inner += list(rng.choice(g.index.to_numpy(), k, replace=False))
        val = trainable[trainable["subject"].isin(inner)]
        train = trainable[~trainable["subject"].isin(inner)]
    else:
        raise ValueError(protocol)
    return train, val, test


class GPUImages:
    """All needed rows of the cache on one GPU as uint8, plus labels."""

    def __init__(self, cache, rows, device):
        order = np.sort(np.unique(np.concatenate([r.index.to_numpy() for r in rows])))
        self.pos = pd.Series(np.arange(len(order)), index=order)
        self.x = torch.from_numpy(np.ascontiguousarray(cache[order])).to(device)
        self.device = device

    def batch(self, row_ids, augment=False, gen=None):
        x = self.x[torch.as_tensor(self.pos.loc[row_ids].to_numpy().copy(), device=self.device)]
        x = x.float().unsqueeze(1)                       # (B,1,H,W), background = 0
        mask = x > 0
        n = mask.sum((2, 3), keepdim=True).clamp_min(1)
        mean = (x * mask).sum((2, 3), keepdim=True) / n
        var = (((x - mean) * mask) ** 2).sum((2, 3), keepdim=True) / n
        x = torch.where(mask, (x - mean) / var.sqrt().clamp_min(1e-3), torch.zeros_like(x))
        if augment:
            x = augment_batch(x, gen)
        return x.expand(-1, 3, -1, -1)


def augment_batch(x, gen, max_rot=10.0, max_shift=0.05, scale=(0.95, 1.05), jitter=0.1):
    b = x.shape[0]
    dev = x.device
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(b, device=dev, generator=gen)
    th = u(-max_rot, max_rot) * math.pi / 180
    sc = u(*scale)
    tx, ty = u(-max_shift, max_shift) * 2, u(-max_shift, max_shift) * 2
    A = torch.stack([torch.stack([torch.cos(th) / sc, -torch.sin(th) / sc, tx], 1),
                     torch.stack([torch.sin(th) / sc, torch.cos(th) / sc, ty], 1)], 1)
    grid = F.affine_grid(A, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    gain = u(1 - jitter, 1 + jitter).view(b, 1, 1, 1)
    bias = u(-jitter, jitter).view(b, 1, 1, 1)
    return torch.where(x != 0, x * gain + bias, x)


def subject_balanced_epoch(train, per_subject, rng):
    """Draw `per_subject` image rows per training subject (with replacement)."""
    out = []
    for _, g in train.groupby("subject").groups.items():
        out.append(rng.choice(np.asarray(g), per_subject, replace=True))
    out = np.concatenate(out)
    rng.shuffle(out)
    return out


def image_epoch(train, rng):
    """Leaked protocol: every training image once per epoch (as main.py)."""
    out = train.index.to_numpy().copy()
    rng.shuffle(out)
    return out
