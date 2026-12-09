"""Paper 4: anatomical label maps for every cached slice (no diagnosis labels read).

Geometry, found and checked on the downloaded files (2026-12-09):
  - Released JPEG = raw scan RAW/<id>_mpr-<n>_anon (Analyze, 256 x 256 x 128,
    1 x 1 x 1.25 mm), axial slice k = index k on axis 1, transposed
    (rows = axis 2, columns = axis 0), resampled to 248 x 496 (linear,
    corner-aligned), intensity x 255/4095.
  - PROCESSED/MPRAGE/T88_111/t4_files/<id>_mpr-<n>_anon_to_711-2C_t4 maps
    atlas mm to raw mm. Raw mm = FR * (index - (dims/2 - 0.5)) * voxel;
    atlas index = atlas mm / FA + AC. Constants chosen by a search over axis
    order, flips, centres and direction (correlation of the atlas image
    resampled into the raw scan with the raw scan), then refined on a
    half-voxel grid.
  - Tissue: FSL_SEG/*_fseg codes 1 = CSF, 2 = grey, 3 = white matter
    (ordered by mean intensity). Brain = T88 masked image > 0.

Label codes per 224 px slice (data/processed/masks_224/labels.u8, rows
aligned with data/processed/cache_224/index.csv):
  0 outside head, 1 head but not brain (scalp, skull, eyes, neck),
  2 brain (other), 3 hippocampus, 4 amygdala, 5 parahippocampal gyrus
  (3-5 within grey matter), 6 lateral ventricles (within CSF),
  7 precentral gyrus, 8 occipital cortex (7-8 within grey matter).
Regions come from src/paper4_atlas.py (Harvard-Oxford, in T88_111 space).

Stages:
  gate   correspondence gate: raw slice through the cache geometry vs the
         cached image, inside the head; the named slice must also beat its
         neighbours (k +- 1, 2) and the other repeat scans at k.
  build  label maps for every present row, plus per-scan region coverage.
  qc     overlay figure of a random sample of slices.

Usage: python src/paper4_masks.py --stage gate [--limit 20]
       python src/paper4_masks.py --stage build
       python src/paper4_masks.py --stage qc
"""

import argparse
import glob
import json
import os
from multiprocessing import Pool

import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import map_coordinates, zoom

from subjects import ROOT

RAW = ROOT / "data" / "raw" / "oasis1"
CACHE = ROOT / "data" / "processed" / "cache_224"
OUT = ROOT / "data" / "processed" / "masks_224"
REP = ROOT / "reports" / "paper4" / "masks"
SIZE, JPG_H, JPG_W = 224, 248, 496
RV = np.array([1.0, 1.0, 1.25])             # raw voxel size (mm)
FR = np.array([-1.0, 1.0, 1.0])             # raw axis signs in 4dfp mm
FA = np.array([-1.0, 1.0, 1.0])             # atlas axis signs
AC = np.array([87.5, 122.5, 75.5])          # atlas origin (0-based voxel)
GATE_SLICES = [100, 115, 130, 145, 160]
REVIEW_R, BUILD_R = 0.98, 0.97   # slices below REVIEW_R are listed for inspection; build floor
NAMES = {0: "outside", 1: "head_nonbrain", 2: "brain_other", 3: "hippocampus", 4: "amygdala",
         5: "parahippocampal", 6: "lateral_ventricles", 7: "precentral", 8: "occipital"}
GM_REGIONS, CSF_REGIONS = (3, 4, 5, 7, 8), (6,)
SEED = 20261209


def load(p):
    return np.asarray(nib.load(p).dataobj).squeeze()


def session_dir(subject, session):
    d = glob.glob(str(RAW / "disc" / "*" / f"{subject}_MR{session}"))
    return d[0] if d else None


def read_t4(path):
    lines = open(path).read().split("\n")
    i = [k for k, l in enumerate(lines) if l.strip() == "t4"][0]
    return np.array([[float(x) for x in lines[i + 1 + r].split()] for r in range(4)])


def raw_to_atlas(idx, T, dims):
    xr = FR * (idx - (np.asarray(dims) / 2 - 0.5)) * RV
    Ti = np.linalg.inv(T)
    return (xr @ Ti[:3, :3].T + Ti[:3, 3]) / FA + AC


def to_cache(sl, box, label):
    """Raw axial slice (axis0 x axis2, 256 x 128) -> 224 x 224 cache geometry."""
    y0, y1, x0, x1 = box
    a = zoom(sl.T.astype(np.float32), (JPG_H / sl.shape[1], JPG_W / sl.shape[0]), order=0 if label else 1)
    a = a[y0:y1, x0:x1]
    h, w = a.shape
    s = max(h, w)
    sq = np.zeros((s, s), np.float32)
    oy, ox = (s - h) // 2, (s - w) // 2
    sq[oy:oy + h, ox:ox + w] = a
    if label:
        return np.asarray(Image.fromarray(sq.astype(np.uint8)).resize((SIZE, SIZE), Image.NEAREST))
    return np.asarray(Image.fromarray(sq).resize((SIZE, SIZE), Image.BILINEAR))


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def scan_rows():
    inv = pd.read_csv(ROOT / "data" / "inventory" / "images.csv", usecols=["subject", "session", "repeat", "slice"])
    idx = pd.read_csv(CACHE / "index.csv", usecols=["present", "y0", "y1", "x0", "x1"])
    rows = inv.join(idx)
    rows = rows[rows["present"] == 1]
    return {k: g for k, g in rows.groupby(["subject", "session", "repeat"])}


def open_cache(mode="r"):
    meta = json.loads((CACHE / "meta.json").read_text())
    return np.memmap(CACHE / "images.u8", np.uint8, mode, shape=(meta["n"], SIZE, SIZE))


def raw_volume(sdir, subject, session, repeat):
    p = f"{sdir}/RAW/{subject}_MR{session}_mpr-{repeat}_anon.hdr"
    return load(p).astype(np.float32) if os.path.exists(p) else None


# ---------------------------------------------------------------- gate
def gate_scan(args):
    (subject, session, repeat), g = args
    sdir = session_dir(subject, session)
    if sdir is None:
        return [{"subject": subject, "session": session, "repeat": repeat, "status": "no session"}]
    vol = raw_volume(sdir, subject, session, repeat)
    if vol is None:
        return [{"subject": subject, "session": session, "repeat": repeat, "status": "no raw scan"}]
    others = {}
    for p in glob.glob(f"{sdir}/RAW/{subject}_MR{session}_mpr-*_anon.hdr"):
        n = int(p.split("_mpr-")[1].split("_")[0])
        if n != repeat:
            others[n] = load(p).astype(np.float32)
    cache = open_cache()
    out = []
    for k in GATE_SLICES:
        r = g[g["slice"] == k]
        if r.empty:
            continue
        rid = r.index[0]
        box = r.loc[rid, ["y0", "y1", "x0", "x1"]].astype(int).tolist()
        img = cache[rid].astype(np.float32)
        head = img > 0
        named = corr(to_cache(vol[:, k, :], box, False)[head], img[head])
        alt = {f"slice{d:+d}": corr(to_cache(vol[:, k + d, :], box, False)[head], img[head])
               for d in (-2, -1, 1, 2)}
        alt.update({f"repeat{n}": corr(to_cache(v[:, k, :], box, False)[head], img[head]) for n, v in others.items()})
        best_alt = max(alt, key=alt.get)
        out.append({"subject": subject, "session": session, "repeat": repeat, "slice": k, "status": "ok",
                    "r_named": named, "r_best_alternative": alt[best_alt], "best_alternative": best_alt,
                    "named_wins": named > alt[best_alt]})
    return out


def stage_gate(limit, workers):
    scans = scan_rows()
    keys = sorted(scans)
    if limit:
        subs = sorted({k[0] for k in keys})[:limit]
        keys = [k for k in keys if k[0] in subs]
    with Pool(workers) as pool:
        res = [r for rr in pool.imap_unordered(gate_scan, [(k, scans[k]) for k in keys]) for r in rr]
    df = pd.DataFrame(res).sort_values(["subject", "session", "repeat", "slice"])
    REP.mkdir(parents=True, exist_ok=True)
    name = "gate_first.csv" if limit else "gate.csv"
    df.to_csv(REP / name, index=False, float_format="%.4f")
    ok = df[df["status"] == "ok"]
    per_scan = ok.groupby(["subject", "session", "repeat"]).agg(r_min=("r_named", "min"),
                                                                 wins=("named_wins", "all"))
    q = ok["r_named"].quantile([0, 0.01, 0.05, 0.5]).round(4).to_dict()
    lines = [f"# Correspondence gate ({'first ' + str(limit) + ' subjects' if limit else 'all scans'})", "",
             f"Scans: {len(per_scan)}; checked slices: {len(ok)}; "
             f"not available: {int((df['status'] != 'ok').sum())}.",
             f"r (named slice vs cached image, inside head): min {q[0.0]}, 1% {q[0.01]}, 5% {q[0.05]}, "
             f"median {q[0.5]}.",
             f"Named slice beats every alternative (k +- 1, 2; other repeats at k): "
             f"{int(ok['named_wins'].sum())}/{len(ok)} slices, {int(per_scan['wins'].sum())}/{len(per_scan)} scans.",
             f"Best alternative r: median {ok['r_best_alternative'].median():.4f}, "
             f"max {ok['r_best_alternative'].max():.4f}.", ""]
    bad = ok[~ok["named_wins"]]
    if len(bad):
        lines += ["Slices where an alternative won:", "", bad.to_string(index=False), ""]
    low = ok[ok["r_named"] < REVIEW_R]
    lines += [f"Slices with r below {REVIEW_R} (the threshold proposed in the second check), inspected: "
              f"{len(low)}, from {low['subject'].nunique()} subjects; identity margin (r named - best "
              f"alternative) min {(low['r_named'] - low['r_best_alternative']).min() if len(low) else float('nan'):.3f}.",
              ""]
    if len(low):
        lines += [low[["subject", "session", "repeat", "slice", "r_named", "r_best_alternative",
                       "best_alternative"]].to_string(index=False), ""]
    lines += [f"Rule used by --stage build: the named slice wins every comparison and r >= {BUILD_R} "
              f"(a floor below the observed range; identity, not absolute r, is the test, because a "
              f"near-identical repeat scan can reach r {ok['r_best_alternative'].max():.3f}).", ""]
    miss = df[df["status"] != "ok"]
    if len(miss):
        lines += ["Not available:", "", miss[["subject", "session", "repeat", "status"]].to_string(index=False)]
    (REP / name.replace(".csv", ".md")).write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:6]))


# ---------------------------------------------------------------- build
def subject_labels(sdir):
    t88 = glob.glob(f"{sdir}/PROCESSED/MPRAGE/T88_111/*_t88_masked_gfc.hdr")[0]
    brain = load(t88) > 0
    seg = load(glob.glob(f"{sdir}/FSL_SEG/*_fseg.hdr")[0])
    reg = np.asarray(nib.load(RAW / "derived" / "t88_regions.nii.gz").dataobj)
    lab = np.where(brain, 2, 0).astype(np.uint8)
    for c in GM_REGIONS:
        lab[(reg == c) & (seg == 2)] = c
    for c in CSF_REGIONS:
        lab[(reg == c) & (seg == 1)] = c
    return lab


def build_scan(args):
    (subject, session, repeat), g = args
    info = {"subject": subject, "session": session, "repeat": repeat}
    sdir = session_dir(subject, session)
    vol = raw_volume(sdir, subject, session, repeat) if sdir else None
    t4 = f"{sdir}/PROCESSED/MPRAGE/T88_111/t4_files/{subject}_MR{session}_mpr-{repeat}_anon_to_711-2C_t4"
    if vol is None or not os.path.exists(t4):
        return info | {"status": "missing"}, []
    lab = subject_labels(sdir)
    T = read_t4(t4)
    # whole raw volume at raw resolution: region coverage of the released slice range
    ii, jj, kk = np.meshgrid(*[np.arange(n) for n in vol.shape], indexing="ij")
    full = map_coordinates(lab, raw_to_atlas(np.stack([ii, jj, kk], -1).reshape(-1, 3), T, vol.shape).T,
                           order=0, cval=0).reshape(vol.shape).astype(np.uint8)
    lo, hi = int(g["slice"].min()), int(g["slice"].max())
    for c in range(2, 9):
        tot = int((full == c).sum())
        inside = int((full[:, lo:hi + 1, :] == c).sum())
        info[f"{NAMES[c]}_share_in_slices"] = inside / tot if tot else np.nan
        info[f"{NAMES[c]}_n_slices"] = int(((full[:, lo:hi + 1, :] == c).sum((0, 2)) > 0).sum())
    cache = open_cache()
    maps = []
    for rid, r in g.iterrows():
        box = r[["y0", "y1", "x0", "x1"]].astype(int).tolist()
        m = to_cache(full[:, int(r["slice"]), :], box, True)
        head = cache[rid] > 0
        m = np.where(head, np.where(m == 0, 1, m), 0).astype(np.uint8)
        maps.append((rid, m))
    return info | {"status": "ok"}, maps


def stage_build(r_min, workers):
    gate = pd.read_csv(REP / "gate.csv")
    ok = gate[gate["status"] == "ok"]
    scan_ok = ok.groupby(["subject", "session", "repeat"]).apply(
        lambda d: bool(d["named_wins"].all() and d["r_named"].min() >= r_min), include_groups=False)
    scans = scan_rows()
    keys = [k for k in sorted(scans) if scan_ok.get(k, False)]
    meta = json.loads((CACHE / "meta.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    labels = np.memmap(OUT / "labels.u8", np.uint8, "w+", shape=(meta["n"], SIZE, SIZE))
    has = np.zeros(meta["n"], np.uint8)
    infos = []
    with Pool(workers) as pool:
        for info, maps in pool.imap_unordered(build_scan, [(k, scans[k]) for k in keys]):
            infos.append(info)
            for rid, m in maps:
                labels[rid] = m
                has[rid] = 1
    labels.flush()
    pd.DataFrame({"has_mask": has}).to_csv(OUT / "index.csv", index=False)
    (OUT / "meta.json").write_text(json.dumps({"size": SIZE, "n": meta["n"], "with_mask": int(has.sum()),
                                               "codes": NAMES, "gate_r_min": r_min}, indent=2))
    cov = pd.DataFrame(infos).sort_values(["subject", "session", "repeat"])
    cov.to_csv(REP / "coverage.csv", index=False, float_format="%.4f")
    # area share per code over all masked slices (in-head pixels)
    rows = np.where(has == 1)[0]
    counts = np.zeros(9)
    for i in range(0, len(rows), 2048):
        counts += np.bincount(labels[rows[i:i + 2048]].ravel(), minlength=9)[:9]
    head = counts[1:].sum()
    lines = ["# Label maps (src/paper4_masks.py --stage build)", "",
             f"Gate: r_min = {r_min}, named slice must win. Scans passing: {len(keys)} of {len(scans)}; "
             f"slices with a mask: {int(has.sum())} of {int(sum(len(g) for g in scans.values()))}.", "",
             "| region | share of in-head pixels | median share of the region's volume inside the released "
             "slices | median slices containing it (of 61) |", "|---|---|---|---|"]
    ok_cov = cov[cov["status"] == "ok"]
    for c in range(1, 9):
        s = counts[c] / head
        if c >= 2:
            lines.append(f"| {NAMES[c]} | {s:.4f} | {ok_cov[f'{NAMES[c]}_share_in_slices'].median():.3f} | "
                         f"{ok_cov[f'{NAMES[c]}_n_slices'].median():.0f} |")
        else:
            lines.append(f"| {NAMES[c]} | {s:.4f} | | |")
    (REP / "labels.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ---------------------------------------------------------------- qc
def stage_qc(n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    meta = json.loads((OUT / "meta.json").read_text())
    labels = np.memmap(OUT / "labels.u8", np.uint8, "r", shape=(meta["n"], SIZE, SIZE))
    has = pd.read_csv(OUT / "index.csv")["has_mask"].to_numpy()
    rng = np.random.default_rng(SEED)
    pick = np.sort(rng.choice(np.where(has == 1)[0], n, replace=False))
    cache = open_cache()
    inv = pd.read_csv(ROOT / "data" / "inventory" / "images.csv", usecols=["subject", "session", "repeat", "slice"])
    cols = 6
    fig, axs = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(2.2 * cols, 2.3 * np.ceil(n / cols)))
    cmap = plt.get_cmap("tab10")
    for ax, rid in zip(axs.ravel(), pick):
        ax.imshow(cache[rid], cmap="gray")
        m = labels[rid]
        ax.contour(m >= 2, levels=[0.5], colors=["#ffffff"], linewidths=0.4)
        for c in range(3, 9):
            if (m == c).any():
                ax.contour(m == c, levels=[0.5], colors=[cmap(c)], linewidths=0.6)
        r = inv.loc[rid]
        ax.set_title(f"{r['subject'][5:]} s{r['session']} r{r['repeat']} k{r['slice']}", fontsize=6)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axs.ravel()[len(pick):]:
        ax.axis("off")
    h = [plt.Line2D([], [], color="#ffffff" if c == 2 else cmap(c)) for c in range(2, 9)]
    fig.legend(h, ["brain"] + [NAMES[c] for c in range(3, 9)], loc="lower center", ncol=7, fontsize=7,
               facecolor="#888888")
    fig.savefig(REP / "qc_sample.png", dpi=120, bbox_inches="tight")
    pd.DataFrame({"row": pick}).join(inv.loc[pick].reset_index(drop=True)).to_csv(REP / "qc_sample.csv", index=False)
    print(f"QC figure: {REP / 'qc_sample.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["gate", "build", "qc"], required=True)
    ap.add_argument("--limit", type=int, default=0, help="gate: first N subjects only")
    ap.add_argument("--r-min", type=float, default=BUILD_R, help="build: r floor (identity is also required)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n-qc", type=int, default=36)
    args = ap.parse_args()
    if args.stage == "gate":
        stage_gate(args.limit, args.workers)
    elif args.stage == "build":
        stage_build(args.r_min, args.workers)
    else:
        stage_qc(args.n_qc)


if __name__ == "__main__":
    main()
