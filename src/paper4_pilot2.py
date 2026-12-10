"""Paper 4 pilot, part 2: maps of the 1-fold pilot trainings, for the [pilot] margins.

Models (repeat 0, fold 0; architecture by architecture):
  G        runs/attribution/grouped/<m>            (age >= 60, grouped, seed 20261102)
  L        runs/attribution/leaked/<m>             (age >= 60, leaked)
  G1, G2   runs/paper4/retrain/grouped/age60/<m>/s2026121{0,1}_r0_f0  (retraining null)
  P        runs/paper4/artefact/age60/<m>/r0_f0    (planted artefact), maps on clean
           images (P) and on the same images with the mark added (Pm)
  A        runs/paper4/age/full/<m>/r0_f0          (age regressor; one output)

Images: the audit set of src/paper4_explain.py. Its subjects are all in the
full-cohort fold-0 test set, so A has not seen them either. Methods,
targets and measures as in src/paper4_explain.py, plus mark_share (share of
the map on the 10 x 10 mark square). Background ablation for the classifiers
(not A). Faithfulness is not repeated here.

Detection score (pilot form of plan section 5): logistic regression on maps
average-pooled to 28 x 28, standardised, 5-fold cross-validation grouped by
subject; AUROC of telling which of two models made a map. With one model per
condition this is leave-subjects-out only, not leave-models-out.

Writes reports/paper4/pilot2/{measures,stability,detection,background_ablation,
timing}.csv; maps to runs/paper4/pilot2/maps/.

Usage: python src/paper4_pilot2.py --gpu 0 [--smoke]
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import GPUImages, load_index, open_cache
from paper4_explain import (MASKS, MODELS, SEED, OneChannel, audit_images, explain, map_measures,
                            methods_for, pooled, topk_iou)
from paper4_train import MARK_COLS, MARK_ROWS, MARK_VALUE
from subjects import ROOT
from train import build_model

MAPS = ROOT / "runs" / "paper4" / "pilot2" / "maps"
OUT = ROOT / "reports" / "paper4" / "pilot2"
RETRAIN_SEEDS = [20261210, 20261211]
PAIRS = [("G", "G1"), ("G", "G2"), ("G1", "G2"), ("G", "L"), ("G", "P"), ("G", "Pm"), ("G", "A"),
         ("L", "G1"), ("L", "G2"), ("GF", "A"), ("G", "GF")]


def model_paths(name):
    r = ROOT / "runs"
    return {"G": (r / "attribution" / "grouped" / name, 3),
            "L": (r / "attribution" / "leaked" / name, 3),
            "G1": (r / "paper4" / "retrain" / "grouped" / "age60" / name / f"s{RETRAIN_SEEDS[0]}_r0_f0", 3),
            "G2": (r / "paper4" / "retrain" / "grouped" / "age60" / name / f"s{RETRAIN_SEEDS[1]}_r0_f0", 3),
            "P": (r / "paper4" / "artefact" / "age60" / name / "r0_f0", 3),
            "A": (r / "paper4" / "age" / "full" / name / "r0_f0", 1),
            "GF": (r / "paper4" / "gf" / "grouped" / "full" / name / "r0_f0", 3)}


def load(path, n_classes, name, dev):
    m = build_model(name, n_classes=n_classes)
    m.load_state_dict(torch.load(path / "model.pt", map_location="cpu"))
    return OneChannel(m).to(dev).float().eval()


def marked(x):
    x = x.clone()
    x[:, :, MARK_ROWS, MARK_COLS] += MARK_VALUE
    return x


def detection(Xa, Xb, groups):
    X = np.concatenate([Xa, Xb])
    y = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]
    g = np.r_[groups, groups]
    score = np.zeros(len(y))
    for tr, te in GroupKFold(min(5, len(set(groups)))).split(X, y, g):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        clf.fit(X[tr], y[tr])
        score[te] = clf.decision_function(X[te])
    return roc_auc_score(y, score)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--smoke", action="store_true", help="24 images, nothing written")
    ap.add_argument("--kinds", nargs="+", default=["G", "L", "G1", "G2", "P", "A"],
                    help="models to explain (GF added 2026-12-10, run separately with --tag gf)")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    args = ap.parse_args()
    dev = torch.device(f"cuda:{args.gpu}")
    torch.backends.cudnn.benchmark = False

    idx, meta = load_index()
    rows = audit_images(idx)
    if args.smoke:
        rows = rows.iloc[:24]
    ids = rows.index.to_numpy()
    subj = rows["subject"].to_numpy()
    imgs = GPUImages(open_cache(meta), [rows], dev)
    mmeta = json.loads((MASKS / "meta.json").read_text())
    labels_all = np.memmap(MASKS / "labels.u8", np.uint8, "r", shape=(mmeta["n"], 224, 224))
    lab = torch.from_numpy(np.ascontiguousarray(labels_all[ids])).to(dev)
    mark = torch.zeros(224, 224, device=dev)
    mark[MARK_ROWS, MARK_COLS] = 1
    print(f"{len(ids)} images, {rows['subject'].nunique()} subjects", flush=True)

    recs, stab, det, bg, timing = [], [], [], [], []
    for name in args.models:
        paths = model_paths(name)
        nets = {k: load(p, n, name, dev) for k, (p, n) in paths.items() if k in args.kinds}
        runs = [(k, k, False) for k in nets] + ([("Pm", "P", True)] if "P" in nets else [])
        kinds = {k for k, _, _ in runs}
        maps = {}
        for kind, key, add in runs:
            net = nets[key]
            for method in methods_for(name):
                gen = torch.Generator(device=dev).manual_seed(SEED)
                out = []
                torch.cuda.synchronize(dev)
                t0 = time.time()
                for i in range(0, len(ids), args.batch):
                    x = imgs.batch(ids[i:i + args.batch])
                    x = (marked(x) if add else x)[:, :1].contiguous()
                    m, t, _ = explain(name, method, net, x, gen)
                    meas = map_measures(m, lab[i:i + args.batch])
                    ms = (m * mark).sum((1, 2)).detach().cpu().numpy()
                    for j, rid in enumerate(ids[i:i + args.batch]):
                        recs.append({"model": name, "kind": kind, "method": method, "row": int(rid),
                                     "subject": rows.loc[rid, "subject"], "slice": int(rows.loc[rid, "slice"]),
                                     "target": int(t[j]), "mark_share": float(ms[j]),
                                     **{k: float(v[j]) for k, v in meas.items()}})
                    out.append(m.half().cpu())
                torch.cuda.synchronize(dev)
                timing.append({"model": name, "kind": kind, "method": method,
                               "ms_per_image": 1000 * (time.time() - t0) / len(ids)})
                maps[(kind, method)] = torch.cat(out)
                if not args.smoke:
                    MAPS.mkdir(parents=True, exist_ok=True)
                    np.save(MAPS / f"{name}__{kind}__{method}.npy", maps[(kind, method)].numpy())
                print(f"{name} {kind} {method}: {timing[-1]['ms_per_image']:.1f} ms/image", flush=True)

        for method in methods_for(name):
            P56 = {k: pooled(maps[(k, method)]) for k, _, _ in runs}
            P28 = {k: pooled(maps[(k, method)], 8) for k, _, _ in runs}
            for a, b in [(a, b) for a, b in PAIRS if a in kinds and b in kinds]:
                rho = [spearmanr(P56[a][j], P56[b][j]).statistic for j in range(len(ids))]
                iou = topk_iou(P56[a], P56[b])
                for j, rid in enumerate(ids):
                    stab.append({"model": name, "method": method, "pair": f"{a}-{b}", "row": int(rid),
                                 "subject": subj[j], "spearman": rho[j], "top10_iou": iou[j]})
                det.append({"model": name, "method": method, "pair": f"{a}-{b}",
                            "auroc": detection(P28[a], P28[b], subj)})
            print(name, method, {d["pair"]: round(d["auroc"], 3) for d in det if d["model"] == name
                                 and d["method"] == method}, flush=True)

        with torch.no_grad():
            for kind, key, add in runs:
                if key == "A" or args.tag:
                    continue
                net = nets[key]
                for i in range(0, len(ids), args.batch):
                    x = imgs.batch(ids[i:i + args.batch])
                    x = (marked(x) if add else x)[:, :1].contiguous()
                    lb = lab[i:i + args.batch]
                    p0 = torch.softmax(net(x), 1)
                    t = p0.argmax(1)
                    xa = torch.where(lb == 1, torch.zeros_like(x[:, 0]), x[:, 0])[:, None]
                    if add:  # the mark lies outside the head: ablation also removes it
                        xa = torch.where(mark.bool(), torch.zeros_like(xa), xa)
                    p1 = torch.softmax(net(xa), 1)
                    for j, rid in enumerate(ids[i:i + args.batch]):
                        bg.append({"model": name, "kind": kind, "row": int(rid), "subject": subj[i + j],
                                   "label": rows.loc[rid, "label"], "pred": int(t[j]),
                                   "p_target": float(p0[j, t[j]]), "p_target_ablated": float(p1[j, t[j]]),
                                   "flip": bool(p1[j].argmax() != t[j])})
        for net in nets.values():
            net.cpu()
        torch.cuda.empty_cache()

    if args.smoke:
        print(pd.DataFrame(timing).to_string())
        print(pd.DataFrame(det).to_string())
        return
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(recs).to_csv(OUT / f"measures{args.tag}.csv", index=False, float_format="%.6g")
    pd.DataFrame(stab).to_csv(OUT / f"stability{args.tag}.csv", index=False, float_format="%.5g")
    pd.DataFrame(det).to_csv(OUT / f"detection{args.tag}.csv", index=False, float_format="%.4f")
    pd.DataFrame(bg).to_csv(OUT / f"background_ablation{args.tag}.csv", index=False, float_format="%.5g")
    pd.DataFrame(timing).to_csv(OUT / f"timing{args.tag}.csv", index=False, float_format="%.2f")
    print("written", OUT)


if __name__ == "__main__":
    main()
