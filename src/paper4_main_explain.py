"""Paper 4 main maps and measures (analysis_plan.md sections 3-5; tag prereg-paper4).

One job per architecture and outer fold f, on the 236 models in
runs/paper4/main/ (src/paper4_launch.py). Methods, targets and measures are
those of src/paper4_explain.py and src/paper4_markcheck.py (the pilot code),
applied to the main models.

Images (plan section 3):
  audit set   age >= 60, Moderate excluded, 12 slices per subject (4 per slice
              band), from the grouped test subjects of fold f that are also
              leaked test images of fold f (repeat 0); fixed seed.
  full set    the audit rows, plus 12 slices (same rule, second seed) of every
              other full-cohort grouped test subject of fold f, Moderate
              excluded; for GF and A (H2). The audit rows are a subset, so GF
              and A have maps on exactly the images G has.
  occlusion   96 audit images per fold (fixed seed); occlusion and faithfulness
  subset      are computed there.

Models explained (kind: model, images):
  G L M P Pp  repeat 0, fold f, audit set (clean)
  Gm Pm Ppm   G, P, Pp on the audit set with the mark added
  Gr1..Gr4    grouped repeats 1-4: each image by the fold of that repeat whose
              test subjects include the image's subject (unseen there too)
  Gs1..Gs4    fold 0 only: grouped, seeds 20261212-20261215
  GF A        repeat 0, fold f, full set (A: one output, predicted age)
  random      fold 0 only: random weights (sanity check, plan section 4)

Methods: gradcam, ig, smoothgrad, lrp (ResNet18, DenseNet121), rollout
(ViT-B/16), occlusion (subset). CRP and AttnLRP are not computed here.
Target: the predicted class (A: its single output).

Writes reports/paper4/main/<model>/f<f>/:
  measures.csv.gz      per map: location, enrichment, entropy, mark measures
  faithfulness.csv     G L M P Pp GF on the subset: deletion (zero and blur
                       replacement) and insertion vs a random order
  background_ablation.csv, reliance.csv (P, Pp and G on all fold-f test
                       images, mark on vs off), checks.csv, timing.csv,
                       images.csv, done.json
and maps (pooled to 56 x 56, float16) to runs/paper4/main_maps/<model>/f<f>.npz.

Usage:
  python src/paper4_main_explain.py --model resnet18 --fold 0 --gpu 0 [--smoke]
  python src/paper4_main_explain.py --queue --gpu 0     # every job not done, one at a time
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data import LABELS, GPUImages, load_index, open_cache, split
from paper4_explain import (BANDS, MASKS, MODELS, PER_BAND, SEED, SPLIT_SEED, OneChannel, blur,
                            check_rollout_attention, explain, map_measures, methods_for, normalise,
                            random_model)
from paper4_markcheck import mark_measures, occlusion
from paper4_train import MARK_COLS, MARK_ROWS, MARK_VALUE
from subjects import ROOT
from train import build_model

RUNS = ROOT / "runs" / "paper4" / "main"
MAPS = ROOT / "runs" / "paper4" / "main_maps"
OUT = ROOT / "reports" / "paper4" / "main"
FOLDS = ROOT / "data" / "folds" / "folds.csv"
GS_SEEDS = [20261212, 20261213, 20261214, 20261215]
N_SUB = 96
DEL_STEPS, DEL_MAX = 20, 0.5
FAITH_KINDS = ("G", "L", "M", "P", "Pp", "GF")


# ---------------------------------------------------------------- images
def sample12(df, rng):
    rows = []
    for _, g in df.groupby("subject"):
        for lo, hi in BANDS:
            b = g[(g["slice"] >= lo) & (g["slice"] <= hi)].index.to_numpy()
            rows += list(rng.choice(b, min(PER_BAND, len(b)), replace=False))
    return np.sort(np.asarray(rows, dtype=np.int64))


def image_sets(idx, f):
    _, _, gtest = split(idx, "grouped", "age60", 0, f, seed=SPLIT_SEED)
    _, _, ltest = split(idx, "leaked", "age60", 0, f, seed=SPLIT_SEED)
    both = gtest.loc[gtest.index.intersection(ltest.index)]
    both = both[both["label"] != "MOD"]
    audit = both.loc[sample12(both, np.random.default_rng(SEED))]
    _, _, ftest = split(idx, "grouped", "full", 0, f, seed=SPLIT_SEED)
    ftest = ftest[ftest["label"] != "MOD"]
    rest = ftest[~ftest["subject"].isin(set(audit["subject"]))]
    full = pd.concat([audit, rest.loc[sample12(rest, np.random.default_rng(SEED + 1))]]).sort_index()
    sub = np.sort(np.random.default_rng(SEED).choice(audit.index.to_numpy(), min(N_SUB, len(audit)),
                                                     replace=False))
    return audit, full, sub, gtest


# ---------------------------------------------------------------- models
def load_net(name, path, n_classes, dev):
    m = build_model(name, n_classes=n_classes)
    m.load_state_dict(torch.load(path / "model.pt", map_location="cpu"))
    return OneChannel(m).to(dev).float().eval()


def units(name, f, audit, full):
    """(kind, marked, image set, [(model dir or None for random, n_classes, row ids)])."""
    a, fu = audit.index.to_numpy(), full.index.to_numpy()
    r0 = lambda c: RUNS / c / name / f"r0_f{f}"
    out = [("G", False, "audit", [(r0("G"), 3, a)]), ("L", False, "audit", [(r0("L"), 3, a)]),
           ("M", False, "audit", [(r0("M"), 3, a)]), ("P", False, "audit", [(r0("P"), 3, a)]),
           ("Pp", False, "audit", [(r0("Pp"), 3, a)]),
           ("Gm", True, "audit", [(r0("G"), 3, a)]), ("Pm", True, "audit", [(r0("P"), 3, a)]),
           ("Ppm", True, "audit", [(r0("Pp"), 3, a)])]
    folds = pd.read_csv(FOLDS)
    for r in range(1, 5):
        fold_of = folds[folds["repeat"] == r].set_index("subject")["fold"]
        fo = audit["subject"].map(fold_of).to_numpy()
        assert not np.isnan(fo.astype(float)).any(), f"subject without a fold in repeat {r}"
        out.append((f"Gr{r}", False, "audit",
                    [(RUNS / "Gr" / name / f"r{r}_f{g}", 3, a[fo == g]) for g in range(5) if (fo == g).any()]))
    if f == 0:
        for i, s in enumerate(GS_SEEDS, 1):
            out.append((f"Gs{i}", False, "audit", [(RUNS / "Gs" / name / f"s{s}_r0_f0", 3, a)]))
        out.append(("random", False, "audit", [(None, 3, a)]))
    out += [("GF", False, "full", [(r0("GF"), 3, fu)]), ("A", False, "full", [(r0("A"), 1, fu)])]
    return out


def add_mark(x):
    x = x.clone()
    x[:, :, MARK_ROWS, MARK_COLS] += MARK_VALUE
    return x


# ---------------------------------------------------------------- faithfulness
@torch.no_grad()
def curves(model, x, t, order, brain, xb):
    """Area under the predicted-class probability curve: deletion (zero and blur
    replacement) and insertion (from the blurred image), brain pixels in `order`."""
    nb = int(brain.sum())
    ks = np.linspace(0, DEL_MAX, DEL_STEPS + 1)
    idx = torch.nonzero(brain.flatten())[:, 0][order]
    fx, fb = x.flatten(), xb.flatten()
    imgs = {"deletion": [], "deletion_blur": [], "insertion": []}
    for k in ks:
        sel = idx[:int(round(k * nb))]
        z = fx.clone()
        z[sel] = 0.0
        imgs["deletion"].append(z.view_as(x))
        z = fx.clone()
        z[sel] = fb[sel]
        imgs["deletion_blur"].append(z.view_as(x))
        z = fb.clone()
        z[sel] = fx[sel]
        imgs["insertion"].append(z.view_as(x))
    allx = torch.stack(imgs["deletion"] + imgs["deletion_blur"] + imgs["insertion"])
    p = torch.softmax(model(allx), 1)[:, t].view(3, -1)
    ks_t = torch.as_tensor(ks, device=p.device, dtype=p.dtype)
    auc = (torch.trapezoid(p, ks_t, dim=1) / DEL_MAX).tolist()
    return dict(zip(["deletion", "deletion_blur", "insertion"], auc))


# ---------------------------------------------------------------- one job
def run_job(name, f, gpu, batch, smoke):
    dev = torch.device(f"cuda:{gpu}")
    torch.backends.cudnn.benchmark = False
    t_job = time.time()
    idx, meta = load_index()
    audit, full, sub, gtest = image_sets(idx, f)
    if smoke:
        audit = audit.iloc[:24]
        full = pd.concat([audit, full.drop(audit.index).iloc[:12]]).sort_index()
        sub = audit.index.to_numpy()[:4]
        gtest = gtest.iloc[:200]
    sets = {"audit": audit, "full": full}
    imgs = GPUImages(open_cache(meta), [full], dev)
    mmeta = json.loads((MASKS / "meta.json").read_text())
    labels_all = np.memmap(MASKS / "labels.u8", np.uint8, "r", shape=(mmeta["n"], 224, 224))
    labs = {k: torch.from_numpy(np.ascontiguousarray(labels_all[v.index.to_numpy()])).to(dev)
            for k, v in sets.items()}
    lab_of = {k: pd.Series(np.arange(len(v)), index=v.index) for k, v in sets.items()}
    sub_set = set(sub.tolist())
    mark = torch.zeros(224, 224, device=dev)
    mark[MARK_ROWS, MARK_COLS] = 1
    mark_area = float(mark.mean())
    meth = methods_for(name)
    print(f"{name} f{f}: audit {len(audit)} images / {audit['subject'].nunique()} subjects, "
          f"full {len(full)} / {full['subject'].nunique()}, subset {len(sub)}", flush=True)

    recs, faith, bg, checks, timing = [], [], [], [], []
    maps56 = {}
    rand_order = {}
    full_res = {}  # (kind, method) -> {row: map} on the subset, for faithfulness
    for kind, marked, set_name, parts in units(name, f, audit, full):
        rows = sets[set_name]
        t0 = time.time()
        store = {m: {} for m in meth + ["occlusion"]}
        for path, ncls, rids in parts:
            if path is None:
                net = OneChannel(random_model(name)).to(dev).float().eval()
            else:
                net = load_net(name, path, ncls, dev)
            if name == "vit_b_16" and kind in ("G", "random"):
                x0 = imgs.batch(rids[:8])[:, :1].contiguous()
                checks.append({"kind": kind, "check": "rollout attention max |logit diff|",
                               "value": check_rollout_attention(net, x0)})
            for method in meth:
                gen = torch.Generator(device=dev).manual_seed(SEED)
                cons = []
                for i in range(0, len(rids), batch):
                    rb = rids[i:i + batch]
                    x = imgs.batch(rb)
                    x = (add_mark(x) if marked else x)[:, :1].contiguous()
                    with torch.no_grad():
                        out = net(x)
                    m, t, extra = explain(name, method, net, x, gen)
                    lb = labs[set_name][lab_of[set_name].loc[rb].to_numpy()]
                    meas = map_measures(m, lb)
                    sh, top, am = mark_measures(m, mark)
                    score = out[:, 0] if ncls == 1 else torch.softmax(out, 1).gather(1, t[:, None])[:, 0]
                    for j, rid in enumerate(rb):
                        recs.append({"kind": kind, "method": method, "row": int(rid),
                                     "subject": rows.loc[rid, "subject"], "slice": int(rows.loc[rid, "slice"]),
                                     "label": rows.loc[rid, "label"], "model_dir": path.name if path else "random",
                                     "pred": int(t[j]), "score": float(score[j]),
                                     "mark_share": float(sh[j]), "mark_enrich": float(sh[j]) / mark_area,
                                     "mark_top1": float(top[j]), "argmax_on_mark": bool(am[j]),
                                     "occl_mark_drop": np.nan, **{k: float(v[j]) for k, v in meas.items()}})
                    p56 = F.avg_pool2d(m[:, None], 4)[:, 0].half().cpu().numpy()
                    for j, rid in enumerate(rb):
                        store[method][int(rid)] = p56[j]
                        if int(rid) in sub_set and kind in FAITH_KINDS:
                            full_res.setdefault((kind, method), {})[int(rid)] = m[j].half()
                    if extra is not None:
                        cons.append(extra.cpu())
                    net.zero_grad(set_to_none=True)
                if cons:
                    checks.append({"kind": kind, "check": f"{method} conservation median ({path.name if path else 'random'})",
                                   "value": float(torch.cat(cons).median())})
            # occlusion on the subset (classifiers: predicted-class probability; A: its output)
            for rid in [r for r in rids if int(r) in sub_set]:
                x = imgs.batch(np.array([rid]))
                x = (add_mark(x) if marked else x)[:, :1].contiguous()
                if ncls == 1:
                    om, md = occlusion_reg(net, x)
                    t = 0
                else:
                    with torch.no_grad():
                        t = int(net(x).argmax(1))
                    om, md = occlusion(net, x, t)
                m = normalise(om[None])
                lb = labs[set_name][lab_of[set_name].loc[[rid]].to_numpy()]
                meas = map_measures(m, lb)
                sh, top, am = mark_measures(m, mark)
                recs.append({"kind": kind, "method": "occlusion", "row": int(rid),
                             "subject": rows.loc[rid, "subject"], "slice": int(rows.loc[rid, "slice"]),
                             "label": rows.loc[rid, "label"], "model_dir": path.name if path else "random",
                             "pred": t, "score": np.nan, "mark_share": float(sh[0]),
                             "mark_enrich": float(sh[0]) / mark_area, "mark_top1": float(top[0]),
                             "argmax_on_mark": bool(am[0]), "occl_mark_drop": md,
                             **{k: float(v[0]) for k, v in meas.items()}})
                store["occlusion"][int(rid)] = F.avg_pool2d(m[:, None], 4)[0, 0].half().cpu().numpy()
                if kind in FAITH_KINDS:
                    full_res.setdefault((kind, "occlusion"), {})[int(rid)] = m[0].half()
            # faithfulness (repeat-0 classifiers, clean images, subset)
            if kind in FAITH_KINDS:
                for rid in [r for r in rids if int(r) in sub_set]:
                    x = imgs.batch(np.array([rid]))[:, :1].contiguous()
                    li = lab_of[set_name].loc[rid]
                    lb = labs[set_name][li]
                    brain = lb >= 2
                    with torch.no_grad():
                        t = int(net(x).argmax(1))
                    xb = torch.where(lb > 0, blur(x)[0, 0], torch.zeros_like(x[0, 0]))[None]
                    nb = int(brain.sum())
                    if int(rid) not in rand_order:
                        rand_order[int(rid)] = torch.as_tensor(
                            np.random.default_rng(SEED + int(rid)).permutation(nb), device=dev)
                    base = curves(net, x[0], t, rand_order[int(rid)], brain, xb)
                    for method in meth + ["occlusion"]:
                        mp = full_res[(kind, method)][int(rid)].to(dev).float()
                        c = curves(net, x[0], t, torch.argsort(mp[brain], descending=True), brain, xb)
                        faith.append({"kind": kind, "method": method, "row": int(rid),
                                      "subject": rows.loc[rid, "subject"], "pred": t,
                                      **{f"{k}_auc": v for k, v in c.items()},
                                      **{f"{k}_random_auc": v for k, v in base.items()},
                                      "deletion_faithfulness": base["deletion"] - c["deletion"],
                                      "deletion_blur_faithfulness": base["deletion_blur"] - c["deletion_blur"],
                                      "insertion_faithfulness": c["insertion"] - base["insertion"]})
            # background ablation (repeat-0 classifiers)
            if kind in ("G", "L", "M", "P", "Pp", "GF", "Gm", "Pm", "Ppm"):
                with torch.no_grad():
                    for i in range(0, len(rids), batch):
                        rb = rids[i:i + batch]
                        x = imgs.batch(rb)
                        x = (add_mark(x) if marked else x)[:, :1].contiguous()
                        lb = labs[set_name][lab_of[set_name].loc[rb].to_numpy()]
                        p0 = torch.softmax(net(x), 1)
                        t = p0.argmax(1)
                        xa = torch.where(lb == 1, torch.zeros_like(x[:, 0]), x[:, 0])[:, None]
                        if marked:  # the mark lies outside the head: ablation removes it too
                            xa = torch.where(mark.bool(), torch.zeros_like(xa), xa)
                        p1 = torch.softmax(net(xa), 1)
                        for j, rid in enumerate(rb):
                            bg.append({"kind": kind, "row": int(rid), "subject": rows.loc[rid, "subject"],
                                       "label": rows.loc[rid, "label"], "pred": int(t[j]),
                                       "p_target": float(p0[j, t[j]]), "p_target_ablated": float(p1[j, t[j]]),
                                       "flip": bool(p1[j].argmax() != t[j])})
            net.cpu()
            del net
            torch.cuda.empty_cache()
        for method, d in store.items():
            if d:
                maps56[f"{kind}__{method}__rows"] = np.array(sorted(d), dtype=np.int64)
                maps56[f"{kind}__{method}"] = np.stack([d[r] for r in sorted(d)])
        timing.append({"kind": kind, "seconds": time.time() - t0, "n_images": len(rows)})
        print(f"  {kind}: {timing[-1]['seconds']:.0f} s", flush=True)

    rel = reliance(name, f, gtest, dev, batch)

    if smoke:
        print(pd.DataFrame(recs).groupby(["kind", "method"]).size().unstack().to_string())
        print(pd.DataFrame(faith).groupby(["kind", "method"])["deletion_faithfulness"].mean().unstack().round(3))
        print(pd.DataFrame(checks).to_string())
        print(rel.to_string())
        print(f"job {time.time() - t_job:.0f} s (smoke, nothing written)")
        return
    od = OUT / name / f"f{f}"
    od.mkdir(parents=True, exist_ok=True)
    (MAPS / name).mkdir(parents=True, exist_ok=True)
    np.savez(MAPS / name / f"f{f}.npz", **maps56)
    pd.DataFrame(recs).to_csv(od / "measures.csv.gz", index=False, float_format="%.6g")
    pd.DataFrame(faith).to_csv(od / "faithfulness.csv", index=False, float_format="%.5g")
    pd.DataFrame(bg).to_csv(od / "background_ablation.csv", index=False, float_format="%.5g")
    rel.to_csv(od / "reliance.csv", index=False, float_format="%.5g")
    pd.DataFrame(checks).to_csv(od / "checks.csv", index=False, float_format="%.6g")
    pd.DataFrame(timing).to_csv(od / "timing.csv", index=False, float_format="%.1f")
    full[["subject", "slice", "label"]].assign(row=full.index, audit=full.index.isin(audit.index),
                                                subset=full.index.isin(sub)).to_csv(od / "images.csv", index=False)
    (od / "done.json").write_text(json.dumps({"model": name, "fold": f, "seconds": time.time() - t_job,
                                              "finished": datetime.now().isoformat(timespec="seconds")}))
    print(f"written {od} ({time.time() - t_job:.0f} s)", flush=True)


@torch.no_grad()
def occlusion_reg(model, x, patch=16, stride=8):
    """Occlusion for the one-output age model: |change| of the predicted age."""
    H = x.shape[-1]
    y0 = model(x).float()[0, 0]
    acc = torch.zeros(H, H, device=x.device)
    cnt = torch.zeros(H, H, device=x.device)
    pos = [(r, c) for r in range(0, H - patch + 1, stride) for c in range(0, H - patch + 1, stride)]
    mark_drop = None
    for i in range(0, len(pos), 256):
        zs = []
        for r, c in pos[i:i + 256]:
            z = x[0].clone()
            z[:, r:r + patch, c:c + patch] = 0
            zs.append(z)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model(torch.stack(zs)).float()[:, 0]
        for d, (r, c) in zip((y0 - y).abs(), pos[i:i + 256]):
            acc[r:r + patch, c:c + patch] += d
            cnt[r:r + patch, c:c + patch] += 1
            if (r, c) == (0, 0):
                mark_drop = float(d)
    return acc / cnt.clamp_min(1), mark_drop


@torch.no_grad()
def reliance(name, f, gtest, dev, batch):
    """Behavioural reliance on the mark (plan section 2) for G, P and Pp, on every
    fold-f test image (age >= 60) with the mark added to all images vs to none:
    image-level 3-class balanced accuracy (Moderate excluded) and the share of
    non-demented images predicted CDR >= 0.5."""
    _, meta = load_index()
    test = gtest[gtest["label"] != "MOD"]
    imgs = GPUImages(open_cache(meta), [test], dev)
    y = test["label"].map(LABELS).to_numpy()
    out = []
    for kind in ["G", "P", "Pp"]:
        net = load_net(name, RUNS / kind / name / f"r0_f{f}", 3, dev)
        for marked in [False, True]:
            pred = []
            for i in range(0, len(test), 256):
                x = imgs.batch(test.index.to_numpy()[i:i + 256])
                x = (add_mark(x) if marked else x)[:, :1].contiguous()
                pred.append(net(x).argmax(1).cpu().numpy())
            pred = np.concatenate(pred)
            bacc = np.mean([np.mean(pred[y == c] == c) for c in range(3) if (y == c).any()])
            out.append({"kind": kind, "marked": marked, "n_images": len(y), "balanced_acc": bacc,
                        "nd_called_case": float(np.mean(pred[y == 0] != 0))})
        net.cpu()
        del net
        torch.cuda.empty_cache()
    return pd.DataFrame(out)


# ---------------------------------------------------------------- queue
def queue(gpu):
    log = ROOT / "runs" / "paper4" / "main_explain_queue.log"
    todo = [(m, f) for f in range(5) for m in MODELS if not (OUT / m / f"f{f}" / "done.json").exists()]
    fails = 0
    with open(log, "a") as fh:
        def say(s):
            fh.write(f"{datetime.now().isoformat(timespec='seconds')} {s}\n")
            fh.flush()
        say(f"{len(todo)} jobs to run")
        for i, (m, f) in enumerate(todo, 1):
            say(f"START {i}/{len(todo)} {m} f{f}")
            t0 = time.time()
            od = OUT / m / f"f{f}"
            od.mkdir(parents=True, exist_ok=True)
            with open(od / "stdout.log", "w") as so:
                rc = subprocess.call([sys.executable, __file__, "--model", m, "--fold", str(f),
                                      "--gpu", str(gpu)], stdout=so, stderr=subprocess.STDOUT, cwd=ROOT)
            fails += rc != 0
            say(f"{'DONE' if rc == 0 else 'FAIL rc=' + str(rc)} {m} f{f} {time.time() - t0:.0f}s")
        say(f"ALL DONE, {fails} failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--smoke", action="store_true", help="few images, nothing written")
    ap.add_argument("--queue", action="store_true")
    args = ap.parse_args()
    if args.queue:
        queue(args.gpu)
    else:
        run_job(args.model, args.fold, args.gpu, args.batch, args.smoke)


if __name__ == "__main__":
    main()
