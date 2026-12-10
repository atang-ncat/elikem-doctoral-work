"""Paper 4 pilot: can maps find the planted mark? (added 2026-12-10, after pilot part 2)

For the grouped model G and each planted-artefact model given, on the audit
images clean and with the mark added:
  gradcam7    Grad-CAM as in src/paper4_explain.py (7 x 7)
  gradcam14   Grad-CAM one stage earlier (14 x 14): layer3 (ResNet18),
              features.denseblock3 (DenseNet121), features[5] (EfficientNet-B0),
              ViT patch tokens at the same layer without pooling
  occlusion   16 px patch, stride 8, set to the background value (0);
              map = mean drop in predicted-class probability over the patches
              covering a pixel (clamped at 0); on a fixed subset of images
Measures: share of the map on the 10 x 10 mark, enrichment (share / area),
share of mark pixels in the top 1% of the map, whether the map's maximum is on
the mark; for occlusion also the drop when the patch on the mark is covered.

Usage: python src/paper4_markcheck.py --gpu 0 --variants P=runs/paper4/artefact/age60 [...]
Writes reports/paper4/markcheck/<tag>.csv
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data import GPUImages, load_index, open_cache
from paper4_explain import MODELS, SEED, OneChannel, audit_images, gradcam, normalise
from paper4_train import MARK_COLS, MARK_ROWS, MARK_VALUE
from subjects import ROOT
from train import build_model

OUT = ROOT / "reports" / "paper4" / "markcheck"
PATCH, STRIDE, N_OCC = 16, 8, 96


def layer14(name, net):
    if name == "vit_b_16":
        return net.encoder.layers[-1].ln_1
    return {"resnet18": lambda: net.layer3, "densenet121": lambda: net.features.denseblock3,
            "efficientnet_b0": lambda: net.features[5]}[name]()


def gradcam14(name, model, x, t):
    store = {}

    def hook(_, __, out):
        out.retain_grad()
        store["a"] = out

    h = layer14(name, model.net).register_forward_hook(hook)
    out = model(x)
    h.remove()
    out.gather(1, t[:, None]).sum().backward()
    a, g = store["a"], store["a"].grad
    if name == "vit_b_16":
        a, g = [z[:, 1:].transpose(1, 2).reshape(z.shape[0], -1, 14, 14) for z in (a, g)]
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
    return F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0].detach()


@torch.no_grad()
def occlusion(model, x, t):
    """x: (1, 1, H, W). Returns (map (H, W), drop when the patch at the mark is covered)."""
    H = x.shape[-1]
    pos = list(range(0, H - PATCH + 1, STRIDE))
    p0 = torch.softmax(model(x).float(), 1)[0, t]
    imgs, where = [], []
    for r in pos:
        for c in pos:
            z = x[0].clone()
            z[:, r:r + PATCH, c:c + PATCH] = 0
            imgs.append(z)
            where.append((r, c))
    drops = []
    for i in range(0, len(imgs), 256):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = torch.softmax(model(torch.stack(imgs[i:i + 256])).float(), 1)[:, t]
        drops.append(p0 - p)
    drops = torch.cat(drops)
    acc = torch.zeros(H, H, device=x.device)
    cnt = torch.zeros(H, H, device=x.device)
    mark_drop = None
    for d, (r, c) in zip(drops, where):
        acc[r:r + PATCH, c:c + PATCH] += d
        cnt[r:r + PATCH, c:c + PATCH] += 1
        if (r, c) == (0, 0):  # rows/cols 0-15 cover the whole mark (6-15)
            mark_drop = float(d)
    return (acc / cnt.clamp_min(1)).clamp_min(0), mark_drop


def mark_measures(m, mark):
    """m: (B, H, W) non-negative, normalised."""
    share = (m * mark).sum((1, 2))
    flat = m.flatten(1)
    thr = torch.quantile(flat.float(), 0.99, dim=1, keepdim=True)
    top = ((flat >= thr) & (mark.flatten()[None] > 0)).sum(1) / mark.sum()
    argmax_on = mark.flatten()[flat.argmax(1)] > 0
    return share, top, argmax_on


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--variants", nargs="+", required=True,
                    help="TAG=dir with <model>/r0_f0/model.pt below it")
    ap.add_argument("--out", default="markcheck")
    args = ap.parse_args()
    dev = torch.device(f"cuda:{args.gpu}")

    idx, meta = load_index()
    rows = audit_images(idx)
    ids = rows.index.to_numpy()
    imgs = GPUImages(open_cache(meta), [rows], dev)
    occ_ids = set(np.random.default_rng(SEED).choice(len(ids), min(N_OCC, len(ids)), replace=False).tolist())
    mark = torch.zeros(224, 224, device=dev)
    mark[MARK_ROWS, MARK_COLS] = 1
    area = float(mark.mean())
    variants = dict(v.split("=", 1) for v in args.variants)

    recs = []
    for name in args.models:
        paths = {"G": ROOT / "runs" / "attribution" / "grouped" / name / "model.pt",
                 **{k: ROOT / d / name / "r0_f0" / "model.pt" for k, d in variants.items()}}
        for kind, p in paths.items():
            net = build_model(name)
            net.load_state_dict(torch.load(p, map_location="cpu"))
            net = OneChannel(net).to(dev).float().eval()
            t0 = time.time()
            for marked in [False, True]:
                for i in range(0, len(ids), args.batch):
                    x = imgs.batch(ids[i:i + args.batch])[:, :1].contiguous()
                    if marked:
                        x = x.clone()
                        x[:, :, MARK_ROWS, MARK_COLS] += MARK_VALUE
                    with torch.no_grad():
                        logit = net(x)
                    t = logit.argmax(1)
                    maps = {"gradcam7": gradcam(name, net, x, t), "gradcam14": gradcam14(name, net, x, t)}
                    net.zero_grad(set_to_none=True)
                    for method, m in maps.items():
                        sh, top, am = mark_measures(normalise(m), mark)
                        for j, rid in enumerate(ids[i:i + args.batch]):
                            recs.append({"model": name, "kind": kind, "marked": marked, "method": method,
                                         "row": int(rid), "subject": rows.loc[rid, "subject"],
                                         "pred": int(t[j]), "mark_share": float(sh[j]),
                                         "mark_enrich": float(sh[j]) / area, "mark_top1": float(top[j]),
                                         "argmax_on_mark": bool(am[j]), "occl_mark_drop": np.nan})
                    for j in range(len(t)):
                        if i + j not in occ_ids:
                            continue
                        om, md = occlusion(net, x[j:j + 1], int(t[j]))
                        sh, top, am = mark_measures(normalise(om[None]), mark)
                        rid = ids[i + j]
                        recs.append({"model": name, "kind": kind, "marked": marked, "method": "occlusion",
                                     "row": int(rid), "subject": rows.loc[rid, "subject"], "pred": int(t[j]),
                                     "mark_share": float(sh[0]), "mark_enrich": float(sh[0]) / area,
                                     "mark_top1": float(top[0]), "argmax_on_mark": bool(am[0]),
                                     "occl_mark_drop": md})
            print(f"{name} {kind}: {time.time() - t0:.0f} s", flush=True)
            net.cpu()
            torch.cuda.empty_cache()

    df = pd.DataFrame(recs)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{args.out}.csv", index=False, float_format="%.5g")
    s = df.groupby(["model", "method", "kind", "marked", "subject"])[
        ["mark_enrich", "mark_top1", "argmax_on_mark", "occl_mark_drop"]].mean() \
        .groupby(["model", "method", "kind", "marked"]).mean()
    (OUT / f"{args.out}_summary.txt").write_text(s.round(3).to_string() + "\n")
    print(s.round(3).to_string())
    (OUT / f"{args.out}_config.json").write_text(json.dumps(vars(args), indent=2))


if __name__ == "__main__":
    main()
