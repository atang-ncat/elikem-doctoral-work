"""Paper 4: explanation methods and map measures (pilot on runs/attribution/).

Methods (target = logit of the predicted class; maps on the single input
channel, made non-negative, normalised to sum to 1 per image):
  gradcam      Grad-CAM at the last 7 x 7 stage: layer4 (ResNet18), features
               (DenseNet121, EfficientNet-B0); ViT-B/16: patch tokens (14 x 14) at
               the input of the last block's attention (ln_1; at the final
               encoder output only the class token reaches the head, so patch
               gradients are zero), average-pooled to 7 x 7. ReLU; bilinear to 224 px.
  ig           Integrated Gradients (captum), zero baseline (the background
               value after normalisation), 64 steps; absolute value.
  smoothgrad   16 noisy copies, sigma 15% of the input range; |gradient|.
  lrp          CNNs: zennit EpsilonGammaBox (epsilon dense, gamma conv, box
               rule at the input), ResNet canonizer for ResNet18, batch-norm
               merging for EfficientNet-B0, none for DenseNet121 (its batch
               norms precede the convolutions); absolute value. Conservation (sum of
               relevance / target logit) is recorded as a check.
  rollout      ViT-B/16 only: gradient-weighted attention rollout (Chefer et
               al. 2021) from re-implemented attention that keeps the weights;
               the re-implementation is checked against the model's logits.

Measures per map (labels from src/paper4_masks.py):
  background share; rim share (outer 12 px of the head) and in-brain share,
  both of in-head attribution; per region: share of in-brain attribution and
  enrichment (that share / the region's share of brain area); entropy.
Faithfulness (subset of images): deletion and insertion inside the brain,
  20 steps to 50% of brain pixels, against a random order; background
  ablation per model (scalp, skull, eyes set to the background value).
Stability: Spearman (maps pooled to 56 x 56) and top-10% overlap between
  grouped and leaked maps of the same image; sanity: trained vs the same
  architecture at random weights.

Images (audit set, repeat 0, fold 0, age >= 60, Moderate excluded): the
intersection of the grouped test subjects and the leaked test images, 12 per
subject (4 from each slice band 100-119, 120-139, 140-160), fixed seed.

Usage: python src/paper4_explain.py --gpu 0 [--smoke]
Writes reports/paper4/pilot/*.csv, *.md and runs/paper4/pilot/maps/*.npy
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from scipy.stats import spearmanr

from data import GPUImages, load_index, open_cache, split
from subjects import ROOT
from train import build_model

RUNS = ROOT / "runs" / "attribution"
MAPS = ROOT / "runs" / "paper4" / "pilot" / "maps"
OUT = ROOT / "reports" / "paper4" / "pilot"
MASKS = ROOT / "data" / "processed" / "masks_224"
MODELS = ["resnet18", "densenet121", "efficientnet_b0", "vit_b_16"]
SPLIT_SEED, SEED = 20261102, 20261209
PER_BAND, BANDS = 4, [(100, 119), (120, 139), (140, 160)]
IG_STEPS, N_NOISE, SIGMA, RIM_PX = 64, 16, 0.15, 12
DEL_STEPS, DEL_MAX, N_FAITH = 20, 0.5, 96
REGIONS = {3: "hippocampus", 4: "amygdala", 5: "parahippocampal", 6: "lateral_ventricles",
           7: "precentral", 8: "occipital"}


# ---------------------------------------------------------------- models
class OneChannel(nn.Module):
    """Model on the single input channel (the network sees it copied to 3)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x.expand(-1, 3, -1, -1))


def random_model(name):
    torch.manual_seed(SEED)
    m = {"resnet18": torchvision.models.resnet18, "densenet121": torchvision.models.densenet121,
         "efficientnet_b0": torchvision.models.efficientnet_b0,
         "vit_b_16": torchvision.models.vit_b_16}[name](weights=None, num_classes=3)
    if name == "vit_b_16":  # torchvision zero-initialises the ViT head, which gives zero gradients
        nn.init.normal_(m.heads.head.weight, std=0.02)
    return m


def load_models(name, dev):
    nets = {"random": random_model(name)}
    for proto in ["grouped", "leaked"]:
        m = build_model(name)
        m.load_state_dict(torch.load(RUNS / proto / name / "model.pt", map_location="cpu"))
        nets[proto] = m
    return {k: OneChannel(v).to(dev).float().eval() for k, v in nets.items()}


# ---------------------------------------------------------------- methods
def normalise(m):
    m = m.clamp_min(0)
    return m / m.sum((1, 2), keepdim=True).clamp_min(1e-12)


def target_of(model, x):
    with torch.no_grad():
        return model(x).argmax(1)


def gradcam_layer(name, net):
    if name == "vit_b_16":  # input of the last block's attention: patch tokens still reach the class token
        return net.encoder.layers[-1].ln_1
    return getattr(net, {"resnet18": "layer4", "densenet121": "features", "efficientnet_b0": "features"}[name])


def gradcam(name, model, x, t):
    store = {}

    def hook(_, __, out):
        out.retain_grad()
        store["a"] = out

    h = gradcam_layer(name, model.net).register_forward_hook(hook)
    out = model(x)
    h.remove()
    out.gather(1, t[:, None]).sum().backward()
    a, g = store["a"], store["a"].grad
    if name == "vit_b_16":  # tokens (B, 197, D) -> (B, D, 14, 14), drop the class token
        a, g = [z[:, 1:].transpose(1, 2).reshape(z.shape[0], -1, 14, 14) for z in (a, g)]
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
    if name == "vit_b_16":
        cam = F.avg_pool2d(cam, 2)
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return cam[:, 0].detach()


def integrated_gradients(model, x, t):
    from captum.attr import IntegratedGradients
    ig = IntegratedGradients(model)
    a = ig.attribute(x, baselines=torch.zeros_like(x), target=t, n_steps=IG_STEPS,
                     internal_batch_size=x.shape[0] * 8)
    return a.abs()[:, 0].detach()


def smoothgrad(model, x, t, gen):
    rng = (x.amax((1, 2, 3)) - x.amin((1, 2, 3))).view(-1, 1, 1, 1)
    acc = torch.zeros_like(x)
    for _ in range(N_NOISE):
        xn = (x + torch.randn(x.shape, device=x.device, generator=gen) * SIGMA * rng).requires_grad_(True)
        model(xn).gather(1, t[:, None]).sum().backward()
        acc += xn.grad.abs()
    return acc[:, 0]


def _patch_zennit():
    """zennit 1.0 turns merged batch norms into identities with eps = 0, which
    torch >= 2.10 rejects; use eps = 1e-30 (the identity in float32)."""
    from zennit.canonizers import MergeBatchNorm
    if getattr(MergeBatchNorm, "_paper4_patched", False):
        return
    orig = MergeBatchNorm.merge_batch_norm

    def merge(modules, batch_norm):
        orig(modules, batch_norm)
        object.__setattr__(batch_norm, "eps", 1e-30)

    MergeBatchNorm.merge_batch_norm = staticmethod(merge)
    MergeBatchNorm._paper4_patched = True


def lrp(name, model, x, t):
    _patch_zennit()
    from zennit.attribution import Gradient
    from zennit.canonizers import SequentialMergeBatchNorm
    from zennit.composites import EpsilonGammaBox
    from zennit.torchvision import ResNetCanonizer
    # DenseNet normalises before each convolution (after concatenation), so no
    # batch norm can be merged into a preceding layer; its batch norms pass
    # relevance by gradient (the conservation check shows the effect).
    can = {"resnet18": [ResNetCanonizer()], "efficientnet_b0": [SequentialMergeBatchNorm()],
           "densenet121": []}[name]
    comp = EpsilonGammaBox(low=torch.full_like(x, float(x.min())), high=torch.full_like(x, float(x.max())),
                           canonizers=can)
    with Gradient(model=model, composite=comp) as attr:  # relevance starts at the logit (any output width)
        out, rel = attr(x.clone().requires_grad_(True), lambda o: o * F.one_hot(t, o.shape[1]).float())
    logit = out.gather(1, t[:, None])[:, 0].detach()
    conservation = (rel.sum((1, 2, 3)) / logit).detach()
    return rel.abs()[:, 0].detach(), conservation


class KeepAttention(nn.Module):
    """nn.MultiheadAttention (batch_first, self-attention) that keeps its weights."""

    def __init__(self, mha):
        super().__init__()
        self.mha = mha
        self.attn = None

    def forward(self, q, k, v, need_weights=False):
        m = self.mha
        b, n, d = q.shape
        h = m.num_heads
        qkv = F.linear(q, m.in_proj_weight, m.in_proj_bias).view(b, n, 3, h, d // h).permute(2, 0, 3, 1, 4)
        a = torch.softmax(qkv[0] @ qkv[1].transpose(-2, -1) / (d // h) ** 0.5, dim=-1)
        a.retain_grad()
        self.attn = a
        o = (a @ qkv[2]).transpose(1, 2).reshape(b, n, d)
        return m.out_proj(o), None


def rollout(model, x, t):
    """Chefer et al. 2021: R <- R + mean_heads((grad * attn)^+) R over blocks."""
    blocks = list(model.net.encoder.layers)
    orig = [b.self_attention for b in blocks]
    keep = [KeepAttention(o) for o in orig]
    for b, k in zip(blocks, keep):
        b.self_attention = k
    try:
        out = model(x)
        out.gather(1, t[:, None]).sum().backward()
        n = keep[0].attn.shape[-1]
        R = torch.eye(n, device=x.device).expand(x.shape[0], n, n).clone()
        for k in keep:
            cam = (k.attn.grad * k.attn).clamp_min(0).mean(1)
            R = R + cam @ R
    finally:
        for b, o in zip(blocks, orig):
            b.self_attention = o
    m = R[:, 0, 1:].reshape(-1, 1, 14, 14)
    return F.interpolate(m, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0].detach()


def check_rollout_attention(model, x):
    """Max |logit difference| between the model and the re-implemented attention."""
    with torch.no_grad():
        ref = model(x)
        blocks = list(model.net.encoder.layers)
        orig = [b.self_attention for b in blocks]
        for b in blocks:
            b.self_attention = KeepAttention(b.self_attention)
        try:
            with torch.enable_grad():
                alt = model(x)
        finally:
            for b, o in zip(blocks, orig):
                b.self_attention = o
    return float((ref - alt).abs().max())


def methods_for(name):
    return ["gradcam", "ig", "smoothgrad"] + (["rollout"] if name == "vit_b_16" else ["lrp"])


def explain(name, method, model, x, gen):
    t = target_of(model, x)
    extra = None
    model.zero_grad(set_to_none=True)
    if method == "gradcam":
        m = gradcam(name, model, x, t)
    elif method == "ig":
        m = integrated_gradients(model, x, t)
    elif method == "smoothgrad":
        m = smoothgrad(model, x, t, gen)
    elif method == "lrp":
        m, extra = lrp(name, model, x, t)
    elif method == "rollout":
        m = rollout(model, x, t)
    return normalise(m), t, extra


# ---------------------------------------------------------------- measures
def rim_of(head):
    eroded = 1 - F.max_pool2d(1 - head[:, None], 2 * RIM_PX + 1, stride=1, padding=RIM_PX)[:, 0]
    return head * (1 - eroded)


def map_measures(m, lab):
    head = (lab > 0).float()
    brain = (lab >= 2).float()
    rim = rim_of(head)
    in_head = (m * head).sum((1, 2)).clamp_min(1e-12)
    in_brain = (m * brain).sum((1, 2)).clamp_min(1e-12)
    out = {"background_share": (m * (1 - head)).sum((1, 2)),
           "rim_share": (m * rim).sum((1, 2)) / in_head,
           "rim_area": rim.sum((1, 2)) / head.sum((1, 2)),
           "brain_share": in_brain / in_head,
           "brain_area": brain.sum((1, 2)) / head.sum((1, 2)),
           "entropy": -(m * (m + 1e-12).log()).sum((1, 2))}
    for c, r in REGIONS.items():
        reg = (lab == c).float()
        share = (m * reg).sum((1, 2)) / in_brain
        area = reg.sum((1, 2)) / brain.sum((1, 2)).clamp_min(1)
        out[f"{r}_share"] = share
        out[f"{r}_enrich"] = torch.where(area > 0, share / area.clamp_min(1e-12), torch.full_like(area, float("nan")))
    return {k: v.detach().cpu().numpy() for k, v in out.items()}


@torch.no_grad()
def prob_curve(model, x, t, order, brain, mode, blurred):
    """Predicted-class probability as brain pixels are deleted (or inserted) in `order`."""
    n_brain = int(brain.sum())
    ks = np.linspace(0, DEL_MAX, DEL_STEPS + 1)
    imgs = []
    flat_x, flat_b = x.flatten(), blurred.flatten()
    idx = torch.nonzero(brain.flatten())[:, 0][order]
    for f in ks:
        sel = idx[:int(round(f * n_brain))]
        if mode == "deletion":
            z = flat_x.clone()
            z[sel] = 0.0
        else:
            z = flat_b.clone()
            z[sel] = flat_x[sel]
        imgs.append(z.view_as(x))
    p = torch.softmax(model(torch.stack(imgs)), 1)[:, t]
    return float(torch.trapezoid(p, torch.as_tensor(ks, device=p.device)) / DEL_MAX)


def blur(x, sigma=8.0):
    r = int(3 * sigma)
    g = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    y = F.conv2d(x, g.view(1, 1, 1, -1), padding=(0, r))
    return F.conv2d(y, g.view(1, 1, -1, 1), padding=(r, 0))


def pooled(maps, k=4):
    return F.avg_pool2d(maps[:, None].float(), k)[:, 0].flatten(1).numpy()


def topk_iou(a, b, q=0.9):
    ta, tb = a >= np.quantile(a, q, axis=1, keepdims=True), b >= np.quantile(b, q, axis=1, keepdims=True)
    return (ta & tb).sum(1) / np.maximum((ta | tb).sum(1), 1)


# ---------------------------------------------------------------- images
def audit_images(idx):
    _, _, gtest = split(idx, "grouped", "age60", 0, 0, seed=SPLIT_SEED)
    _, _, ltest = split(idx, "leaked", "age60", 0, 0, seed=SPLIT_SEED)
    both = gtest.loc[gtest.index.intersection(ltest.index)]
    both = both[both["label"] != "MOD"]
    rng = np.random.default_rng(SEED)
    rows = []
    for _, g in both.groupby("subject"):
        for lo, hi in BANDS:
            b = g[(g["slice"] >= lo) & (g["slice"] <= hi)].index.to_numpy()
            rows += list(rng.choice(b, min(PER_BAND, len(b)), replace=False))
    return both.loc[np.sort(np.asarray(rows))]


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--smoke", action="store_true", help="24 images, nothing written")
    args = ap.parse_args()
    dev = torch.device(f"cuda:{args.gpu}")
    torch.backends.cudnn.benchmark = False

    idx, meta = load_index()
    rows = audit_images(idx)
    if args.smoke:
        rows = rows.iloc[:24]
    ids = rows.index.to_numpy()
    imgs = GPUImages(open_cache(meta), [rows], dev)
    mmeta = json.loads((MASKS / "meta.json").read_text())
    labels_all = np.memmap(MASKS / "labels.u8", np.uint8, "r", shape=(mmeta["n"], 224, 224))
    lab = torch.from_numpy(np.ascontiguousarray(labels_all[ids])).to(dev)
    print(f"{len(ids)} images, {rows['subject'].nunique()} subjects", flush=True)
    faith_ids = set(np.random.default_rng(SEED).choice(len(ids), min(N_FAITH, len(ids)), replace=False).tolist())
    rand_order = {}

    recs, timing, checks, faith, bg = [], [], [], [], []
    stab = []
    for name in args.models:
        nets = load_models(name, dev)
        if name == "vit_b_16":
            x0 = imgs.batch(ids[:8])[:, :1].contiguous()
            for kind, net in nets.items():
                checks.append({"model": name, "kind": kind, "check": "rollout attention max |logit diff|",
                               "value": check_rollout_attention(net, x0)})
        maps = {}
        for kind, net in nets.items():
            for method in methods_for(name):
                gen = torch.Generator(device=dev).manual_seed(SEED)
                out, conserv = [], []
                torch.cuda.synchronize(dev)
                t0 = time.time()
                for i in range(0, len(ids), args.batch):
                    x = imgs.batch(ids[i:i + args.batch])[:, :1].contiguous()
                    m, t, extra = explain(name, method, net, x, gen)
                    meas = map_measures(m, lab[i:i + args.batch])
                    for j, rid in enumerate(ids[i:i + args.batch]):
                        recs.append({"model": name, "kind": kind, "method": method, "row": int(rid),
                                     "subject": rows.loc[rid, "subject"], "slice": int(rows.loc[rid, "slice"]),
                                     "target": int(t[j]), **{k: float(v[j]) for k, v in meas.items()}})
                    out.append(m.half().cpu())
                    if extra is not None:
                        conserv.append(extra.cpu())
                torch.cuda.synchronize(dev)
                timing.append({"model": name, "kind": kind, "method": method,
                               "ms_per_image": 1000 * (time.time() - t0) / len(ids)})
                if conserv:
                    c = torch.cat(conserv).numpy()
                    checks.append({"model": name, "kind": kind, "check": f"{method} conservation median",
                                   "value": float(np.median(c))})
                maps[(kind, method)] = torch.cat(out)
                if not args.smoke:
                    MAPS.mkdir(parents=True, exist_ok=True)
                    np.save(MAPS / f"{name}__{kind}__{method}.npy", maps[(kind, method)].numpy())
                print(f"{name} {kind} {method}: {timing[-1]['ms_per_image']:.1f} ms/image", flush=True)

        # stability (grouped vs leaked) and sanity (trained vs random), per method
        for method in methods_for(name):
            P = {k: pooled(maps[(k, method)]) for k in nets}
            for a, b in [("grouped", "leaked"), ("grouped", "random"), ("leaked", "random")]:
                rho = [spearmanr(P[a][j], P[b][j]).statistic for j in range(len(ids))]
                iou = topk_iou(P[a], P[b])
                for j, rid in enumerate(ids):
                    stab.append({"model": name, "method": method, "pair": f"{a}-{b}", "row": int(rid),
                                 "subject": rows.loc[rid, "subject"], "spearman": rho[j], "top10_iou": iou[j]})

        # faithfulness (trained models, subset) and background ablation (all images)
        for kind in ["grouped", "leaked"]:
            net = nets[kind]
            with torch.no_grad():
                for i in range(0, len(ids), args.batch):
                    x = imgs.batch(ids[i:i + args.batch])[:, :1].contiguous()
                    lb = lab[i:i + args.batch]
                    p0 = torch.softmax(net(x), 1)
                    t = p0.argmax(1)
                    xa = torch.where(lb == 1, torch.zeros_like(x[:, 0]), x[:, 0])[:, None]
                    p1 = torch.softmax(net(xa), 1)
                    for j, rid in enumerate(ids[i:i + args.batch]):
                        bg.append({"model": name, "kind": kind, "row": int(rid), "subject": rows.loc[rid, "subject"],
                                   "p_target": float(p0[j, t[j]]), "p_target_ablated": float(p1[j, t[j]]),
                                   "flip": bool(p1[j].argmax() != t[j])})
            torch.cuda.synchronize(dev)
            t0 = time.time()
            n_f = 0
            for j in sorted(faith_ids):
                rid = ids[j]
                x = imgs.batch(np.array([rid]))[:, :1].contiguous()
                brain = lab[j] >= 2
                with torch.no_grad():
                    t = int(net(x).argmax(1))
                xb = torch.where(lab[j] > 0, blur(x)[0, 0], torch.zeros_like(x[0, 0]))[None, None]
                nb = int(brain.sum())
                if rid not in rand_order:
                    rand_order[rid] = torch.as_tensor(np.random.default_rng(SEED + int(rid)).permutation(nb),
                                                      device=dev)
                base = {m: prob_curve(net, x[0], t, rand_order[rid], brain, m, xb[0]) for m in ["deletion", "insertion"]}
                for method in methods_for(name):
                    mp = maps[(kind, method)][j].to(dev).float()
                    order = torch.argsort(mp[brain], descending=True)
                    d = prob_curve(net, x[0], t, order, brain, "deletion", xb[0])
                    s = prob_curve(net, x[0], t, order, brain, "insertion", xb[0])
                    faith.append({"model": name, "kind": kind, "method": method, "row": int(rid),
                                  "subject": rows.loc[rid, "subject"],
                                  "deletion_auc": d, "deletion_random_auc": base["deletion"],
                                  "deletion_faithfulness": base["deletion"] - d,
                                  "insertion_auc": s, "insertion_random_auc": base["insertion"],
                                  "insertion_faithfulness": s - base["insertion"]})
                n_f += 1
            torch.cuda.synchronize(dev)
            timing.append({"model": name, "kind": kind, "method": "faithfulness (all methods + random)",
                           "ms_per_image": 1000 * (time.time() - t0) / max(n_f, 1)})
        for net in nets.values():
            net.cpu()
        torch.cuda.empty_cache()

    if args.smoke:
        print(pd.DataFrame(timing).to_string())
        print(pd.DataFrame(checks).to_string())
        return
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(recs).to_csv(OUT / "measures.csv", index=False, float_format="%.6g")
    pd.DataFrame(stab).to_csv(OUT / "stability.csv", index=False, float_format="%.5g")
    pd.DataFrame(faith).to_csv(OUT / "faithfulness.csv", index=False, float_format="%.5g")
    pd.DataFrame(bg).to_csv(OUT / "background_ablation.csv", index=False, float_format="%.5g")
    pd.DataFrame(timing).to_csv(OUT / "timing.csv", index=False, float_format="%.2f")
    pd.DataFrame(checks).to_csv(OUT / "checks.csv", index=False, float_format="%.6g")
    rows[["subject", "slice", "label"]].assign(row=ids).to_csv(OUT / "images.csv", index=False)
    print("written", OUT)


if __name__ == "__main__":
    main()
