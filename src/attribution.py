"""Exploratory attribution analysis for Paper 1 (not in the pre-registered plan).

Question: do models trained on an image-level (leaked) split rely more on
non-brain tissue at the edge of the head (scalp, skull) than models trained
on subject-grouped splits?

Models: runs/attribution/<protocol>/<model>/model.pt (repeat 0, fold 0,
age >= 60, frozen learning rates; trained by runs/attribution/launch.sh).

Images: slices that are held out by BOTH models of a pair: images of the
grouped test subjects that are also in the leaked test fold (Moderate
excluded), up to PER_SUBJECT per subject, drawn with a fixed seed.

Attribution: SmoothGrad (Smilkov et al. 2017) of the predicted-class logit,
|gradient| averaged over N_NOISE noisy copies (sigma = 15% of the input
range), on the single-channel input. Maps are normalised to sum to 1.

Regions (rim share = rim attribution / attribution inside the head):
head = non-zero pixels of the preprocessed slice; rim = head minus
the head eroded by RIM_PX pixels (about 1 cm at 224 px: scalp and skull);
interior = the eroded head; background = outside the head.

Reference points:
  - area: the rim's share of head pixels (what a uniform map would give);
  - random: the same architecture with randomly initialised weights
    (parameter-randomisation sanity check, Adebayo et al. 2018), and the
    Spearman correlation between trained and random maps.

Usage: python src/attribution.py [--gpu 0]
Writes reports/models/attribution/{shares.csv,summary.csv,summary.md} and
papers/01-architecture-comparison/figures/fig_attribution.pdf
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision
from scipy.stats import spearmanr

from data import GPUImages, load_index, open_cache, split
from subjects import ROOT
from train import build_model

RUNS = ROOT / "runs" / "attribution"
OUT = ROOT / "reports" / "models" / "attribution"
FIG = ROOT / "papers" / "01-architecture-comparison" / "figures"
MODELS = ["densenet121", "efficientnet_b0", "resnet18", "vit_b_16"]
NAMES = {"densenet121": "DenseNet121", "efficientnet_b0": "EfficientNet-B0",
         "resnet18": "ResNet18", "vit_b_16": "ViT-B/16"}
COLOR = dict(zip(MODELS, ["#2a78d6", "#eda100", "#008300", "#e87ba4"]))
MARK = dict(zip(MODELS, ["o", "s", "^", "D"]))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEED, PER_SUBJECT, N_NOISE, SIGMA, RIM_PX, N_BOOT = 20261104, 12, 16, 0.15, 12, 2000


def random_model(name):
    torch.manual_seed(SEED)
    m = {"resnet18": torchvision.models.resnet18, "densenet121": torchvision.models.densenet121,
         "efficientnet_b0": torchvision.models.efficientnet_b0, "vit_b_16": torchvision.models.vit_b_16}[name](
        weights=None, num_classes=3)
    if name == "vit_b_16":  # torchvision zero-initialises the ViT head, which gives zero gradients
        torch.nn.init.normal_(m.heads.head.weight, std=0.02)
    return m


def smoothgrad(model, x1, gen):
    """x1: (B,1,H,W) normalised slices. Returns (B,H,W) maps summing to 1."""
    model.eval()
    with torch.no_grad():
        target = model(x1.expand(-1, 3, -1, -1)).argmax(1)
    rng = (x1.amax((1, 2, 3)) - x1.amin((1, 2, 3))).view(-1, 1, 1, 1)
    acc = torch.zeros_like(x1)
    for _ in range(N_NOISE):
        noise = torch.randn(x1.shape, device=x1.device, generator=gen) * SIGMA * rng
        xn = (x1 + noise).requires_grad_(True)
        out = model(xn.expand(-1, 3, -1, -1))
        out.gather(1, target[:, None]).sum().backward()
        acc += xn.grad.abs()
    m = acc[:, 0]
    return m / m.sum((1, 2), keepdim=True).clamp_min(1e-12)


def regions(x1):
    head = (x1[:, 0] != 0).float()
    eroded = 1 - F.max_pool2d(1 - head[:, None], 2 * RIM_PX + 1, stride=1, padding=RIM_PX)[:, 0]
    rim = head * (1 - eroded)
    return head, rim, eroded


def pick_images(idx):
    _, _, gtest = split(idx, "grouped", "age60", 0, 0, seed=20261102)
    _, _, ltest = split(idx, "leaked", "age60", 0, 0, seed=20261102)
    both = gtest.loc[gtest.index.intersection(ltest.index)]
    both = both[both["label"] != "MOD"]
    rng = np.random.default_rng(SEED)
    rows = [rng.choice(g.index.to_numpy(), min(PER_SUBJECT, len(g)), replace=False)
            for _, g in both.groupby("subject")]
    return both.loc[np.sort(np.concatenate(rows))]


def boot_diff(df, a, b, col):
    """Paired bootstrap over subjects of mean(col | protocol a) - mean(col | protocol b)."""
    per = df.groupby(["subject", "protocol"])[col].mean().unstack()
    d = (per[a] - per[b]).to_numpy()
    rng = np.random.default_rng(SEED)
    bs = [rng.choice(d, len(d)).mean() for _ in range(N_BOOT)]
    return d.mean(), *np.percentile(bs, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--smoke", action="store_true", help="few images, no outputs written")
    ap.add_argument("--figure-only", action="store_true", help="redraw the figure from saved outputs")
    args = ap.parse_args()
    if args.figure_only:
        return figure()
    dev = torch.device(f"cuda:{args.gpu}")
    OUT.mkdir(parents=True, exist_ok=True)

    idx, meta = load_index()
    rows = pick_images(idx)
    if args.smoke:
        rows = rows.iloc[:64]
    imgs = GPUImages(open_cache(meta), [rows], dev)
    ids = rows.index.to_numpy()
    print(f"{len(ids)} images from {rows['subject'].nunique()} subjects")

    recs, examples = [], {}
    ex_id = ids[np.argmin(np.abs(rows["slice"].to_numpy() - 130))]  # one example slice near index 130
    for name in args.models:
        nets = {"random": random_model(name)}
        for proto in ["grouped", "leaked"]:
            m = build_model(name)
            m.load_state_dict(torch.load(RUNS / proto / name / "model.pt", map_location="cpu"))
            nets[proto] = m
        maps_of = {}
        for kind, net in nets.items():
            net = net.to(dev).float()
            gen = torch.Generator(device=dev).manual_seed(SEED)
            out = []
            for i in range(0, len(ids), args.batch):
                x1 = imgs.batch(ids[i:i + args.batch])[:, :1].contiguous()
                mp = smoothgrad(net, x1, gen)
                head, rim, inner = regions(x1)
                for j, rid in enumerate(ids[i:i + args.batch]):
                    out.append(mp[j].cpu())
                    recs.append({"model": name, "protocol": kind, "row": rid,
                                 "subject": rows.loc[rid, "subject"], "label": rows.loc[rid, "label"],
                                 "rim_share": float((mp[j] * rim[j]).sum() / (mp[j] * head[j]).sum()),
                                 "background_share": float((mp[j] * (1 - head[j])).sum()),
                                 "rim_area": float(rim[j].sum() / head[j].sum())})
            maps_of[kind] = torch.stack(out)
            net.cpu()
            torch.cuda.empty_cache()
        # parameter-randomisation sanity check: rank correlation, 56x56 maps
        small = {k: F.avg_pool2d(v[:, None], 4)[:, 0].flatten(1).numpy() for k, v in maps_of.items()}
        for proto in ["grouped", "leaked"]:
            rho = [spearmanr(small[proto][j], small["random"][j]).statistic for j in range(len(ids))]
            for r, v in zip([x for x in recs if x["model"] == name and x["protocol"] == proto], rho):
                r["rho_vs_random"] = v
        k = int(np.where(ids == ex_id)[0][0])
        examples[name] = {p: maps_of[p][k].numpy() for p in ["grouped", "leaked"]}
        print(name, "done", flush=True)

    df = pd.DataFrame(recs)
    if args.smoke:
        print(df.groupby(["model", "protocol"])[["rim_share", "background_share", "rim_area", "rho_vs_random"]].mean())
        return
    df.to_csv(OUT / "shares.csv", index=False, float_format="%.5f")

    summ = []
    for name in MODELS:
        d = df[df.model == name]
        row = {"model": name, "rim_area": d["rim_area"].mean()}
        for p in ["random", "grouped", "leaked"]:
            row[f"rim_{p}"] = d.loc[d.protocol == p, "rim_share"].mean()
            row[f"bg_{p}"] = d.loc[d.protocol == p, "background_share"].mean()
        for p in ["grouped", "leaked"]:
            row[f"rho_{p}"] = np.nanmean(d.loc[d.protocol == p, "rho_vs_random"])
            row[f"rho_nan_{p}"] = int(d.loc[d.protocol == p, "rho_vs_random"].isna().sum())
        diff, lo, hi = boot_diff(d[d.protocol != "random"], "leaked", "grouped", "rim_share")
        row.update({"rim_leaked_minus_grouped": diff, "ci_lo": lo, "ci_hi": hi})
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "summary.csv", index=False, float_format="%.4f")
    with (OUT / "summary.md").open("w") as f:
        f.write(f"Exploratory. {len(ids)} held-out slices, {rows['subject'].nunique()} subjects "
                f"(age >= 60, repeat 0 fold 0). Rim = outer {RIM_PX} px of the head.\n\n")
        t = summ.round(3).astype(str)
        f.write("| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns) + "\n")
        for _, r in t.iterrows():
            f.write("| " + " | ".join(str(v) for v in r) + " |\n")
    print(summ.round(3).to_string())

    x_ex = imgs.batch(np.array([ex_id]))[0, 0].cpu().numpy()
    np.savez_compressed(OUT / "examples.npz", x=x_ex, row=ex_id,
                        **{f"{n}__{p}": examples[n][p] for n in examples for p in examples[n]})
    figure()


def figure():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "savefig.bbox": "tight", "savefig.dpi": 300})
    ex = np.load(OUT / "examples.npz")
    summ = pd.read_csv(OUT / "summary.csv").set_index("model")
    x = ex["x"]
    head = x != 0
    fig = plt.figure(figsize=(7.0, 3.3))
    gs = fig.add_gridspec(2, 6, width_ratios=[1, 1, 1, 1, 1.6, 2.2], wspace=0.16, hspace=0.08)
    for j, name in enumerate(MODELS):
        for i, p in enumerate(["grouped", "leaked"]):
            ax = fig.add_subplot(gs[i, j])
            mp = ex[f"{name}__{p}"] * head
            mp = mp / mp[head].max()
            ax.imshow(np.zeros_like(x), cmap="gray", vmin=0, vmax=1)
            ax.imshow(np.ma.masked_where(~head, mp), cmap="magma", vmin=0, vmax=np.quantile(mp[head], 0.995))
            ax.contour(head, levels=[0.5], colors=["#bdbcb8"], linewidths=0.4)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(NAMES[name], fontsize=6.5, color=INK)
            if j == 0:
                ax.set_ylabel({"grouped": "Subject-grouped", "leaked": "Image-level"}[p], fontsize=7.5, color=INK)
    ax = fig.add_subplot(gs[:, 5])
    for k, name in enumerate(MODELS):
        r = summ.loc[name]
        y = len(MODELS) - 1 - k
        ax.plot([r.rim_grouped, r.rim_leaked], [y, y], color=COLOR[name], lw=1, alpha=0.6)
        ax.scatter([r.rim_grouped], [y], marker=MARK[name], s=34, color=COLOR[name], zorder=3)
        ax.scatter([r.rim_leaked], [y], marker=MARK[name], s=34, facecolors="white", edgecolors=COLOR[name],
                   linewidths=1.3, zorder=3)
        ax.scatter([r.rim_random], [y], marker="|", s=70, color=INK2, zorder=3)
    area = summ["rim_area"].mean()
    ax.axvline(area, color=INK2, ls="--", lw=0.8)
    ax.text(area + 0.003, -0.55, "rim share of head area", fontsize=6.5, color=INK2, ha="left", va="bottom")
    ax.set_yticks(range(len(MODELS)), [NAMES[m] for m in MODELS[::-1]])
    ax.set_ylim(-0.7, len(MODELS) - 0.4)
    ax.set_xlim(0.25, 0.43)
    ax.set_xlabel("Share of in-head attribution\non the outer 12 px (scalp, skull)")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    h = [plt.Line2D([], [], ls="", marker="o", color=INK2), plt.Line2D([], [], ls="", marker="o", mfc="white", mec=INK2),
         plt.Line2D([], [], ls="", marker="|", color=INK2, ms=9)]
    ax.legend(h, ["subject-grouped", "image-level", "random weights"], loc="lower center",
              bbox_to_anchor=(0.45, 1.0), ncol=3, fontsize=6.5, handletextpad=0.2, columnspacing=0.8)
    fig.savefig(FIG / "fig_attribution.pdf")
    fig.savefig(OUT / "fig_attribution_preview.png", dpi=110)
    plt.close(fig)

if __name__ == "__main__":
    main()
