"""Frozen image embeddings for Paper 3 (papers/03-vision-language/design.md, §2).

Every cached slice (data/processed/cache_224, Paper 1 preprocessing: head crop,
background 0, padded square, 224 px, uint8) is scaled to [0, 1], replicated to
three channels and normalised with the encoder's own statistics. No labels are
read, so this may run before the design is frozen.

Encoders (all frozen, eval mode, bf16 autocast):
  resnet18    torchvision ImageNet IMAGENET1K_V1, global-average-pooled (512)
  vit_b_16    torchvision ImageNet IMAGENET1K_V1, CLS token after the encoder (768)
  clip        open_clip ViT-B-16 'openai', projected image embedding (512)
  biomedclip  open_clip hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224,
              projected image embedding (512)
  dinov2      transformers facebook/dinov2-base, pooled (layer-normed CLS) token (768)

The two CLIP embeddings are stored before L2 normalisation; zero-shot scoring
normalises them itself.

Usage: python src/features.py --encoder clip [--batch 256] [--device cuda:0] [--limit N]
Writes data/features/<encoder>.npy (float16, rows aligned with
data/inventory/images.csv) and data/features/<encoder>.json (provenance).
"""

import argparse
import hashlib
import json
import platform
import time

import numpy as np
import torch

from data import load_index, open_cache
from subjects import ROOT

OUT = ROOT / "data" / "features"
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
BIOMEDCLIP_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


def build(name):
    """Return (module, forward(x) -> (B, D) tensor, (mean, std), source description)."""
    if name in ("resnet18", "vit_b_16"):
        import torchvision
        m = getattr(torchvision.models, name)(weights="IMAGENET1K_V1")
        if name == "resnet18":
            m.fc = torch.nn.Identity()
        else:
            m.heads = torch.nn.Identity()
        return m, m, IMAGENET, f"torchvision.models.{name}(weights='IMAGENET1K_V1')"
    if name in ("clip", "biomedclip"):
        import open_clip
        model_id, tag = ("ViT-B-16", "openai") if name == "clip" else (BIOMEDCLIP_ID, None)
        m, _, pre = open_clip.create_model_and_transforms(model_id, pretrained=tag)
        norm = next(t for t in pre.transforms if t.__class__.__name__ == "Normalize")
        stats = (tuple(norm.mean), tuple(norm.std))
        src = f"open_clip.create_model_and_transforms({model_id!r}, pretrained={tag!r})"
        return m, m.encode_image, stats, src
    if name == "dinov2":
        from transformers import AutoModel
        m = AutoModel.from_pretrained("facebook/dinov2-base")
        rev = getattr(m.config, "_commit_hash", None)
        return m, (lambda x: m(pixel_values=x).pooler_output), IMAGENET, \
            f"transformers AutoModel 'facebook/dinov2-base' (commit {rev})"
    raise ValueError(name)


def params_sha256(model):
    """Hash of every parameter and buffer, in state-dict order (weights provenance)."""
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True, choices=["resnet18", "vit_b_16", "clip", "biomedclip", "dinov2"])
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None, help="first N images only (smoke test; not saved as final)")
    args = ap.parse_args()

    idx, meta = load_index()
    assert (idx["present"] == 1).all(), "cache incomplete"
    cache = open_cache(meta)
    n = len(idx) if args.limit is None else args.limit

    model, fwd, (mean, std), source = build(args.encoder)
    model.eval().requires_grad_(False).to(args.device)
    wsha = params_sha256(model)
    mean = torch.tensor(mean, device=args.device).view(1, 3, 1, 1)
    std = torch.tensor(std, device=args.device).view(1, 3, 1, 1)

    feats, t0 = None, time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, n, args.batch):
            x = torch.from_numpy(np.asarray(cache[i:min(i + args.batch, n)])).to(args.device)
            x = (x.float() / 255.0).unsqueeze(1).expand(-1, 3, -1, -1)
            z = fwd((x - mean) / std).float().cpu().numpy()
            if feats is None:
                feats = np.empty((n, z.shape[1]), np.float16)
            feats[i:i + len(z)] = z
            if (i // args.batch) % 50 == 0:
                print(f"{args.encoder}: {i + len(z)}/{n}  {time.time() - t0:.0f}s", flush=True)

    # Label-free sanity checks (design §7).
    f32 = feats.astype(np.float32)
    n_nan = int((~np.isfinite(f32)).sum())
    n_const = int((f32.std(0) < 1e-6).sum())
    assert n_nan == 0, f"{n_nan} non-finite values (float16 overflow?)"

    OUT.mkdir(parents=True, exist_ok=True)
    stem = args.encoder if args.limit is None else f"{args.encoder}_smoke"
    np.save(OUT / f"{stem}.npy", feats)
    import open_clip, transformers, torchvision
    info = {
        "encoder": args.encoder, "source": source, "weights_params_sha256": wsha,
        "n_images": n, "dim": int(feats.shape[1]), "dtype": "float16",
        "input": "cache_224 uint8 / 255, 1 channel replicated to 3, encoder normalisation",
        "normalisation": {"mean": mean.flatten().tolist(), "std": std.flatten().tolist()},
        "rows_aligned_with": "data/inventory/images.csv",
        "inventory_sha256": meta["inventory_sha256"],
        "features_sha256": hashlib.sha256((OUT / f"{stem}.npy").read_bytes()).hexdigest(),
        "constant_dims": n_const, "seconds": round(time.time() - t0, 1),
        "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__,
                     "open_clip": open_clip.__version__, "transformers": transformers.__version__,
                     "python": platform.python_version()},
        "gpu": torch.cuda.get_device_name(args.device),
    }
    (OUT / f"{stem}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({k: info[k] for k in ("encoder", "n_images", "dim", "constant_dims", "seconds")}))


if __name__ == "__main__":
    main()
