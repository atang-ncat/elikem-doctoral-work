"""Zero-shot LLaVA-Med v1.5 (Mistral-7B) on every cached slice (Paper 3, design.md §4.2).

The official checkpoint (microsoft/llava-med-v1.5-mistral-7b, revision
91bb16c) holds the CLIP ViT-L/14-336 vision tower, the 2-layer GELU projector
and the Mistral-7B language model. They are loaded here into plain
transformers modules (CLIPVisionModel, a Sequential projector,
MistralForCausalLM) with strict key matching, and wired as in LLaVA:
vision features = penultimate-layer patch tokens (576 x 1024), projected to
the language model width and inserted in place of <image>. Tokenisation uses
the checkpoint's SentencePiece model directly, as LLaVA's
tokenizer_image_token does (BOS on the first text chunk only).

Image: cache slice (uint8, 224 px, square) / 255, 3 channels, bicubic
resize to 336, CLIP normalisation.

Prompt (fixed in the design):
  [INST] <image>\\nThis is an axial T1-weighted MRI slice of the brain of an
  older adult. Which best describes this person? {options} Answer with the
  letter only. [/INST]
Options in three cyclic orders; the score of a class in one order is the
log-probability of its letter as the first answer token (the letter with or
without a leading word-boundary marker, summed); the slice score is the mean
over the three orders. The share of first-token probability on the six letter
tokens is recorded (format adherence).

Usage:
  python src/zeroshot_llavamed.py check   --device cuda:0   (free-text sanity answers)
  python src/zeroshot_llavamed.py score   --shard i --nshards 4 --device cuda:i
  python src/zeroshot_llavamed.py merge   -> runs/paper3/ZL/<cohort>/llavamed/r<k>.csv
  python src/zeroshot_llavamed.py age --shard i --nshards 4 --device cuda:i
  python src/zeroshot_llavamed.py agemerge -> runs/paper3/ZA/llavamed/subjects.csv
    (post hoc A1, design.md §9.1: young adult vs older adult, both option
    orders, every slice of the full-cohort subjects aged < 40 or >= 60)
"""

import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd
import sentencepiece as spm
import torch
import torch.nn.functional as F
from safetensors import safe_open
from scipy.special import softmax
from transformers import CLIPVisionConfig, CLIPVisionModel, MistralConfig, MistralForCausalLM

from data import load_index, open_cache
from probes import CLASSES, OUT
from subjects import load_subjects

HUB = "/scratch2/atang/hf_cache/hub"
CKPT = f"{HUB}/models--microsoft--llava-med-v1.5-mistral-7b/snapshots/91bb16c122001ddc9cf1fd36ce1dae09448943a2"
CLIP336 = f"{HUB}/models--openai--clip-vit-large-patch14-336/snapshots/ce19dc912ca5cd21c8a653c79e251e808ccabcd1"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
PARTS = OUT / "ZL" / "parts"
CHUNK = 2000

NAMES = {"ND": "cognitively normal", "VMD": "very mild dementia", "MD": "mild dementia"}
ORDERS = [["ND", "VMD", "MD"], ["VMD", "MD", "ND"], ["MD", "ND", "VMD"]]
LETTERS = ["A", "B", "C"]
QUESTION = ("This is an axial T1-weighted MRI slice of the brain of an older adult. "
            "Which best describes this person? {options} Answer with the letter only.")


AGE_QUESTION = ("This is an axial T1-weighted MRI slice of the brain of an adult. "
                "Which best describes this person? {options} Answer with the letter only.")
AGE_NAMES = {"young": "young adult", "older": "older adult"}
AGE_ORDERS = [["young", "older"], ["older", "young"]]
AGE_PARTS = OUT / "ZA" / "llavamed" / "parts"


def options(order, names=None):
    names = names or NAMES
    return " ".join(f"{l}. {names[c]}" for l, c in zip(LETTERS, order))



class LlavaMed(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        cfg = json.load(open(f"{CKPT}/config.json"))
        assert cfg["mm_vision_select_layer"] == -2 and cfg["mm_vision_select_feature"] == "patch"
        assert cfg["mm_projector_type"] == "mlp2x_gelu"
        sd = {}
        idx = json.load(open(f"{CKPT}/model.safetensors.index.json"))["weight_map"]
        for shard in sorted(set(idx.values())):
            with safe_open(f"{CKPT}/{shard}", framework="pt", device="cpu") as f:
                for k in f.keys():
                    sd[k] = f.get_tensor(k)
        vis = {k.removeprefix("model.vision_tower.vision_tower."): v for k, v in sd.items()
               if k.startswith("model.vision_tower.")}
        proj = {k.removeprefix("model.mm_projector."): v for k, v in sd.items() if k.startswith("model.mm_projector.")}
        lm = {k: v for k, v in sd.items() if not k.startswith(("model.vision_tower.", "model.mm_projector."))}

        self.vision = CLIPVisionModel(CLIPVisionConfig.from_pretrained(CLIP336))
        if not any(k.startswith("vision_model.") for k in self.vision.state_dict()):
            vis = {k.removeprefix("vision_model."): v for k, v in vis.items()}
        missing, unexpected = self.vision.load_state_dict(vis, strict=False)
        assert not unexpected and all("position_ids" in m for m in missing), (missing, unexpected)
        self.proj = torch.nn.Sequential(torch.nn.Linear(cfg["mm_hidden_size"], cfg["hidden_size"]),
                                        torch.nn.GELU(),
                                        torch.nn.Linear(cfg["hidden_size"], cfg["hidden_size"]))
        self.proj.load_state_dict(proj, strict=True)
        mcfg = MistralConfig(
            vocab_size=cfg["vocab_size"], hidden_size=cfg["hidden_size"],
            intermediate_size=cfg["intermediate_size"], num_hidden_layers=cfg["num_hidden_layers"],
            num_attention_heads=cfg["num_attention_heads"], num_key_value_heads=cfg["num_key_value_heads"],
            max_position_embeddings=cfg["max_position_embeddings"], rms_norm_eps=cfg["rms_norm_eps"],
            rope_theta=cfg["rope_theta"], sliding_window=cfg["sliding_window"],
            tie_word_embeddings=cfg["tie_word_embeddings"], bos_token_id=1, eos_token_id=2)
        with torch.device("meta"):
            self.lm = MistralForCausalLM(mcfg)
        missing, unexpected = self.lm.load_state_dict(lm, strict=False, assign=True)
        assert not unexpected and not [m for m in missing if "rotary" not in m], (missing, unexpected)
        self.lm.model.rotary_emb = type(self.lm.model.rotary_emb)(config=mcfg)  # buffers off meta
        self.weights_sha256 = hashlib.sha256(
            open(f"{CKPT}/model.safetensors.index.json", "rb").read()).hexdigest()
        self.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        self.device = device
        self.sp = spm.SentencePieceProcessor(model_file=f"{CKPT}/tokenizer.model")
        self.letter_ids = [[self.sp.piece_to_id("▁" + l), self.sp.piece_to_id(l)] for l in LETTERS]

    def image_tokens(self, u8):
        x = torch.as_tensor(u8, device=self.device).float().div(255).unsqueeze(1).expand(-1, 3, -1, -1)
        x = F.interpolate(x, size=336, mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        m = torch.tensor(CLIP_MEAN, device=self.device).view(1, 3, 1, 1)
        s = torch.tensor(CLIP_STD, device=self.device).view(1, 3, 1, 1)
        h = self.vision((x - m) / s, output_hidden_states=True).hidden_states[-2][:, 1:]
        return self.proj(h.to(torch.bfloat16))

    def prompt_ids(self, text):
        """Token ids before and after <image> (LLaVA tokenizer_image_token convention)."""
        a, b = f"[INST] <image>\n{text} [/INST]".split("<image>")
        return [self.sp.bos_id()] + self.sp.encode(a), self.sp.encode(b)

    def embed_batch(self, img_tok, prompts):
        """img_tok: (B, 576, H) for B sequences; prompts: B (before, after) id lists. Left-padded."""
        emb = self.lm.model.embed_tokens
        seqs = [torch.cat([emb(torch.tensor(a, device=self.device)), t, emb(torch.tensor(b, device=self.device))])
                for t, (a, b) in zip(img_tok, prompts)]
        L = max(len(s) for s in seqs)
        x = torch.zeros(len(seqs), L, seqs[0].shape[1], dtype=seqs[0].dtype, device=self.device)
        mask = torch.zeros(len(seqs), L, dtype=torch.long, device=self.device)
        for i, s in enumerate(seqs):
            x[i, L - len(s):], mask[i, L - len(s):] = s, 1
        pos = (mask.cumsum(1) - 1).clamp_min(0)
        return x, mask, pos

    @torch.no_grad()
    def first_token_logprobs(self, u8):
        """(n images) -> scores (n, 3 classes) and letter mass (n, 3 orders)."""
        img = self.image_tokens(u8)
        n = len(u8)
        prompts = [self.prompt_ids(QUESTION.format(options=options(o))) for o in ORDERS]
        x, mask, pos = self.embed_batch(img.repeat_interleave(3, 0), prompts * n)
        h = self.lm.model(inputs_embeds=x, attention_mask=mask, position_ids=pos).last_hidden_state[:, -1]
        lp = torch.log_softmax(self.lm.lm_head(h).float(), -1).view(n, 3, -1)
        scores = torch.zeros(n, 3, device=self.device)
        mass = torch.zeros(n, 3, device=self.device)
        for oi, order in enumerate(ORDERS):
            for li, cls in enumerate(order):
                l = torch.logsumexp(lp[:, oi, self.letter_ids[li]], -1)
                scores[:, CLASSES.index(cls)] += l / len(ORDERS)
                mass[:, oi] += l.exp()
        return scores.cpu().numpy(), mass.cpu().numpy()

    @torch.no_grad()
    def age_logprobs(self, u8):
        """(n images) -> scores (n, 2: young, older) and letter mass (n, 2 orders)."""
        img = self.image_tokens(u8)
        n = len(u8)
        prompts = [self.prompt_ids(AGE_QUESTION.format(options=options(o, AGE_NAMES))) for o in AGE_ORDERS]
        x, mask, pos = self.embed_batch(img.repeat_interleave(2, 0), prompts * n)
        h = self.lm.model(inputs_embeds=x, attention_mask=mask, position_ids=pos).last_hidden_state[:, -1]
        lp = torch.log_softmax(self.lm.lm_head(h).float(), -1).view(n, 2, -1)
        scores = torch.zeros(n, 2, device=self.device)
        mass = torch.zeros(n, 2, device=self.device)
        for oi, order in enumerate(AGE_ORDERS):
            for li, cls in enumerate(order):
                l = torch.logsumexp(lp[:, oi, self.letter_ids[li]], -1)
                scores[:, ["young", "older"].index(cls)] += l / len(AGE_ORDERS)
                mass[:, oi] += l.exp()
        return scores.cpu().numpy(), mass.cpu().numpy()

    @torch.no_grad()
    def generate(self, u8, text, max_new_tokens=60):
        img = self.image_tokens(u8[None])
        x, mask, pos = self.embed_batch(img, [self.prompt_ids(text)])
        out = self.lm.generate(inputs_embeds=x, attention_mask=mask, max_new_tokens=max_new_tokens,
                               do_sample=False, pad_token_id=0)
        return self.sp.decode(out[0].tolist())


def age_rows(idx):
    """Inventory rows of the A1 subjects: full cohort, age < 40 or >= 60 (sorted)."""
    subj = load_subjects().set_index("subject")
    keep = subj.index[(subj["Age"] < 40) | (subj["Age"] >= 60)]
    return np.flatnonzero(idx["subject"].isin(keep).to_numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "score", "merge", "age", "agemerge"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8, help="images per forward (x3 sequences)")
    args = ap.parse_args()
    idx, meta = load_index()

    if args.mode == "agemerge":
        parts = [np.load(f) for f in sorted(AGE_PARTS.glob("chunk*.npz"))]
        rows = np.concatenate([p["rows"] for p in parts])
        assert np.array_equal(np.sort(rows), age_rows(idx)), "age shards incomplete"
        o = np.argsort(rows)
        scores = np.concatenate([p["scores"] for p in parts])[o]
        mass = np.concatenate([p["mass"] for p in parts])[o]
        df = pd.DataFrame(scores, columns=["young", "older"])
        df["subject"] = idx["subject"].to_numpy()[np.sort(rows)]
        mean = df.groupby("subject")[["young", "older"]].mean()
        subj = load_subjects().set_index("subject")
        out = OUT / "ZA" / "llavamed"
        res = pd.DataFrame({"p_older": softmax(mean.to_numpy(), axis=1)[:, 1]}, index=mean.index)
        res.join(subj[["Age", "label"]]).rename_axis("subject").to_csv(out / "subjects.csv", float_format="%.6f",
                                                                        lineterminator="\n")
        m = mass.mean(1)
        (out / "info.json").write_text(json.dumps({
            "cond": "ZA", "encoder": "llavamed", "question": AGE_QUESTION,
            "orders": [options(o, AGE_NAMES) for o in AGE_ORDERS], "n_slices": int(len(rows)),
            "slice_pred_share_older": float((scores[:, 1] > scores[:, 0]).mean()),
            "letter_mass_quartiles": np.quantile(m, [0.25, 0.5, 0.75]).tolist(),
            "share_slices_letter_mass_below_0.5": float((m < 0.5).mean())}, indent=1) + "\n")
        print(f"ZA/llavamed: {len(res)} subjects, letter mass median {np.median(m):.3f}")
        return

    if args.mode == "merge":
        parts = [np.load(f) for f in sorted(PARTS.glob("chunk*.npz"))]
        rows = np.concatenate([p["rows"] for p in parts])
        assert np.array_equal(np.sort(rows), np.arange(len(idx))), "shards incomplete"
        scores = np.concatenate([p["scores"] for p in parts])[np.argsort(rows)]
        mass = np.concatenate([p["mass"] for p in parts])[np.argsort(rows)]
        df = pd.DataFrame(scores, columns=CLASSES)
        df["subject"] = idx["subject"].to_numpy()
        mean = df.groupby("subject")[CLASSES].mean()
        prob = pd.DataFrame(softmax(mean.to_numpy(), axis=1), index=mean.index, columns=CLASSES)
        keep = idx["label"].isin(CLASSES).to_numpy()
        slice_acc = float((scores[keep].argmax(1) == idx.loc[keep, "label"].map(
            {c: i for i, c in enumerate(CLASSES)}).to_numpy()).mean())
        share = np.bincount(scores.argmax(1), minlength=3) / len(scores)
        subj = load_subjects().set_index("subject")
        for cohort in ["age60", "full"]:
            s = subj.index[subj["age60"]] if cohort == "age60" else subj.index
            out = OUT / "ZL" / cohort / "llavamed"
            out.mkdir(parents=True, exist_ok=True)
            for r in range(5):
                prob.reindex(s).rename_axis("subject").to_csv(out / f"r{r}.csv", float_format="%.6f",
                                                              lineterminator="\n")
            (out / "info.json").write_text(json.dumps({
                "cond": "ZL", "cohort": cohort, "encoder": "llavamed", "checkpoint": CKPT.split("/hub/")[1],
                "question": QUESTION, "orders": [options(o) for o in ORDERS],
                "slice_acc_all": slice_acc, "slice_pred_share": dict(zip(CLASSES, share.round(4).tolist())),
                "letter_mass_median": float(np.median(mass)),
                "share_slices_letter_mass_below_0.5": float((mass.mean(1) < 0.5).mean())}, indent=1) + "\n")
        print(f"ZL: slice acc {slice_acc:.3f}; predicted share {dict(zip(CLASSES, share.round(3)))}; "
              f"letter mass median {np.median(mass):.3f}")
        return

    model = LlavaMed(args.device)
    cache = open_cache(meta)
    if args.mode == "check":
        # Label-free sanity answers on three slices (one per class folder is not needed: any slice).
        for i in [0, len(idx) // 2, len(idx) - 1]:
            u8 = np.asarray(cache[i])
            for q in ["What imaging modality is shown in this image?",
                      "Which plane is this image acquired in: axial, coronal or sagittal?",
                      "Describe this image."]:
                print(f"[{i}] {q}\n  -> {model.generate(u8, q)!r}")
        s, m = model.first_token_logprobs(np.asarray(cache[:4]))
        print("scores", s.round(2), "\nletter mass", m.round(3))
        return

    # Chunks of CHUNK consecutive rows, assigned round-robin to shards; each
    # chunk is saved on completion, and finished chunks are skipped on restart.
    if args.mode == "age":
        rows_all = age_rows(idx)
        AGE_PARTS.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for c in range(0, len(rows_all), CHUNK):
            if (c // CHUNK) % args.nshards != args.shard:
                continue
            f = AGE_PARTS / f"chunk{c // CHUNK:03d}.npz"
            if f.exists():
                continue
            rows = rows_all[c:c + CHUNK]
            scores, mass = [], []
            for j in range(0, len(rows), args.batch):
                s, m = model.age_logprobs(np.stack([np.asarray(cache[i]) for i in rows[j:j + args.batch]]))
                scores.append(s)
                mass.append(m)
            np.savez(f.with_suffix(".tmp.npz"), rows=rows, scores=np.concatenate(scores), mass=np.concatenate(mass))
            f.with_suffix(".tmp.npz").rename(f)
            print(f"age shard {args.shard}: chunk {c // CHUNK} done, {time.time() - t0:.0f}s", flush=True)
        print(f"age shard {args.shard} done in {time.time() - t0:.0f}s")
        return
    PARTS.mkdir(parents=True, exist_ok=True)
    chunks = [c for c in range(0, len(idx), CHUNK) if (c // CHUNK) % args.nshards == args.shard]
    t0 = time.time()
    for c in chunks:
        f = PARTS / f"chunk{c // CHUNK:03d}.npz"
        if f.exists():
            continue
        rows = np.arange(c, min(c + CHUNK, len(idx)))
        scores, mass = [], []
        for j in range(0, len(rows), args.batch):
            s, m = model.first_token_logprobs(np.asarray(cache[rows[j]:rows[j] + args.batch][:len(rows) - j]))
            scores.append(s)
            mass.append(m)
        np.savez(f.with_suffix(".tmp.npz"), rows=rows, scores=np.concatenate(scores), mass=np.concatenate(mass))
        f.with_suffix(".tmp.npz").rename(f)
        print(f"shard {args.shard}: chunk {c // CHUNK} done, {time.time() - t0:.0f}s", flush=True)
    print(f"shard {args.shard} done in {time.time() - t0:.0f}s")

if __name__ == "__main__":
    main()
