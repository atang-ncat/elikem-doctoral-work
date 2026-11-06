"""Zero-shot CLIP and BiomedCLIP (Paper 3, design.md §4.1). No OASIS label is used.

Slice score for class c and template t: cosine(image, text(t, c)) x logit
scale, from the stored image embeddings (data/features/<encoder>.npy). The
class score is the mean over the three templates; slice scores are averaged
per subject and turned into probabilities by a softmax. The prompts are
fixed in the design and not tuned.

There is nothing to fit, so every CV repeat gets the same predictions; they
are written once per repeat so that the evaluation code treats Z like the
other conditions.

Usage: python src/zeroshot.py -> runs/paper3/Z/<cohort>/<encoder>/r<k>.csv
       python src/zeroshot.py --control age -> runs/paper3/ZA/<encoder>/subjects.csv
         (post hoc A1, design.md §9.1: same templates, c in {young adult, older
         adult}; P(older) per subject for every subject of the full cohort)
"""

import argparse

import json

import numpy as np
import open_clip
import pandas as pd
import torch
from scipy.special import softmax

from data import load_index
from features import BIOMEDCLIP_ID
from probes import CLASSES, OUT
from subjects import ROOT, load_subjects

FEATURES = ROOT / "data" / "features"
TEMPLATES = ["an axial brain MRI of a {c}",
             "a T1-weighted MRI slice of the brain of a {c}",
             "brain MRI showing {c}"]
CLASSNAMES = {"ND": "cognitively normal older adult",
              "VMD": "person with very mild dementia",
              "MD": "person with mild Alzheimer's dementia"}
MODELS = {"clip": ("ViT-B-16", "openai"), "biomedclip": (BIOMEDCLIP_ID, None)}


AGE_CLASSES = ["young", "older"]
AGE_NAMES = {"young": "young adult", "older": "older adult"}


def text_embeddings(enc, classes=CLASSES, names=CLASSNAMES):
    model_id, tag = MODELS[enc]
    model, _, _ = open_clip.create_model_and_transforms(model_id, pretrained=tag)
    tok = open_clip.get_tokenizer(model_id)
    model.eval()
    prompts = [t.format(c=names[k]) for k in classes for t in TEMPLATES]
    with torch.no_grad():
        txt = model.encode_text(tok(prompts)).float()
    txt = txt / txt.norm(dim=-1, keepdim=True)
    return txt.numpy().reshape(len(classes), len(TEMPLATES), -1), float(model.logit_scale.exp()), prompts


def age_control(idx, meta):
    subj = load_subjects().set_index("subject")
    for enc in MODELS:
        img = np.load(FEATURES / f"{enc}.npy").astype(np.float32)
        img /= np.linalg.norm(img, axis=1, keepdims=True)
        txt, scale, prompts = text_embeddings(enc, AGE_CLASSES, AGE_NAMES)
        logits = scale * np.einsum("nd,ctd->nct", img, txt).mean(2)
        mean = pd.DataFrame(logits, columns=AGE_CLASSES).groupby(idx["subject"].to_numpy()).mean()
        p = softmax(mean.to_numpy(), axis=1)[:, 1]
        out = OUT / "ZA" / enc
        out.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame({"p_older": p}, index=mean.index).join(subj[["Age", "label"]])
        df.rename_axis("subject").to_csv(out / "subjects.csv", float_format="%.6f", lineterminator="\n")
        (out / "info.json").write_text(json.dumps({"cond": "ZA", "encoder": enc, "prompts": prompts,
                                                   "logit_scale": scale}, indent=1) + "\n")
        print(f"ZA/{enc}: {len(df)} subjects")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", choices=["age"])
    args = ap.parse_args()
    idx, meta = load_index()
    if args.control == "age":
        return age_control(idx, meta)
    subj = load_subjects().set_index("subject")
    for enc in MODELS:
        info_f = json.loads((FEATURES / f"{enc}.json").read_text())
        assert info_f["inventory_sha256"] == meta["inventory_sha256"]
        img = np.load(FEATURES / f"{enc}.npy").astype(np.float32)
        img /= np.linalg.norm(img, axis=1, keepdims=True)
        txt, scale, prompts = text_embeddings(enc)
        # (n, class, template) -> mean over templates -> (n, class)
        logits = scale * np.einsum("nd,ctd->nct", img, txt).mean(2)
        df = pd.DataFrame(logits, columns=CLASSES)
        df["subject"] = idx["subject"].to_numpy()
        mean = df.groupby("subject")[CLASSES].mean()
        prob = pd.DataFrame(softmax(mean.to_numpy(), axis=1), index=mean.index, columns=CLASSES)
        keep = idx["label"].isin(CLASSES).to_numpy()
        slice_acc = float((logits[keep].argmax(1) == idx.loc[keep, "label"].map(
            {c: i for i, c in enumerate(CLASSES)}).to_numpy()).mean())
        pred_share = np.bincount(logits.argmax(1), minlength=3) / len(logits)
        for cohort in ["age60", "full"]:
            s = subj.index[subj["age60"]] if cohort == "age60" else subj.index
            out = OUT / "Z" / cohort / enc
            out.mkdir(parents=True, exist_ok=True)
            for r in range(5):
                prob.reindex(s).rename_axis("subject").to_csv(out / f"r{r}.csv", float_format="%.6f",
                                                              lineterminator="\n")
            (out / "info.json").write_text(json.dumps(
                {"cond": "Z", "cohort": cohort, "encoder": enc, "prompts": prompts, "logit_scale": scale,
                 "slice_acc_all": slice_acc,
                 "slice_pred_share": dict(zip(CLASSES, pred_share.round(4).tolist())),
                 "features_sha256": info_f["features_sha256"]}, indent=1) + "\n")
        print(f"Z/{enc}: slice acc {slice_acc:.3f}, predicted share {dict(zip(CLASSES, pred_share.round(3)))}")


if __name__ == "__main__":
    main()
