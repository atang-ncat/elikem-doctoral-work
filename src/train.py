"""Train and evaluate one image model on one outer fold.

Example:
  python src/train.py --model resnet18 --protocol grouped --cohort age60 \
      --repeat 0 --fold 0 --gpu 0

The model is a 3-class classifier (ND / VMD / MD). The binary CDR 0 vs
>= 0.5 score is P(VMD) + P(MD). Slice logits are averaged per subject
(primary rule, fixed in advance); majority vote is saved as a sensitivity
check. Early stopping uses subject-level macro-F1 on the inner validation set.

Writes runs/<protocol>/<cohort>/<model>/r<repeat>_f<fold>/:
  config.json, log.jsonl, metrics.json, subject_probs.csv, image_logits.npz
  (+ model.pt with --save-weights)
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision

from data import (LABELS, GPUImages, image_epoch, load_index, open_cache, split,
                  subject_balanced_epoch)
from metrics import CLASSES_2, CLASSES_3, binary_from_3class, ece, metrics
from subjects import ROOT

MODELS = {
    "resnet18": lambda: torchvision.models.resnet18(weights="IMAGENET1K_V1"),
    "densenet121": lambda: torchvision.models.densenet121(weights="IMAGENET1K_V1"),
    "efficientnet_b0": lambda: torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1"),
    "vit_b_16": lambda: torchvision.models.vit_b_16(weights="IMAGENET1K_V1"),
}


def build_model(name, n_classes=3):
    m = MODELS[name]()
    if name == "resnet18":
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif name == "densenet121":
        m.classifier = nn.Linear(m.classifier.in_features, n_classes)
    elif name == "efficientnet_b0":
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    elif name == "vit_b_16":
        m.heads.head = nn.Linear(m.heads.head.in_features, n_classes)
    return m


@torch.no_grad()
def predict(model, imgs, rows, bs=512):
    model.eval()
    out = []
    ids = rows.index.to_numpy()
    for i in range(0, len(ids), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(imgs.batch(ids[i:i + bs])).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 3), np.float32)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def aggregate(rows, logits):
    """Per subject: mean logits -> probs (primary) and majority vote."""
    df = pd.DataFrame(logits, columns=CLASSES_3, index=rows.index)
    df["subject"] = rows["subject"].to_numpy()
    mean_logits = df.groupby("subject")[CLASSES_3].mean()
    probs = pd.DataFrame(softmax(mean_logits.to_numpy()), index=mean_logits.index, columns=CLASSES_3)
    votes = df[CLASSES_3].to_numpy().argmax(1)
    vote = pd.Series(votes, index=df.index).groupby(df["subject"]).agg(
        lambda v: np.bincount(v, minlength=3).argmax())
    probs["vote"] = vote.reindex(probs.index)
    return probs


def score(probs, label_of):
    lab = label_of.reindex(probs.index)
    keep = lab.isin(LABELS)
    p3 = probs.loc[keep, CLASSES_3].to_numpy()
    y3 = lab[keep].map(LABELS).to_numpy()
    out = {f"3class_{k}": v for k, v in metrics(y3, p3, CLASSES_3).items()}
    out["3class_ece"] = ece(y3, p3)
    vote = np.eye(3)[probs.loc[keep, "vote"].to_numpy(int)]
    out["3class_vote_balanced_acc"] = metrics(y3, vote, CLASSES_3)["balanced_acc"]
    y2 = (lab != "ND").to_numpy(int)
    p2 = binary_from_3class(probs[CLASSES_3].to_numpy())
    out.update({f"binary_{k}": v for k, v in metrics(y2, p2, CLASSES_2).items()})
    out["n_subjects_scored"] = int(keep.sum())
    return out


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--protocol", choices=["grouped", "leaked", "leaked_matched"], required=True)
    ap.add_argument("--cohort", choices=["full", "age60"], required=True)
    ap.add_argument("--repeat", type=int, required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--per-subject", type=int, default=64,
                    help="images drawn per training subject per epoch (grouped)")
    ap.add_argument("--leaked-epoch-images", type=int, default=0,
                    help="cap images per epoch for the leaked and leaked_matched "
                         "protocols (0 = all)")
    ap.add_argument("--seed", type=int, default=20261102)
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="run even if the image cache is missing files (pilot only)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-weights", action="store_true",
                    help="also save the selected weights as model.pt (attribution analysis)")
    args = ap.parse_args()

    idx, meta = load_index()
    if meta["present"] < meta["n"] and not args.allow_incomplete:
        raise SystemExit(f"cache has {meta['present']}/{meta['n']} images; "
                         "rerun src/preprocess.py or pass --allow-incomplete for a pilot")
    out = Path(args.out or ROOT / "runs" / args.protocol / args.cohort / args.model
               / f"r{args.repeat}_f{args.fold}")
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed + args.repeat * 100 + args.fold)
    rng = np.random.default_rng(args.seed + args.repeat * 100 + args.fold)
    device = torch.device(f"cuda:{args.gpu}")
    gen = torch.Generator(device=device).manual_seed(args.seed + args.fold)

    train, val, test = split(idx, args.protocol, args.cohort, args.repeat, args.fold, seed=args.seed)
    imgs = GPUImages(open_cache(meta), [train, val, test], device)
    label_of = idx.groupby("subject")["label"].first()

    # Class weights from training-subject counts (Data decision 5).
    subj_counts = train.groupby("subject")["label"].first().value_counts()
    w = torch.tensor([subj_counts.sum() / (3 * subj_counts[c]) for c in LABELS],
                     dtype=torch.float32, device=device)
    y_of = torch.as_tensor(idx["label"].map(LABELS).fillna(-1).to_numpy(int), device=device)

    model = build_model(args.model).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = None
    loss_fn = nn.CrossEntropyLoss(weight=w)

    config = {**vars(args), "git_commit": git_commit(), "cache_present": meta["present"],
              "cache_n": meta["n"], "inventory_sha256": meta["inventory_sha256"],
              "n_train_images": len(train), "n_val_images": len(val), "n_test_images": len(test),
              "n_train_subjects": train["subject"].nunique(),
              "n_val_subjects": val["subject"].nunique(),
              "n_test_subjects": test["subject"].nunique(),
              "test_subjects_also_in_train": int(len(set(test["subject"]) & set(train["subject"]))),
              "class_weights": w.tolist()}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    log = (out / "log.jsonl").open("w")

    best, best_state, bad = -1.0, None, 0
    sched = None
    t0 = time.time()
    for ep in range(args.epochs):
        if args.protocol == "grouped":
            order = subject_balanced_epoch(train, args.per_subject, rng)
        elif args.protocol == "leaked_matched":
            # Post hoc control: the grouped sampling rule, capped so that each
            # epoch has as many updates as the matching grouped run.
            order = subject_balanced_epoch(train, args.per_subject, rng)
            if args.leaked_epoch_images:
                order = order[:args.leaked_epoch_images]
        else:
            order = image_epoch(train, rng)
            if args.leaked_epoch_images:
                order = order[:args.leaked_epoch_images]
        if sched is None:
            steps_per_epoch = len(order) // args.batch
            sched = torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=args.lr, total_steps=steps_per_epoch * args.epochs, pct_start=0.1)
        model.train()
        tl = 0.0
        for i in range(steps_per_epoch):
            ids = order[i * args.batch:(i + 1) * args.batch]
            x = imgs.batch(ids, augment=True, gen=gen).contiguous(memory_format=torch.channels_last)
            y = y_of[torch.as_tensor(ids, device=device)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_fn(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item()
        vprobs = aggregate(val, predict(model, imgs, val))
        vm = score(vprobs, label_of)
        rec = {"epoch": ep, "train_loss": tl / steps_per_epoch, "val_macro_f1": vm["3class_macro_f1"],
               "val_balanced_acc": vm["3class_balanced_acc"], "sec": round(time.time() - t0, 1)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, flush=True)
        if vm["3class_macro_f1"] > best:
            best, bad = vm["3class_macro_f1"], 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break

    model.load_state_dict(best_state)
    if args.save_weights:
        torch.save(best_state, out / "model.pt")
    logits = predict(model, imgs, test)
    probs = aggregate(test, logits)
    res = score(probs, label_of)
    res.update({"best_val_macro_f1": best, "epochs_run": ep + 1,
                "train_seconds": round(time.time() - t0, 1)})
    # Image-level accuracy on non-Moderate test images (what main.py reported).
    keep = test["label"].isin(LABELS).to_numpy()
    res["image_accuracy"] = float((logits[keep].argmax(1) == test.loc[keep, "label"].map(LABELS)).mean())
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    probs.insert(0, "label", label_of.reindex(probs.index))
    probs.to_csv(out / "subject_probs.csv", float_format="%.5f")
    np.savez_compressed(out / "image_logits.npz", rows=test.index.to_numpy(), logits=logits.astype(np.float16))
    print(json.dumps({k: res[k] for k in ["3class_balanced_acc", "3class_recall_VMD", "binary_auc",
                                          "image_accuracy", "epochs_run", "train_seconds"]}, default=float))


if __name__ == "__main__":
    main()
