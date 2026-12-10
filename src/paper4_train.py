"""Paper 4: the two training conditions src/train.py does not cover.

  --condition artefact   P: grouped protocol, age >= 60, plus a planted
                         label-correlated mark (analysis_plan.md, section 2).
                         A 10 x 10 px square at rows/columns 6-15 of the 224 px
                         input (outside the head in every cached image), +2.5 in
                         normalised units, added after augmentation to training
                         and inner-validation images with probability 0.90 for
                         CDR >= 0.5 and 0.05 for CDR 0 (inner-validation marks
                         drawn once, fixed seed). Test images are scored clean
                         and with the mark on all of them. --p-case, --p-control
                         and --select (checkpoint on marked or clean inner
                         validation) were added after the first pilot.
  --condition age        A: regressor of chronological age, one output
                         (standardised with training-subject mean and SD),
                         smooth L1 loss, trained and early-stopped on the
                         non-demented subjects of the full cohort only (grouped
                         folds; subjects keep their fold). Inner-validation
                         criterion: subject-level mean absolute error. Test
                         predictions are saved for every test subject; the error
                         is reported in years on the non-demented ones.

Everything else is Paper 1's grouped recipe (src/train.py): ImageNet weights,
AdamW, one-cycle schedule, subject-balanced epochs, augmentation, bf16
autocast, early stopping (patience 5, at most 30 epochs), learning rate from
reports/lr_choice.json (age: the full-cohort rate). Weights are always saved.

Usage: python src/paper4_train.py --condition artefact --model resnet18 --repeat 0 --fold 0 --gpu 0
Writes runs/paper4/<condition>/<cohort>/<model>/r<repeat>_f<fold>/
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from data import LABELS, GPUImages, load_index, open_cache, split, subject_balanced_epoch
from subjects import ROOT
from train import MODELS, aggregate, build_model, git_commit, predict, score

MARK_ROWS = MARK_COLS = slice(6, 16)
MARK_VALUE, P_MARK_CASE, P_MARK_CONTROL = 2.5, 0.90, 0.05


def add_mark(x, on):
    """x: (B, 3, H, W) normalised batch; on: (B,) bool. Returns a new tensor."""
    x = x[:, :1].clone()
    x[on, :, MARK_ROWS, MARK_COLS] += MARK_VALUE
    return x.expand(-1, 3, -1, -1)


def mark_draw(labels, gen_np, p_case=P_MARK_CASE, p_control=P_MARK_CONTROL):
    p = np.where(np.asarray(labels) == "ND", p_control, p_case)
    return gen_np.random(len(p)) < p


@torch.no_grad()
def predict_marked(model, imgs, rows, on, bs=512):
    model.eval()
    out, ids = [], rows.index.to_numpy()
    for i in range(0, len(ids), bs):
        x = add_mark(imgs.batch(ids[i:i + bs]), torch.as_tensor(on[i:i + bs], device=imgs.device))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(x).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=["artefact", "age"], required=True)
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--repeat", type=int, required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--per-subject", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261102)
    ap.add_argument("--out", default=None)
    ap.add_argument("--p-case", type=float, default=P_MARK_CASE, help="artefact: mark probability, CDR >= 0.5")
    ap.add_argument("--p-control", type=float, default=P_MARK_CONTROL, help="artefact: mark probability, CDR 0")
    ap.add_argument("--select", choices=["marked", "clean"], default="marked",
                    help="artefact: checkpoint chosen on inner-validation images marked as in training "
                         "(default, first pilot) or on the same images clean (added 2026-12-10: with "
                         "marked validation the first pilot stopped at epoch 0 or 1)")
    args = ap.parse_args()

    cohort = "age60" if args.condition == "artefact" else "full"
    lr = json.loads((ROOT / "reports" / "lr_choice.json").read_text())[cohort][args.model]
    idx, meta = load_index()
    if meta["present"] < meta["n"]:
        raise SystemExit("image cache incomplete")
    out = (ROOT / "runs" / "paper4" / args.condition / cohort / args.model / f"r{args.repeat}_f{args.fold}"
           if args.out is None else ROOT / args.out)
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed + args.repeat * 100 + args.fold)
    rng = np.random.default_rng(args.seed + args.repeat * 100 + args.fold)
    device = torch.device(f"cuda:{args.gpu}")
    gen = torch.Generator(device=device).manual_seed(args.seed + args.fold)

    train, val, test = split(idx, "grouped", cohort, args.repeat, args.fold, seed=args.seed)
    label_of = idx.groupby("subject")["label"].first()

    if args.condition == "age":
        age = pd.read_csv(ROOT / "data" / "oasis_cross-sectional.csv")
        age = age[age["ID"].str.endswith("_MR1")].assign(subject=lambda d: d["ID"].str[:9]).set_index("subject")["Age"]
        train, val = train[train["label"] == "ND"], val[val["label"] == "ND"]
        mu, sd = float(age.reindex(train["subject"].unique()).mean()), float(age.reindex(train["subject"].unique()).std())
        y_all = torch.as_tensor(((idx["subject"].map(age) - mu) / sd).to_numpy(np.float32), device=device)
        model = build_model(args.model, n_classes=1)
        loss_fn = nn.SmoothL1Loss()
    else:
        mu = sd = None
        subj_counts = train.groupby("subject")["label"].first().value_counts()
        w = torch.tensor([subj_counts.sum() / (3 * subj_counts[c]) for c in LABELS], dtype=torch.float32,
                         device=device)
        y_all = torch.as_tensor(idx["label"].map(LABELS).fillna(-1).to_numpy(int), device=device)
        model = build_model(args.model)
        loss_fn = nn.CrossEntropyLoss(weight=w)
        mark_rng = np.random.default_rng(args.seed + 7 + args.repeat * 100 + args.fold)
        val_on = mark_draw(val["label"], mark_rng, args.p_case, args.p_control)
        mark_of = pd.Series(np.where(idx["label"] == "ND", args.p_control, args.p_case), index=idx.index)

    imgs = GPUImages(open_cache(meta), [train, val, test], device)
    model = model.to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.wd)

    config = {**vars(args), "cohort": cohort, "lr": lr, "git_commit": git_commit(),
              "inventory_sha256": meta["inventory_sha256"],
              "n_train_images": len(train), "n_val_images": len(val), "n_test_images": len(test),
              "n_train_subjects": train["subject"].nunique(), "n_val_subjects": val["subject"].nunique(),
              "n_test_subjects": test["subject"].nunique(),
              "test_subjects_also_in_train": int(len(set(test["subject"]) & set(train["subject"])))}
    if args.condition == "age":
        config.update({"age_mean_train": mu, "age_sd_train": sd})
    else:
        config.update({"mark_rows": [6, 15], "mark_cols": [6, 15], "mark_value": MARK_VALUE,
                       "p_mark_case": args.p_case, "p_mark_control": args.p_control,
                       "val_marked_share": float(val_on.mean())})
    (out / "config.json").write_text(json.dumps(config, indent=2))
    log = (out / "log.jsonl").open("w")

    def val_score():
        if args.condition == "age":
            z = predict(model, imgs, val)
            pred = pd.Series(np.asarray(z)[:, 0] * sd + mu, index=val.index).groupby(val["subject"]).mean()
            return -float((pred - age.reindex(pred.index)).abs().mean())  # higher is better
        on = val_on if args.select == "marked" else np.zeros(len(val), bool)
        logits = predict_marked(model, imgs, val, on)
        return score(aggregate(val, logits), label_of)["3class_macro_f1"]

    best, best_state, bad, sched = -np.inf, None, 0, None
    t0 = time.time()
    for ep in range(args.epochs):
        order = subject_balanced_epoch(train, args.per_subject, rng)
        if sched is None:
            steps = len(order) // args.batch
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps * args.epochs,
                                                        pct_start=0.1)
        model.train()
        tl = 0.0
        for i in range(steps):
            ids = order[i * args.batch:(i + 1) * args.batch]
            x = imgs.batch(ids, augment=True, gen=gen)
            if args.condition == "artefact":
                on = torch.as_tensor(rng.random(len(ids)) < mark_of.loc[ids].to_numpy(), device=device)
                x = add_mark(x, on)
            x = x.contiguous(memory_format=torch.channels_last)
            y = y_all[torch.as_tensor(ids, device=device)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(x).float()
                loss = loss_fn(o[:, 0], y) if args.condition == "age" else loss_fn(o, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item()
        v = val_score()
        rec = {"epoch": ep, "train_loss": tl / steps, "val_score": v, "sec": round(time.time() - t0, 1)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, flush=True)
        if v > best:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break

    model.load_state_dict(best_state)
    torch.save(best_state, out / "model.pt")
    res = {"best_val_score": best, "epochs_run": ep + 1, "train_seconds": round(time.time() - t0, 1)}
    if args.condition == "age":
        z = predict(model, imgs, test)
        img_pred = np.asarray(z)[:, 0] * sd + mu
        pred = pd.Series(img_pred, index=test.index).groupby(test["subject"]).mean()
        df = pd.DataFrame({"pred_age": pred, "age": age.reindex(pred.index), "label": label_of.reindex(pred.index)})
        nd = df[df["label"] == "ND"]
        res.update({"mae_years_nd": float((nd["pred_age"] - nd["age"]).abs().mean()),
                    "r_nd": float(np.corrcoef(nd["pred_age"], nd["age"])[0, 1]), "n_nd_test": len(nd)})
        df.to_csv(out / "subject_preds.csv", float_format="%.3f")
        np.savez_compressed(out / "image_preds.npz", rows=test.index.to_numpy(), pred=img_pred.astype(np.float32))
    else:
        keep = test["label"].isin(LABELS).to_numpy()
        clean = predict(model, imgs, test)
        marked = predict_marked(model, imgs, test, np.ones(len(test), bool))
        for name, lg in [("clean", clean), ("marked", marked)]:
            r = score(aggregate(test, lg), label_of)
            res.update({f"{name}_{k}": r[k] for k in ["3class_balanced_acc", "binary_balanced_acc", "binary_auc"]})
            nd = (test["label"] == "ND").to_numpy()
            res[f"{name}_nd_images_called_case"] = float((lg[nd].argmax(1) != LABELS["ND"]).mean())
            res[f"{name}_image_accuracy"] = float((lg[keep].argmax(1) == test.loc[keep, "label"].map(LABELS)).mean())
        np.savez_compressed(out / "image_logits.npz", rows=test.index.to_numpy(),
                            clean=clean.astype(np.float16), marked=marked.astype(np.float16))
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, default=float))


if __name__ == "__main__":
    main()
