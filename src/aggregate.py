"""Turn runs/ into report tables.

--grid   runs/grid/<cohort>/<model>/<lr>/r0_f*/metrics.json -> pick the LR with
         the best mean *inner-validation* macro-F1 (never test metrics).
         Writes reports/lr_grid.csv and reports/lr_choice.json.

default  runs/<protocol>/<cohort>/<model>/r<repeat>_f<fold>/. For each repeat
         with all 5 folds finished, the test-image logits of the 5 folds are
         pooled and averaged per subject (mean logits; this also handles the
         leaked protocol, where a subject's images are spread over folds).
         Metrics per repeat, mean ± SD over repeats, 95% bootstrap CI over
         subjects (each resample scored on every repeat and averaged), as in
         src/baselines.py. Writes reports/models/{metrics.csv, summary.md}.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from data import LABELS, load_index
from metrics import CLASSES_2, CLASSES_3, binary_from_3class, ece, metrics
from subjects import ROOT

RUNS = Path(os.environ.get("ELIKEM_RUNS", ROOT / "runs"))
REPORTS = Path(os.environ.get("ELIKEM_REPORTS", ROOT / "reports"))
BASELINES = ROOT / "reports" / "baselines" / "metrics.csv"  # always the committed baselines
SEED = 20261102
N_BOOT = 2000


def grid():
    rows = []
    for mpath in sorted((RUNS / "grid").glob("*/*/*/r0_f*/metrics.json")):
        fold_dir = mpath.parent
        lr_dir, model_dir, cohort_dir = fold_dir.parent, fold_dir.parent.parent, fold_dir.parent.parent.parent
        m = json.loads(mpath.read_text())
        rows.append({"cohort": cohort_dir.name, "model": model_dir.name,
                     "lr": float(lr_dir.name[2:]), "fold": fold_dir.name,
                     "val_macro_f1": m["best_val_macro_f1"], "epochs": m["epochs_run"],
                     "seconds": m["train_seconds"]})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no grid runs found")
    summ = (df.groupby(["cohort", "model", "lr"])
              .agg(val_macro_f1=("val_macro_f1", "mean"), sd=("val_macro_f1", "std"),
                   n_folds=("fold", "count"), mean_epochs=("epochs", "mean"),
                   mean_seconds=("seconds", "mean"))
              .reset_index())
    complete = summ[summ["n_folds"] == 5]
    choice = {}
    for (c, m), g in complete.groupby(["cohort", "model"]):
        choice.setdefault(c, {})[m] = float(g.loc[g["val_macro_f1"].idxmax(), "lr"])
    REPORTS.mkdir(exist_ok=True)
    summ.to_csv(REPORTS / "lr_grid.csv", index=False, float_format="%.4f", lineterminator="\n")
    (REPORTS / "lr_choice.json").write_text(json.dumps(choice, indent=2) + "\n")
    print(summ.to_string(index=False))
    print(json.dumps(choice, indent=2))
    incomplete = summ[summ["n_folds"] < 5]
    if len(incomplete):
        print(f"WARNING: {len(incomplete)} model/cohort/lr cells have < 5 folds; not used")


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def pooled_repeat(run_dirs, idx):
    rows, logits = [], []
    for d in run_dirs:
        z = np.load(d / "image_logits.npz")
        rows.append(z["rows"])
        logits.append(z["logits"].astype(np.float32))
    rows, logits = np.concatenate(rows), np.concatenate(logits)
    df = pd.DataFrame(logits, columns=CLASSES_3)
    df["subject"] = idx.loc[rows, "subject"].to_numpy()
    df["label"] = idx.loc[rows, "label"].to_numpy()
    img_keep = df["label"].isin(LABELS)
    img_acc = float((df.loc[img_keep, CLASSES_3].to_numpy().argmax(1)
                     == df.loc[img_keep, "label"].map(LABELS)).mean())
    mean_logits = df.groupby("subject")[CLASSES_3].mean()
    probs = pd.DataFrame(softmax(mean_logits.to_numpy()), index=mean_logits.index, columns=CLASSES_3)
    return probs, img_acc


def summarise(probs_by_repeat, label_of):
    subjects = probs_by_repeat[0].index
    for p in probs_by_repeat[1:]:
        assert p.index.equals(subjects), "repeats cover different subjects"
    lab = label_of.reindex(subjects)
    keep3 = lab.isin(LABELS).to_numpy()
    y3 = lab[keep3].map(LABELS).to_numpy()
    y2 = (lab != "ND").to_numpy(int)
    p3s = [p[CLASSES_3].to_numpy()[keep3] for p in probs_by_repeat]
    p2s = [binary_from_3class(p[CLASSES_3].to_numpy()) for p in probs_by_repeat]

    def score(i3, i2):
        out = {}
        reps = []
        for p3, p2 in zip(p3s, p2s):
            m = {f"3class_{k}": v for k, v in metrics(y3[i3], p3[i3], CLASSES_3).items()}
            m["3class_ece"] = ece(y3[i3], p3[i3])
            m.update({f"binary_{k}": v for k, v in metrics(y2[i2], p2[i2], CLASSES_2).items()})
            reps.append(m)
        return pd.DataFrame(reps)

    per_rep = score(np.arange(len(y3)), np.arange(len(y2)))
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        boot.append(score(rng.integers(0, len(y3), len(y3)), rng.integers(0, len(y2), len(y2))).mean())
    boot = pd.DataFrame(boot)
    return per_rep, boot, int(keep3.sum()), len(y2)


def main_report():
    idx, meta = load_index()
    label_of = idx.groupby("subject")["label"].first()
    rows, status = [], []
    for model_dir in sorted(RUNS.glob("*/*/*")):
        protocol, cohort, model = model_dir.parts[-3:]
        if protocol == "grid" or not model_dir.is_dir():
            continue
        probs, img_accs = [], []
        for r in range(5):
            dirs = [model_dir / f"r{r}_f{f}" for f in range(5)]
            if all((d / "metrics.json").exists() for d in dirs):
                p, a = pooled_repeat(dirs, idx)
                probs.append(p)
                img_accs.append(a)
        status.append({"protocol": protocol, "cohort": cohort, "model": model,
                       "complete_repeats": len(probs)})
        if not probs:
            continue
        per_rep, boot, n3, n2 = summarise(probs, label_of)
        per_rep["image_accuracy"] = img_accs
        for k in per_rep.columns:
            rows.append({"protocol": protocol, "cohort": cohort, "model": model, "metric": k,
                         "mean": per_rep[k].mean(),
                         "sd": per_rep[k].std(ddof=1) if len(per_rep) > 1 else np.nan,
                         "ci_lo": boot[k].quantile(0.025) if k in boot else np.nan,
                         "ci_hi": boot[k].quantile(0.975) if k in boot else np.nan,
                         "repeats": len(per_rep), "n_3class": n3, "n_binary": n2})
    out = REPORTS / "models"
    out.mkdir(parents=True, exist_ok=True)
    st = pd.DataFrame(status)
    print(st.to_string(index=False) if len(st) else "no runs")
    if not rows:
        return
    res = pd.DataFrame(rows)
    res.to_csv(out / "metrics.csv", index=False, float_format="%.4f", lineterminator="\n")

    base = pd.read_csv(BASELINES)
    base = base[base["model"] == "lr_age_vol"]
    bkey = {("3class", "balanced_acc"): "3class_balanced_acc", ("3class", "recall_VMD"): "3class_recall_VMD",
            ("binary", "auc"): "binary_auc", ("binary", "balanced_acc"): "binary_balanced_acc"}
    cols = ["image_accuracy", "3class_balanced_acc", "3class_recall_VMD", "3class_ece",
            "binary_auc", "binary_balanced_acc"]

    def cell(s, k):
        if k not in s.index:
            return ""
        r = s.loc[k]
        sd = "" if pd.isna(r["sd"]) else f" ± {r['sd']:.3f}"
        ci = "" if pd.isna(r["ci_lo"]) else f" [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]"
        return f"{r['mean']:.3f}{sd}{ci}"

    lines = ["# Image models", "",
             "Subject-level, mean logits over all test slices. Cells: mean ± SD over "
             "repeats [95% bootstrap CI over subjects]. Baseline row: age + nWBV + eTIV "
             "logistic regression on the same folds (`reports/baselines/`).", ""]
    for cohort in ["age60", "full"]:
        sub = res[res["cohort"] == cohort]
        if sub.empty:
            continue
        lines += [f"## {cohort} cohort", "", "| protocol | model | repeats | " + " | ".join(cols) + " |",
                  "|---|---|---|" + "---|" * len(cols)]
        b = base[base["cohort"] == cohort]
        brow = []
        for k in cols:
            hit = [(t, m) for (t, m), v in bkey.items() if v == k]
            if hit:
                t, m = hit[0]
                r = b[(b["task"] == t) & (b["metric"] == m)].iloc[0]
                brow.append(f"{r['mean']:.3f} ± {r['sd']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]")
            else:
                brow.append("")
        lines.append("| baseline | lr_age_vol | 5 | " + " | ".join(brow) + " |")
        for (p, m), g in sub.groupby(["protocol", "model"]):
            s = g.set_index("metric")
            lines.append(f"| {p} | {m} | {int(g['repeats'].iloc[0])} | "
                         + " | ".join(cell(s, k) for k in cols) + " |")
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true")
    args = ap.parse_args()
    grid() if args.grid else main_report()


if __name__ == "__main__":
    main()
