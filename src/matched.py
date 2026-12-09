"""Post hoc control requested in review (Paper 1, 2026-12): how much of the
leaked-minus-grouped gap (C1, Table 6) is due to the outer split and how much
to the different training recipe of the two protocols.

leaked_matched runs (src/launch.py --stage matched) use the leaked image-level
outer split (the same test images as the leaked runs) with the grouped
recipe: subject-balanced sampling, images per epoch capped at the matching
grouped run's, subject-level inner validation. ResNet18 and ViT-B/16, age60.

Reported, with secondary.py's scoring (slice logits pooled over the 5 folds of
a repeat, mean per subject; repeat-mean metric, 95% paired subject-level
bootstrap CI):
  metric per protocol (mean ± SD over repeats)
  leaked − grouped           (as in Table 6)
  leaked_matched − grouped   (the split alone)
  leaked − leaked_matched    (the recipe)
Also per run (one fold's model, no pooling across folds), and the share of
test subjects that also had training images.

Usage: python src/matched.py -> reports/models/review/matched.{csv,md}
"""

import json

import numpy as np
import pandas as pd

from aggregate import N_BOOT, REPORTS, RUNS
from data import LABELS, load_index
from secondary import PRIMARY, Scorer, fmt, load_repeats, paired

MODELS = ["resnet18", "vit_b_16"]
COHORT = "age60"
PROTOCOLS = ["leaked", "leaked_matched", "grouped"]
OUT = REPORTS / "models" / "review"


def main():
    idx, _ = load_index()
    label_of = idx.groupby("subject")["label"].first()
    OUT.mkdir(parents=True, exist_ok=True)
    keys = [f"{t}_{m}" for t, m in PRIMARY]
    md = ["# Post hoc: leaked split with the grouped training recipe (src/matched.py)", "",
          f"Cohort {COHORT}. Subject-level metrics from slice logits pooled over the 5 folds of "
          "each repeat (as in Table 6). Differences: repeat-mean metric, 95% paired subject-level "
          f"bootstrap CI ({N_BOOT} resamples); * = CI excludes zero.", ""]
    rows = []
    for m in MODELS:
        data = {p: load_repeats(p, COHORT, m, idx) for p in PROTOCOLS}
        subjects = data["grouped"][0]["probs"].index
        for p in PROTOCOLS:
            assert data[p][0]["probs"].index.equals(subjects), p
        sc = Scorer(subjects, label_of)
        md += [f"## {m}", "", "| protocol | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
        for p in PROTOCOLS:
            per_rep = pd.DataFrame([sc.score(sc.arrays([r]), np.arange(len(sc.y3)), np.arange(len(sc.y2)))
                                    for r in data[p]])
            md.append(f"| {p} | " + " | ".join(f"{per_rep[k].mean():.3f} ± {per_rep[k].std():.3f}"
                                               for k in keys) + " |")
            rows += [{"model": m, "comparison": p, "metric": k, "value": per_rep[k].mean(),
                      "sd": per_rep[k].std()} for k in keys]
        md += ["", "| difference | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
        for a, b in [("leaked", "grouped"), ("leaked_matched", "grouped"), ("leaked", "leaked_matched")]:
            d = paired(sc, data[a], data[b], keys)
            md.append(f"| {a} − {b} | " + " | ".join(fmt(d[k]) for k in keys) + " |")
            rows += [{"model": m, "comparison": f"{a} - {b}", "metric": k, "value": v[0],
                      "ci_lo": v[1], "ci_hi": v[2]} for k, v in d.items()]
        share = {}
        for k in keys:
            g = [r for r in rows if r["model"] == m and r["metric"] == k]
            full = next(r["value"] for r in g if r["comparison"] == "leaked - grouped")
            split = next(r["value"] for r in g if r["comparison"] == "leaked_matched - grouped")
            share[k] = split / full if full else np.nan
        md += ["", "Share of the Table 6 gap that remains with the recipe matched: "
               + ", ".join(f"{k} {v:.0%}" for k, v in share.items()) + ".", ""]

        # Per run: one fold's model, no pooling across folds.
        per_run = []
        for p in PROTOCOLS:
            for r in range(5):
                for f in range(5):
                    d = RUNS / p / COHORT / m / f"r{r}_f{f}"
                    met, cfg = json.loads((d / "metrics.json").read_text()), json.loads((d / "config.json").read_text())
                    per_run.append({"protocol": p, "bal_acc": met["3class_balanced_acc"],
                                    "auc": met["binary_auc"], "epochs": met["epochs_run"],
                                    "test_in_train": cfg["test_subjects_also_in_train"] / cfg["n_test_subjects"],
                                    "train_seconds": met["train_seconds"]})
        pr = pd.DataFrame(per_run).groupby("protocol").agg(
            bal_acc=("bal_acc", "mean"), bal_acc_min=("bal_acc", "min"), bal_acc_max=("bal_acc", "max"),
            auc=("auc", "mean"), epochs=("epochs", "median"), test_in_train=("test_in_train", "mean"),
            minutes=("train_seconds", lambda s: s.median() / 60)).reindex(PROTOCOLS)
        md += ["Per run (one fold's model, 25 runs per protocol): mean 3-class balanced accuracy "
               "(min–max), mean binary AUC, median epochs, share of test subjects with training "
               "images, median training minutes.", "",
               "| protocol | 3class balanced_acc | binary auc | epochs | test subjects in train | minutes |",
               "|---|---|---|---|---|---|"]
        for p, r in pr.iterrows():
            md.append(f"| {p} | {r.bal_acc:.3f} ({r.bal_acc_min:.3f}–{r.bal_acc_max:.3f}) | {r.auc:.3f} | "
                      f"{r.epochs:.0f} | {r.test_in_train:.0%} | {r.minutes:.1f} |")
            rows.append({"model": m, "comparison": f"per_run {p}", "metric": "3class_balanced_acc",
                         "value": r.bal_acc})
        md.append("")
        print(f"{m} done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "matched.csv", index=False, float_format="%.4f", lineterminator="\n")
    (OUT / "matched.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
