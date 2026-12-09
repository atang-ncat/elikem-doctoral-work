"""Post hoc (review of Paper 1, 2026-12): intervals that account for the
dependence between repeated cross-validation folds.

The paper's intervals are subject-level bootstraps of repeat-mean metrics:
they treat the trained models as fixed and describe uncertainty from which
subjects were sampled. Training randomness and the partition appear only in
the SD over repeats. As a complement, this script computes the corrected
repeated k-fold t interval (Nadeau and Bengio, 2003; Bouckaert and Frank,
2004) for the same comparisons:

    d_j  = metric difference on outer test fold j (J = 5 repeats x 5 folds)
    var  = (1/J + n_test/n_train) * s^2(d_j)
    CI   = mean(d_j) +- t_{J-1, 0.975} * sqrt(var)

The n_test/n_train term inflates the naive variance for the overlap of the
training sets between folds and repeats. Metrics are computed per fold, so
the point estimate (mean over folds) can differ slightly from the paper's
pooled repeat-mean metric.

Comparisons: each grouped image model minus lr_age_vol (H2), and every pair
of grouped image models, in both cohorts.

Usage: python src/cv_stats.py -> reports/models/review/cv_corrected.{csv,md}
"""

import itertools

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

import baselines as B
from aggregate import REPORTS
from data import LABELS, load_index
from metrics import CLASSES_2, CLASSES_3, binary_from_3class, metrics
from paired import MODELS, baseline_per_repeat, model_per_repeat

OUT = REPORTS / "models" / "review"
METRICS = [("binary", "auc"), ("binary", "balanced_acc"),
           ("3class", "balanced_acc"), ("3class", "recall_VMD")]


def fold_metrics(probs, y, fold_of, task):
    """probs: list (repeat) of (n, k) arrays aligned with y; fold_of: list of fold arrays."""
    classes = CLASSES_3 if task == "3class" else CLASSES_2
    out = []
    for r, (p, fo) in enumerate(zip(probs, fold_of)):
        for f in range(5):
            m = fo == f
            out.append({"repeat": r, "fold": f, **metrics(y[m], p[m], classes)})
    return pd.DataFrame(out)


def corrected(d, ratio):
    d = np.asarray(d, float)
    J = len(d)
    se = np.sqrt((1 / J + ratio) * d.var(ddof=1))
    q = student_t.ppf(0.975, J - 1)
    naive = np.sqrt(d.var(ddof=1) / J)
    return d.mean(), d.mean() - q * se, d.mean() + q * se, d.mean() - q * naive, d.mean() + q * naive


def main():
    df = B.load_subjects()
    folds = pd.read_csv(B.FOLDS)
    idx, _ = load_index()
    label_of = idx.groupby("subject")["label"].first()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for cohort in ["age60", "full"]:
        base = {t: baseline_per_repeat(df, folds, t, cohort) for t in B.TASKS}
        subj = {t: base[t][0].index for t in B.TASKS}
        y = {"3class": label_of.reindex(subj["3class"]).map(LABELS).to_numpy(int),
             "binary": (label_of.reindex(subj["binary"]) != "ND").to_numpy(int)}
        fold_of = {t: [subj[t].map(fr.set_index("subject")["fold"]).to_numpy()
                       for _, fr in folds.groupby("repeat")] for t in B.TASKS}
        # Training/test size ratio for the correction, from the 3-class task.
        n_test = np.mean([np.mean([np.sum(fo == f) for f in range(5)]) for fo in fold_of["3class"]])
        ratio = n_test / (len(y["3class"]) - n_test)
        per_fold = {"lr_age_vol": {t: fold_metrics([b.to_numpy() for b in base[t]], y[t], fold_of[t], t)
                                   for t in B.TASKS}}
        for model in MODELS:
            reps = model_per_repeat(cohort, model, idx)
            p = {"3class": [r.reindex(subj["3class"])[CLASSES_3].to_numpy() for r in reps],
                 "binary": [binary_from_3class(r.reindex(subj["binary"])[CLASSES_3].to_numpy())
                            for r in reps]}
            per_fold[model] = {t: fold_metrics(p[t], y[t], fold_of[t], t) for t in B.TASKS}
        pairs = [(m, "lr_age_vol") for m in MODELS] + list(itertools.combinations(MODELS, 2))
        for a, b in pairs:
            for task, met in METRICS:
                d = per_fold[a][task][met] - per_fold[b][task][met]
                mean, lo, hi, nlo, nhi = corrected(d.dropna(), ratio)
                rows.append({"cohort": cohort, "a": a, "b": b, "task": task, "metric": met,
                             "mean_fold_diff": mean, "corrected_lo": lo, "corrected_hi": hi,
                             "naive_lo": nlo, "naive_hi": nhi, "J": int(d.notna().sum()),
                             "test_train_ratio": ratio})
        print(f"{cohort} done", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "cv_corrected.csv", index=False, float_format="%.4f", lineterminator="\n")
    lines = ["# Post hoc: corrected repeated-CV intervals (src/cv_stats.py)", "",
             "Mean over the 25 outer folds of the per-fold difference (a − b); 95% corrected "
             "repeated k-fold t interval (Nadeau–Bengio), and the naive t interval that ignores "
             "the overlap between folds, for comparison. * = corrected interval excludes zero.", ""]
    for cohort in ["age60", "full"]:
        sub = res[res["cohort"] == cohort]
        lines += [f"## {cohort} cohort (test/train ratio {sub['test_train_ratio'].iloc[0]:.3f})", "",
                  "| a − b | " + " | ".join(f"{t} {m}" for t, m in METRICS) + " |",
                  "|---|" + "---|" * len(METRICS)]
        for (a, b), g in sub.groupby(["a", "b"], sort=False):
            g = g.set_index(["task", "metric"])
            cells = []
            for k in METRICS:
                r = g.loc[k]
                star = "*" if r["corrected_lo"] > 0 or r["corrected_hi"] < 0 else ""
                cells.append(f"{r['mean_fold_diff']:+.3f} [{r['corrected_lo']:+.3f}, "
                             f"{r['corrected_hi']:+.3f}]{star}")
            lines.append(f"| {a} − {b} | " + " | ".join(cells) + " |")
        lines.append("")
    (OUT / "cv_corrected.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
