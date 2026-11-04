"""Paired comparison of grouped image models against the age + nWBV + eTIV
baseline (research plan, primary analysis and H2).

For each cohort and grouped image model: the difference (image model minus
baseline) of the repeat-mean metric, with a 95% subject-level paired
bootstrap CI. Each bootstrap resample draws one set of subjects, scores both
models on it for every repeat, averages over repeats, and takes the
difference, so the CI describes the reported difference.

The baseline is refitted per repeat on the committed folds with the code in
src/baselines.py; the saved baseline OOF files hold repeat-averaged
probabilities only. The refit is checked against reports/baselines/metrics.csv.

Usage: python src/paired.py   -> reports/models/paired_vs_baseline.{csv,md}
"""

import numpy as np
import pandas as pd

import baselines as B
from aggregate import BASELINES, N_BOOT, REPORTS, RUNS, SEED, pooled_repeat
from data import LABELS, load_index
from metrics import CLASSES_2, CLASSES_3, binary_from_3class, metrics

MODELS = ["densenet121", "efficientnet_b0", "resnet18", "vit_b_16"]
METRICS = [("binary", "auc"), ("binary", "balanced_acc"),
           ("3class", "balanced_acc"), ("3class", "recall_VMD")]


def baseline_per_repeat(df, folds, task, cohort):
    """Per-repeat out-of-fold probabilities of lr_age_vol, indexed by subject."""
    classes = B.TASKS[task]
    y_all = B.task_labels(df, task)
    in_cohort = df["age60"] if cohort == "age60" else pd.Series(True, index=df.index)
    scored = in_cohort & y_all.notna()
    X = df[B.MODELS["lr_age_vol"]].to_numpy(float)
    out = []
    for _, fr in folds.groupby("repeat"):
        fold_of = df["subject"].map(fr.set_index("subject")["fold"])
        prob = np.full((len(df), len(classes)), np.nan)
        for f in sorted(fold_of.unique()):
            tr = scored & (fold_of != f)
            te = scored & (fold_of == f)
            model = B.make_model("lr_age_vol").fit(X[tr], y_all[tr])
            order = [list(model.classes_).index(c) for c in classes]
            prob[te.to_numpy()] = model.predict_proba(X[te])[:, order]
        out.append(pd.DataFrame(prob[scored.to_numpy()], index=df.loc[scored, "subject"],
                                columns=classes))
    return out


def model_per_repeat(cohort, model, idx):
    reps = []
    for r in range(5):
        dirs = [RUNS / "grouped" / cohort / model / f"r{r}_f{f}" for f in range(5)]
        reps.append(pooled_repeat(dirs, idx)[0])
    return reps


def main():
    df = B.load_subjects()
    folds = pd.read_csv(B.FOLDS)
    idx, _ = load_index()
    label_of = idx.groupby("subject")["label"].first()
    committed = pd.read_csv(BASELINES)
    committed = committed[committed["model"] == "lr_age_vol"].set_index(["cohort", "task", "metric"])["mean"]
    rows = []
    for cohort in ["age60", "full"]:
        base = {t: baseline_per_repeat(df, folds, t, cohort) for t in B.TASKS}
        subj = {t: base[t][0].index for t in B.TASKS}
        y = {"3class": label_of.reindex(subj["3class"]).map(LABELS).to_numpy(int),
             "binary": (label_of.reindex(subj["binary"]) != "ND").to_numpy(int)}
        base_p = {t: [b.to_numpy() for b in base[t]] for t in B.TASKS}
        classes = {"3class": CLASSES_3, "binary": CLASSES_2}

        def score(ps, task, i):
            return pd.DataFrame([metrics(y[task][i], p[i], classes[task]) for p in ps]).mean()

        # The refit must reproduce the committed baseline.
        for task, met in METRICS:
            got = score(base_p[task], task, np.arange(len(y[task])))[met]
            want = committed[(cohort, task, met)]
            assert abs(got - want) < 5e-4, f"baseline refit {cohort} {task} {met}: {got:.4f} vs {want:.4f}"

        for model in MODELS:
            reps = model_per_repeat(cohort, model, idx)
            for r in reps:
                assert set(subj["binary"]) <= set(r.index), f"{cohort}/{model}: subjects missing"
            mod_p = {"3class": [r.reindex(subj["3class"])[CLASSES_3].to_numpy() for r in reps],
                     "binary": [binary_from_3class(r.reindex(subj["binary"])[CLASSES_3].to_numpy())
                                for r in reps]}
            rng = np.random.default_rng(SEED)
            n = {t: len(y[t]) for t in B.TASKS}
            point = {t: score(mod_p[t], t, np.arange(n[t])) - score(base_p[t], t, np.arange(n[t]))
                     for t in B.TASKS}
            boot = {t: [] for t in B.TASKS}
            for _ in range(N_BOOT):
                for t in B.TASKS:
                    i = rng.integers(0, n[t], n[t])
                    boot[t].append(score(mod_p[t], t, i) - score(base_p[t], t, i))
            for task, met in METRICS:
                b = pd.DataFrame(boot[task])[met]
                rows.append({"cohort": cohort, "model": model, "task": task, "metric": met,
                             "image_model": score(mod_p[task], task, np.arange(n[task]))[met],
                             "baseline": score(base_p[task], task, np.arange(n[task]))[met],
                             "diff": point[task][met], "ci_lo": b.quantile(0.025),
                             "ci_hi": b.quantile(0.975), "n_subjects": n[task]})
            print(f"{cohort}/{model} done", flush=True)

    res = pd.DataFrame(rows)
    out = REPORTS / "models"
    res.to_csv(out / "paired_vs_baseline.csv", index=False, float_format="%.4f", lineterminator="\n")
    lines = ["# Grouped image models minus the age + nWBV + eTIV baseline", "",
             "Difference of repeat-mean metrics (image model − baseline), 95% paired "
             f"subject-level bootstrap CI ({N_BOOT} resamples). Same folds, same subjects.", ""]
    for cohort in ["age60", "full"]:
        sub = res[res["cohort"] == cohort]
        lines += [f"## {cohort} cohort", "",
                  "| model | " + " | ".join(f"{t} {m}" for t, m in METRICS) + " |",
                  "|---|" + "---|" * len(METRICS)]
        for model in MODELS:
            s = sub[sub["model"] == model].set_index(["task", "metric"])
            cells = [f"{s.loc[k, 'diff']:+.3f} [{s.loc[k, 'ci_lo']:+.3f}, {s.loc[k, 'ci_hi']:+.3f}]"
                     for k in METRICS]
            lines.append(f"| {model} | " + " | ".join(cells) + " |")
        lines.append("")
    (out / "paired_vs_baseline.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
