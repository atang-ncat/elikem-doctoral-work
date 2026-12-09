"""Post hoc (review of Paper 1, 2026-12): does the image model add to age and
brain volumes? A logistic regression on Age, nWBV, eTIV *plus* the grouped
image model's out-of-fold score, compared with the same regression without it
(the pre-registered lr_age_vol baseline).

Image feature, per subject and repeat: the subject's out-of-fold prediction
from that repeat's grouped run (slice logits averaged per subject, as in
aggregate.py).
    binary   logit P(CDR >= 0.5), P(CDR >= 0.5) = P(VMD) + P(MD)
    3class   log P(VMD)/P(ND) and log P(MD)/P(ND)
The combined model is fitted on the same outer folds as the baseline, with the
baseline's pipeline (standardised features, class-balanced loss, C tuned by
inner 5-fold CV on the training subjects). Stacking caveat: the image scores
of the training subjects come from networks whose own training set included
the outer test fold, so the test labels can reach the combiner's few weights
indirectly. The test subjects' own image scores never come from a network that
saw them.

Comparison: combined minus baseline, repeat-mean metric, 95% paired
subject-level bootstrap CI (same resampling as paired.py).

Usage: python src/combined.py -> reports/models/review/combined_vs_baseline.{csv,md}
"""

import numpy as np
import pandas as pd

import baselines as B
from aggregate import N_BOOT, REPORTS, SEED
from data import LABELS, load_index
from metrics import CLASSES_2, CLASSES_3, binary_from_3class, metrics
from paired import METRICS, MODELS, baseline_per_repeat, model_per_repeat

EPS = 1e-6
OUT = REPORTS / "models" / "review"


def image_features(p3, task):
    p3 = np.clip(p3, EPS, 1 - EPS)
    if task == "binary":
        pos = np.clip(p3[:, 1] + p3[:, 2], EPS, 1 - EPS)
        return np.log(pos / (1 - pos))[:, None]
    return np.column_stack([np.log(p3[:, 1] / p3[:, 0]), np.log(p3[:, 2] / p3[:, 0])])


def combined_per_repeat(df, folds, task, cohort, image_reps):
    """Per-repeat out-of-fold probabilities of Age + nWBV + eTIV + image score."""
    classes = B.TASKS[task]
    y_all = B.task_labels(df, task)
    in_cohort = df["age60"] if cohort == "age60" else pd.Series(True, index=df.index)
    scored = in_cohort & y_all.notna()
    base_X = df[B.MODELS["lr_age_vol"]].to_numpy(float)
    out = []
    for (r, fr), img in zip(folds.groupby("repeat"), image_reps):
        fold_of = df["subject"].map(fr.set_index("subject")["fold"])
        p3 = img.reindex(df["subject"])[CLASSES_3].to_numpy()
        X = np.column_stack([base_X, np.full((len(df), 1 if task == "binary" else 2), np.nan)])
        has = ~np.isnan(p3).any(1)
        X[has, 3:] = image_features(p3[has], task)
        assert has[scored.to_numpy()].all(), f"{cohort} repeat {r}: subjects without image score"
        prob = np.full((len(df), len(classes)), np.nan)
        for f in sorted(fold_of[scored].unique()):
            tr = scored & (fold_of != f)
            te = scored & (fold_of == f)
            model = B.make_model("lr_age_vol").fit(X[tr], y_all[tr])
            order = [list(model.classes_).index(c) for c in classes]
            prob[te.to_numpy()] = model.predict_proba(X[te])[:, order]
        out.append(pd.DataFrame(prob[scored.to_numpy()], index=df.loc[scored, "subject"],
                                columns=classes))
    return out


def main():
    df = B.load_subjects()
    folds = pd.read_csv(B.FOLDS)
    idx, _ = load_index()
    label_of = idx.groupby("subject")["label"].first()
    OUT.mkdir(parents=True, exist_ok=True)
    classes = {"3class": CLASSES_3, "binary": CLASSES_2}
    rows = []
    for cohort in ["age60", "full"]:
        base = {t: baseline_per_repeat(df, folds, t, cohort) for t in B.TASKS}
        subj = {t: base[t][0].index for t in B.TASKS}
        y = {"3class": label_of.reindex(subj["3class"]).map(LABELS).to_numpy(int),
             "binary": (label_of.reindex(subj["binary"]) != "ND").to_numpy(int)}
        base_p = {t: [b.to_numpy() for b in base[t]] for t in B.TASKS}
        n = {t: len(y[t]) for t in B.TASKS}

        def score(ps, task, i):
            return pd.DataFrame([metrics(y[task][i], p[i], classes[task]) for p in ps]).mean()

        for model in MODELS:
            reps = model_per_repeat(cohort, model, idx)
            comb = {t: combined_per_repeat(df, folds, t, cohort, reps) for t in B.TASKS}
            for t in B.TASKS:
                assert all(c.index.equals(subj[t]) for c in comb[t])
            comb_p = {t: [c.to_numpy() for c in comb[t]] for t in B.TASKS}
            img_p = {"3class": [r.reindex(subj["3class"])[CLASSES_3].to_numpy() for r in reps],
                     "binary": [binary_from_3class(r.reindex(subj["binary"])[CLASSES_3].to_numpy())
                                for r in reps]}
            rng = np.random.default_rng(SEED)
            boot = {t: [] for t in B.TASKS}
            for _ in range(N_BOOT):
                for t in B.TASKS:
                    i = rng.integers(0, n[t], n[t])
                    sc, sb, si = score(comb_p[t], t, i), score(base_p[t], t, i), score(img_p[t], t, i)
                    boot[t].append(pd.concat({"vs_base": sc - sb, "vs_image": sc - si}))
            for task, met in METRICS:
                full_i = np.arange(n[task])
                sc, sb, si = (score(comb_p[task], task, full_i)[met], score(base_p[task], task, full_i)[met],
                              score(img_p[task], task, full_i)[met])
                b = pd.DataFrame(boot[task])
                rows.append({"cohort": cohort, "model": model, "task": task, "metric": met,
                             "combined": sc, "baseline": sb, "image_model": si,
                             "diff_vs_baseline": sc - sb,
                             "ci_lo": b[("vs_base", met)].quantile(0.025),
                             "ci_hi": b[("vs_base", met)].quantile(0.975),
                             "diff_vs_image": sc - si,
                             "ci_lo_vs_image": b[("vs_image", met)].quantile(0.025),
                             "ci_hi_vs_image": b[("vs_image", met)].quantile(0.975),
                             "n_subjects": n[task]})
            print(f"{cohort}/{model} done", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "combined_vs_baseline.csv", index=False, float_format="%.4f", lineterminator="\n")
    lines = ["# Post hoc: Age + nWBV + eTIV + image score, against the baseline (src/combined.py)", "",
             "Repeat-mean metric; differences with 95% paired subject-level bootstrap CI "
             f"({N_BOOT} resamples); * = CI excludes zero.", ""]
    for cohort in ["age60", "full"]:
        sub = res[res["cohort"] == cohort]
        for task, met in METRICS:
            s = sub[(sub["task"] == task) & (sub["metric"] == met)].set_index("model")
            lines += [f"## {cohort}, {task} {met} (n = {s['n_subjects'].iloc[0]})", "",
                      "| model | baseline | image model | combined | combined − baseline | combined − image |",
                      "|---|---|---|---|---|---|"]
            for model in MODELS:
                r = s.loc[model]
                star = "*" if r["ci_lo"] > 0 or r["ci_hi"] < 0 else ""
                star_i = "*" if r["ci_lo_vs_image"] > 0 or r["ci_hi_vs_image"] < 0 else ""
                lines.append(f"| {model} | {r['baseline']:.3f} | {r['image_model']:.3f} | {r['combined']:.3f} | "
                             f"{r['diff_vs_baseline']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]{star} | "
                             f"{r['diff_vs_image']:+.3f} [{r['ci_lo_vs_image']:+.3f}, {r['ci_hi_vs_image']:+.3f}]{star_i} |")
            lines.append("")
    (OUT / "combined_vs_baseline.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
