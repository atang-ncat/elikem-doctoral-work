"""Non-imaging baselines on the committed subject folds.

Models
    majority      always the most frequent training class
    lr_age        logistic regression on Age
    lr_age_vol    logistic regression on Age, nWBV, eTIV
MMSE is never used (too close to the label).

Tasks
    3class   ND vs VMD vs MD (Moderate excluded from training and scoring;
             its two subjects are predicted and listed as cases)
    binary   CDR 0 (ND) vs CDR >= 0.5 (VMD, MD, MOD)

Cohorts
    full     all released subjects
    age60    age >= 60 only (all ND here are rated CDR 0)

Protocol: outer folds from data/folds/folds.csv; C tuned by inner stratified
5-fold CV on the training subjects only (macro-F1); class-weighted loss;
features standardised inside the pipeline.

Reporting: each metric as mean and SD over the CV repeats, plus a 95%
bootstrap CI over subjects (2,000 resamples; each resample scored on every
repeat's out-of-fold predictions and averaged). Confusion matrices and
saved out-of-fold probabilities use the repeat-averaged probabilities.

Usage: python src/baselines.py   -> reports/baselines/
"""

import hashlib

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from subjects import ROOT, load_subjects

FOLDS = ROOT / "data" / "folds" / "folds.csv"
OUT = ROOT / "reports" / "baselines"
SEED = 20261102
N_BOOT = 2000

MODELS = {
    "majority": None,
    "lr_age": ["Age"],
    "lr_age_vol": ["Age", "nWBV", "eTIV"],
}
TASKS = {
    "3class": ["ND", "VMD", "MD"],
    "binary": ["CDR0", "CDR>=0.5"],
}


def task_labels(df, task):
    if task == "3class":
        return df["label"].where(df["label"] != "MOD")
    return df["label"].map(lambda l: "CDR0" if l == "ND" else "CDR>=0.5")


def make_model(name):
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    pipe = make_pipeline(StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=5000))
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return GridSearchCV(pipe, {"logisticregression__C": [0.01, 0.1, 1, 10, 100]},
                        scoring="f1_macro", cv=inner)


def metrics(yi, prob, classes):
    """yi: integer labels (index into classes); prob: (n, k) probabilities."""
    k = len(classes)
    pred = prob.argmax(1)
    cm = np.bincount(yi * k + pred, minlength=k * k).reshape(k, k)
    support, predicted, tp = cm.sum(1), cm.sum(0), np.diag(cm)
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.where(support > 0, tp / support, 0.0)
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    m = {
        "balanced_acc": recall[support > 0].mean(),
        "macro_f1": f1.mean(),
        "accuracy": tp.sum() / len(yi),
    }
    for c, r in zip(classes, recall):
        m[f"recall_{c}"] = r
    if k == 2:
        pos = yi == 1
        if pos.all() or not pos.any():
            m["auc"] = np.nan
        else:  # Mann-Whitney U, ties averaged
            ranks = rankdata(prob[:, 1])
            m["auc"] = (ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())
    return m


def run(df, folds, model_name, task, cohort):
    classes = TASKS[task]
    y_all = task_labels(df, task)
    in_cohort = df["age60"] if cohort == "age60" else pd.Series(True, index=df.index)
    scored = in_cohort & y_all.notna()
    feats = MODELS[model_name] or ["Age"]
    X = df[feats].to_numpy(float)

    yi = y_all[scored].map({c: i for i, c in enumerate(classes)}).to_numpy(int)
    per_repeat, probs = [], []
    case_rows = []
    for r, fr in folds.groupby("repeat"):
        fold_of = df["subject"].map(fr.set_index("subject")["fold"])
        prob = np.full((len(df), len(classes)), np.nan)
        for f in sorted(fold_of.unique()):
            tr = scored & (fold_of != f)
            te = in_cohort & (fold_of == f)  # includes Moderate cases in 3class
            model = make_model(model_name).fit(X[tr], y_all[tr])
            p = model.predict_proba(X[te])
            order = [list(model.classes_).index(c) if c in model.classes_ else None for c in classes]
            prob[te.to_numpy()] = np.column_stack(
                [p[:, i] if i is not None else np.zeros(len(p)) for i in order])
        m = metrics(yi, prob[scored.to_numpy()], classes)
        per_repeat.append({"repeat": r, **m})
        probs.append(prob)
        if task == "3class":
            for i in df.index[in_cohort & (df["label"] == "MOD")]:
                case_rows.append({"subject": df.at[i, "subject"], "repeat": r,
                                  "pred": classes[int(np.nanargmax(prob[i]))]})

    # Bootstrap over subjects; each resample is scored on every repeat and
    # averaged, so the CI describes the same quantity as the reported mean.
    rep_probs = [p[scored.to_numpy()] for p in probs]
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(yi), len(yi))
        boot.append(pd.DataFrame([metrics(yi[idx], p[idx], classes) for p in rep_probs]).mean())
    boot = pd.DataFrame(boot)
    mean_prob = np.nanmean(np.stack(probs), axis=0)
    ys, ps = y_all[scored].to_numpy(), mean_prob[scored.to_numpy()]
    rep = pd.DataFrame(per_repeat).drop(columns="repeat")

    rows = []
    for k in rep.columns:
        rows.append({"model": model_name, "task": task, "cohort": cohort, "metric": k,
                     "mean": rep[k].mean(), "sd": rep[k].std(ddof=1),
                     "ci_lo": boot[k].quantile(0.025), "ci_hi": boot[k].quantile(0.975),
                     "n_subjects": int(scored.sum())})
    pred = np.asarray(classes)[ps.argmax(1)]
    cm = pd.DataFrame(confusion_matrix(ys, pred, labels=classes),
                      index=[f"true_{c}" for c in classes], columns=[f"pred_{c}" for c in classes])
    oof = pd.DataFrame(mean_prob[scored.to_numpy()], columns=[f"p_{c}" for c in classes])
    oof.insert(0, "y", ys)
    oof.insert(0, "subject", df.loc[scored, "subject"].to_numpy())
    return rows, cm, oof, case_rows


def md_table(df, index=True):
    d = df.reset_index() if index else df
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "---|" * len(d.columns)
    body = ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def fmt(row):
    return f"{row['mean']:.3f} ± {row['sd']:.3f} [{row['ci_lo']:.3f}, {row['ci_hi']:.3f}]"


def main():
    df = load_subjects()
    folds = pd.read_csv(FOLDS)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "oof").mkdir(exist_ok=True)

    all_rows, cms, cases = [], {}, []
    for cohort in ["full", "age60"]:
        for task in TASKS:
            for model in MODELS:
                rows, cm, oof, case_rows = run(df, folds, model, task, cohort)
                all_rows += rows
                cms[(cohort, task, model)] = cm
                oof.to_csv(OUT / "oof" / f"{cohort}_{task}_{model}.csv", index=False,
                           float_format="%.4f", lineterminator="\n")
                cases += [{"cohort": cohort, "model": model, **c} for c in case_rows]
    res = pd.DataFrame(all_rows)
    res.to_csv(OUT / "metrics.csv", index=False, float_format="%.4f", lineterminator="\n")

    folds_hash = hashlib.sha256(FOLDS.read_bytes()).hexdigest()
    lines = ["# Non-imaging baselines", "",
             f"Folds: `data/folds/folds.csv` sha256 `{folds_hash[:16]}…`. "
             "Cells: mean ± SD over CV repeats [95% bootstrap CI over subjects].", ""]
    key = {"3class": ["balanced_acc", "macro_f1", "recall_ND", "recall_VMD", "recall_MD"],
           "binary": ["balanced_acc", "macro_f1", "auc", "recall_CDR0", "recall_CDR>=0.5"]}
    for task in TASKS:
        for cohort in ["full", "age60"]:
            sub = res[(res["task"] == task) & (res["cohort"] == cohort)]
            n = sub["n_subjects"].iloc[0]
            lines += [f"## {task}, {cohort} cohort (n = {n} subjects)", "",
                      "| model | " + " | ".join(key[task]) + " |",
                      "|---|" + "---|" * len(key[task])]
            for model in MODELS:
                s = sub[sub["model"] == model].set_index("metric")
                lines.append(f"| {model} | " + " | ".join(fmt(s.loc[k]) for k in key[task]) + " |")
            cm = cms[(cohort, task, "lr_age_vol")]
            lines += ["", "Confusion matrix, `lr_age_vol`, repeat-averaged predictions:", "",
                      md_table(cm), ""]
    if cases:
        c = pd.DataFrame(cases)
        summ = c.groupby(["cohort", "model", "subject"])["pred"].agg(
            lambda s: ", ".join(f"{k}×{v}" for k, v in s.value_counts().items())).reset_index()
        lines += ["## Moderate Dementia cases (3class models, one prediction per repeat)", "",
                  md_table(summ, index=False), ""]
    (OUT / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
