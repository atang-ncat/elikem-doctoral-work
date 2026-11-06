"""Paper 3 outcomes and paired comparisons (design.md §5).

For every condition (P, PB, S, L, Z, and ZL = LLaVA-Med when present),
encoder and cohort: the primary metrics (binary AUC, binary and 3-class
balanced accuracy, Very Mild recall) as the mean over CV repeats with a 95%
subject bootstrap CI; and paired differences with 95% paired subject
bootstrap CIs (2,000 resamples, each scored on every repeat and averaged,
as in src/paired.py):

  Q1/Q3  condition minus the age + nWBV + eTIV baseline (refitted per repeat
         exactly as in src/paired.py)
  Q2     P probe minus each grouped, fine-tuned Paper 1 model

Usage: python src/paper3_eval.py -> reports/paper3/{metrics,vs_baseline,vs_finetuned}.{csv,md}
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import baselines as B
from aggregate import N_BOOT, SEED
from data import LABELS, load_index
from metrics import CLASSES_2, CLASSES_3, binary_from_3class, metrics
from paired import METRICS, MODELS as FINETUNED, baseline_per_repeat, model_per_repeat
from probes import ENCODERS, OUT as RUNS3
from subjects import ROOT

REP = ROOT / "reports" / "paper3"
CONDS = ["P", "PB", "S", "L", "R", "Z", "ZL"]  # R: post hoc A2
CLS = {"3class": CLASSES_3, "binary": CLASSES_2}


def as_tasks(reps, subj):
    """Per-repeat subject probability frames -> {task: [array aligned with subj[task]]}."""
    for r in reps:
        assert set(subj["binary"]) <= set(r.index), "subjects missing"
    return {"3class": [r.reindex(subj["3class"])[CLASSES_3].to_numpy() for r in reps],
            "binary": [binary_from_3class(r.reindex(subj["binary"])[CLASSES_3].to_numpy()) for r in reps]}


def score(ps, y, task, i):
    return pd.DataFrame([metrics(y[task][i], p[i], CLS[task]) for p in ps]).mean()


def boot_one(a, b, y, seed):
    """Point values and bootstrap draws for a (and a - b if b is given)."""
    rng = np.random.default_rng(seed)
    n = {t: len(y[t]) for t in y}
    full = {t: np.arange(n[t]) for t in y}
    pa = {t: score(a[t], y, t, full[t]) for t in y}
    pb = {t: score(b[t], y, t, full[t]) for t in y} if b else None
    draws = []
    for _ in range(N_BOOT):
        d = {}
        for t in y:
            i = rng.integers(0, n[t], n[t])
            sa = score(a[t], y, t, i)
            sb = score(b[t], y, t, i) if b else 0
            for task, met in METRICS:
                if task == t:
                    d[(t, met)] = (sa[met], sa[met] - sb[met] if b else np.nan)
        draws.append(d)
    rows = []
    for task, met in METRICS:
        va = np.array([d[(task, met)][0] for d in draws])
        vd = np.array([d[(task, met)][1] for d in draws])
        row = {"task": task, "metric": met, "value": pa[task][met],
               "ci_lo": np.nanquantile(va, 0.025), "ci_hi": np.nanquantile(va, 0.975)}
        if b:
            row.update({"other": pb[task][met], "diff": pa[task][met] - pb[task][met],
                        "diff_lo": np.nanquantile(vd, 0.025), "diff_hi": np.nanquantile(vd, 0.975)})
        rows.append(row)
    return rows


def load_cond(cond, cohort, enc):
    d = RUNS3 / cond / cohort / enc
    if not (d / "r4.csv").exists():
        return None
    return [pd.read_csv(d / f"r{r}.csv", index_col="subject") for r in range(5)]


def main():
    REP.mkdir(parents=True, exist_ok=True)
    df = B.load_subjects()
    folds = pd.read_csv(B.FOLDS)
    idx, _ = load_index()
    label_of = idx.groupby("subject")["label"].first()

    tasks = []
    for cohort in ["age60", "full"]:
        base = {t: baseline_per_repeat(df, folds, t, cohort) for t in B.TASKS}
        subj = {t: base[t][0].index for t in B.TASKS}
        y = {"3class": label_of.reindex(subj["3class"]).map(LABELS).to_numpy(int),
             "binary": (label_of.reindex(subj["binary"]) != "ND").to_numpy(int)}
        base_p = {t: [b.to_numpy() for b in base[t]] for t in B.TASKS}
        ft = {m: as_tasks(model_per_repeat(cohort, m, idx), subj) for m in FINETUNED}
        for cond in CONDS:
            for enc in ENCODERS + ["pixels_56", "llavamed"]:  # pixels_56: post hoc A3
                reps = load_cond(cond, cohort, enc)
                if reps is None:
                    continue
                a = as_tasks(reps, subj)
                tasks.append(({"kind": "vs_baseline", "cohort": cohort, "cond": cond, "encoder": enc},
                              a, base_p, y))
                if cond == "P":
                    for m in FINETUNED:
                        tasks.append(({"kind": "vs_finetuned", "cohort": cohort, "cond": cond,
                                       "encoder": enc, "finetuned": m}, a, ft[m], y))
    out = Parallel(n_jobs=min(len(tasks), 100))(
        delayed(boot_one)(a, b, y, SEED) for _, a, b, y in tasks)
    rows = [{**key, **r} for (key, *_), rs in zip(tasks, out) for r in rs]
    res = pd.DataFrame(rows)

    vb = res[res["kind"] == "vs_baseline"].drop(columns=["kind", "finetuned"], errors="ignore")
    vf = res[res["kind"] == "vs_finetuned"].drop(columns="kind")
    vb.to_csv(REP / "vs_baseline.csv", index=False, float_format="%.4f", lineterminator="\n")
    vf.to_csv(REP / "vs_finetuned.csv", index=False, float_format="%.4f", lineterminator="\n")

    def cell(r, v="value", lo="ci_lo", hi="ci_hi", sign=""):
        return f"{r[v]:{sign}.3f} [{r[lo]:{sign}.3f}, {r[hi]:{sign}.3f}]"

    cols = [f"{t} {m}" for t, m in METRICS]
    lines = ["# Paper 3: frozen-encoder conditions", "",
             f"Mean over the 5 CV repeats [95% subject bootstrap CI, {N_BOOT} resamples]. "
             "Differences are paired (same subjects, same folds).", ""]
    for cohort in ["age60", "full"]:
        sub = vb[vb["cohort"] == cohort]
        base_row = sub.drop_duplicates(["task", "metric"]).set_index(["task", "metric"])
        lines += [f"## {cohort} cohort", "", "### Metrics", "",
                  "| condition | encoder | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols),
                  "| baseline | age + nWBV + eTIV | " + " | ".join(f"{base_row.loc[k, 'other']:.3f}"
                                                                   for k in METRICS) + " |"]
        for (cond, enc), g in sub.groupby(["cond", "encoder"], sort=False):
            g = g.set_index(["task", "metric"])
            lines.append(f"| {cond} | {enc} | " + " | ".join(cell(g.loc[k]) for k in METRICS) + " |")
        lines += ["", "### Minus the baseline (Q1, Q3)", "",
                  "| condition | encoder | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
        for (cond, enc), g in sub.groupby(["cond", "encoder"], sort=False):
            g = g.set_index(["task", "metric"])
            lines.append(f"| {cond} | {enc} | " + " | ".join(
                cell(g.loc[k], "diff", "diff_lo", "diff_hi", "+") for k in METRICS) + " |")
        lines += ["", "### P probe minus fine-tuned Paper 1 model (Q2)", "",
                  "| encoder | fine-tuned | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
        for (enc, m), g in vf[vf["cohort"] == cohort].groupby(["encoder", "finetuned"], sort=False):
            g = g.set_index(["task", "metric"])
            lines.append(f"| {enc} | {m} | " + " | ".join(
                cell(g.loc[k], "diff", "diff_lo", "diff_hi", "+") for k in METRICS) + " |")
        lines.append("")
    (REP / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
