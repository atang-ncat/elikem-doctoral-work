"""Post hoc (review of Paper 1, 2026-12): how much age is left in each cohort.

1. Age by class (ND, VMD, MD, MOD): n, mean, SD, median, IQR, range;
   Kruskal-Wallis over ND/VMD/MD and Mann-Whitney ND vs each dementia class,
   with the standardised mean difference (Cohen's d, pooled SD).
2. Age as a classifier of CDR 0 vs >= 0.5, without fitting: the AUC of age
   itself (bootstrap CI over subjects), next to the cross-validated lr_age
   baseline already in reports/baselines/metrics.csv.
3. Age inside each class: Spearman correlation between age and the binary
   score P(CDR >= 0.5) (repeat-mean out-of-fold prediction), within CDR 0 and
   within CDR >= 0.5, for each grouped image model and for lr_age_vol.
4. Age-matched subsample: every CDR >= 0.5 subject is matched to the CDR 0
   subject nearest in age (without replacement, |difference| <= 2 years,
   subjects taken in a fixed random order). The existing out-of-fold
   predictions are re-scored on the matched subjects (nothing is retrained):
   binary AUC of each grouped image model, lr_age_vol and lr_age, and the
   image model minus lr_age_vol with a paired bootstrap CI.

Usage: python src/age_check.py -> reports/models/review/age_check.{md,csv}
"""

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, spearmanr

import baselines as B
from aggregate import N_BOOT, REPORTS, SEED
from data import load_index
from metrics import CLASSES_2, CLASSES_3, binary_from_3class, metrics
from paired import MODELS, model_per_repeat

OUT = REPORTS / "models" / "review"
CALIPER = 2.0


def per_repeat(df, folds, name, cohort):
    """Per-repeat out-of-fold P(CDR >= 0.5) of a baseline (binary task)."""
    y_all = B.task_labels(df, "binary")
    in_cohort = df["age60"] if cohort == "age60" else pd.Series(True, index=df.index)
    X = df[B.MODELS[name]].to_numpy(float)
    out = []
    for _, fr in folds.groupby("repeat"):
        fold_of = df["subject"].map(fr.set_index("subject")["fold"])
        prob = np.full(len(df), np.nan)
        for f in sorted(fold_of.unique()):
            tr, te = in_cohort & (fold_of != f), in_cohort & (fold_of == f)
            model = B.make_model(name).fit(X[tr], y_all[tr])
            prob[te.to_numpy()] = model.predict_proba(X[te])[:, list(model.classes_).index("CDR>=0.5")]
        out.append(pd.Series(prob[in_cohort.to_numpy()], index=df.loc[in_cohort, "subject"]))
    return out


def auc(y, s):
    return metrics(y, np.column_stack([1 - s, s]), CLASSES_2)["auc"]


def match(sub, rng):
    """Greedy 1:1 nearest-age matching of CDR >= 0.5 to CDR 0, within CALIPER."""
    cases = sub[sub["label"] != "ND"]
    pool = sub[sub["label"] == "ND"]["Age"].copy()
    pairs = []
    for s in rng.permutation(cases["subject"].to_numpy()):
        if pool.empty:
            break
        age = cases.set_index("subject").at[s, "Age"]
        d = (pool - age).abs()
        if d.min() <= CALIPER:
            j = d.idxmin()
            pairs.append((s, sub.at[j, "subject"]))
            pool = pool.drop(j)
    return pairs


def main():
    df = B.load_subjects()
    folds = pd.read_csv(B.FOLDS)
    idx, _ = load_index()
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# Post hoc: age in each cohort (src/age_check.py)", ""]
    csv_rows = []

    # 1. Age by class.
    for cohort in ["age60", "full"]:
        sub = df[df["age60"]] if cohort == "age60" else df
        lines += [f"## Age by class, {cohort} cohort (n = {len(sub)})", "",
                  "| class | n | mean ± SD | median [IQR] | range |", "|---|---|---|---|---|"]
        for c in ["ND", "VMD", "MD", "MOD"]:
            a = sub.loc[sub["label"] == c, "Age"]
            if len(a):
                lines.append(f"| {c} | {len(a)} | {a.mean():.1f} ± {a.std():.1f} | {a.median():.0f} "
                             f"[{a.quantile(.25):.0f}, {a.quantile(.75):.0f}] | {a.min():.0f}–{a.max():.0f} |")
                csv_rows.append({"part": "age_by_class", "cohort": cohort, "group": c, "n": len(a),
                                 "mean": a.mean(), "sd": a.std(), "median": a.median()})
        groups = [sub.loc[sub["label"] == c, "Age"] for c in ["ND", "VMD", "MD"]]
        kw = kruskal(*groups)
        lines += ["", f"Kruskal-Wallis over ND, VMD, MD: H = {kw.statistic:.2f}, p = {kw.pvalue:.3g}.", ""]
        nd = groups[0]
        for c, g in zip(["VMD", "MD"], groups[1:]):
            mw = mannwhitneyu(g, nd)
            sp = np.sqrt(((len(g) - 1) * g.var() + (len(nd) - 1) * nd.var()) / (len(g) + len(nd) - 2))
            d = (g.mean() - nd.mean()) / sp
            lines.append(f"- {c} − ND: mean difference {g.mean() - nd.mean():+.1f} years, "
                         f"Cohen's d = {d:+.2f}, Mann-Whitney p = {mw.pvalue:.3g}")
            csv_rows.append({"part": "age_difference", "cohort": cohort, "group": f"{c}-ND",
                             "mean": g.mean() - nd.mean(), "d": d, "p": mw.pvalue})
        lines.append("")

    # 2. Age itself as a classifier.
    lines += ["## Age alone as a score for CDR 0 vs ≥ 0.5", "",
              "| cohort | AUC of age (no fitting) [95% CI] | lr_age, cross-validated (committed) |",
              "|---|---|---|"]
    committed = pd.read_csv(B.OUT / "metrics.csv").set_index(["model", "task", "cohort", "metric"])
    rng = np.random.default_rng(SEED)
    for cohort in ["age60", "full"]:
        sub = df[df["age60"]] if cohort == "age60" else df
        y = (sub["label"] != "ND").to_numpy(int)
        a = sub["Age"].to_numpy(float)
        boot = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(y), len(y))
            boot.append(auc(y[i], a[i]))
        c = committed.loc[("lr_age", "binary", cohort, "auc")]
        lines.append(f"| {cohort} | {auc(y, a):.3f} [{np.nanquantile(boot, .025):.3f}, "
                     f"{np.nanquantile(boot, .975):.3f}] | {c['mean']:.3f} [{c['ci_lo']:.3f}, {c['ci_hi']:.3f}] |")
        csv_rows.append({"part": "age_auc", "cohort": cohort, "auc": auc(y, a)})
    lines += ["", "A cross-validated logistic regression on a feature with no signal can fall "
              "below 0.5, because each training fold's slope is fitted against the held-out fold.", ""]

    # 3 and 4 need the out-of-fold scores.
    for cohort in ["age60", "full"]:
        sub = (df[df["age60"]] if cohort == "age60" else df).set_index("subject", drop=False)
        scores = {}
        for model in MODELS:
            reps = model_per_repeat(cohort, model, idx)
            scores[model] = [pd.Series(binary_from_3class(r[CLASSES_3].to_numpy())[:, 1], index=r.index)
                             for r in reps]
        for name in ["lr_age_vol", "lr_age"]:
            scores[name] = per_repeat(df, folds, name, cohort)
        y = (sub["label"] != "ND").astype(int)

        lines += [f"## Age and the binary score inside each class, {cohort} cohort", "",
                  "Spearman ρ between age and the repeat-mean P(CDR ≥ 0.5) (p).", "",
                  "| model | within CDR 0 | within CDR ≥ 0.5 |", "|---|---|---|"]
        for name in MODELS + ["lr_age_vol"]:
            s = pd.concat(scores[name], axis=1).mean(1).reindex(sub.index)
            cells = []
            for g in [0, 1]:
                m = (y == g).to_numpy()
                rho = spearmanr(sub["Age"][m], s[m])
                cells.append(f"{rho.statistic:+.2f} ({rho.pvalue:.2g})")
                csv_rows.append({"part": "within_class_rho", "cohort": cohort, "group": f"{name} y={g}",
                                 "rho": rho.statistic, "p": rho.pvalue})
            lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
        lines.append("")

        pairs = match(sub.reset_index(drop=True), np.random.default_rng(SEED))
        keep = [s for p in pairs for s in p]
        msub = sub.loc[keep]
        ym = (msub["label"] != "ND").to_numpy(int)
        a_c, a_n = msub.loc[[p[0] for p in pairs], "Age"], msub.loc[[p[1] for p in pairs], "Age"]
        n_cases = int((sub["label"] != "ND").sum())
        lines += [f"## Age-matched subsample, {cohort} cohort", "",
                  f"{len(pairs)} of {n_cases} CDR ≥ 0.5 subjects matched to a CDR 0 subject within "
                  f"{CALIPER:g} years (mean age {a_c.mean():.1f} vs {a_n.mean():.1f}; "
                  f"classes of the matched cases: "
                  + ", ".join(f"{k} {v}" for k, v in msub.loc[[p[0] for p in pairs], 'label'].value_counts().items())
                  + "). Existing out-of-fold predictions re-scored on these subjects; nothing retrained.", "",
                  "| model | binary AUC (repeat mean) | minus lr_age_vol [95% paired CI] |", "|---|---|---|"]
        mat = {k: np.column_stack([r.reindex(msub.index).to_numpy() for r in v]) for k, v in scores.items()}

        def rep_auc(k, i):
            return np.mean([auc(ym[i], mat[k][i, j]) for j in range(mat[k].shape[1])])

        rng = np.random.default_rng(SEED)
        boots = {k: [] for k in MODELS}
        for _ in range(N_BOOT):
            i = rng.integers(0, len(ym), len(ym))
            b = rep_auc("lr_age_vol", i)
            for k in MODELS:
                boots[k].append(rep_auc(k, i) - b)
        full_i = np.arange(len(ym))
        base = rep_auc("lr_age_vol", full_i)
        for k in MODELS + ["lr_age_vol", "lr_age"]:
            v = rep_auc(k, full_i)
            cell = ""
            if k in MODELS:
                lo, hi = np.quantile(boots[k], [.025, .975])
                cell = f"{v - base:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                csv_rows.append({"part": "matched_auc_diff", "cohort": cohort, "group": k,
                                 "diff": v - base, "ci_lo": lo, "ci_hi": hi})
            csv_rows.append({"part": "matched_auc", "cohort": cohort, "group": k, "auc": v,
                             "n": len(ym)})
            lines.append(f"| {k} | {v:.3f} | {cell} |")
        lines.append("")

    pd.DataFrame(csv_rows).to_csv(OUT / "age_check.csv", index=False, float_format="%.4f",
                                  lineterminator="\n")
    (OUT / "age_check.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
