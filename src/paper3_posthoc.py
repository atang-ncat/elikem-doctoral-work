"""Paper 3 post hoc additions A1-A6 (design.md §9.1, recorded 2026-11-06 before any run).

A1  zero-shot age control: subject AUC of P(older), age < 40 vs >= 60, full cohort
    (all subjects; Non-Demented only), CLIP, BiomedCLIP, LLaVA-Med
A2  scan-level split R beside S and L: AUC and 3-class balanced accuracy,
    paired differences R - S and L - R, slice accuracy
A3  raw-pixel probes (pixels_56, P and PB) vs the baseline: read from
    paper3_eval.py output (vs_baseline.csv), summarised here
A4  M3: ridge from the subject embedding to nWBV, age-partialled nWBV and eTIV
    (Non-Demented subjects, Paper 1 subject folds), out-of-fold R²
A5  macro one-vs-rest AUC of the 3-class probabilities: vs baseline (P, PB)
    and Q2 (P vs each fine-tuned model), paired subject bootstrap
A6  per-class recall and Very Mild precision; LLaVA-Med letter-mass
    distribution per slice

Paired bootstrap as in paper3_eval.py: 2,000 subject resamples, each scored on
every CV repeat and averaged.

Usage: python src/paper3_posthoc.py -> reports/paper3/posthoc.md (+ csv)
"""

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import baselines as B
from aggregate import N_BOOT, SEED
from data import FOLDS, LABELS, load_index
from mechanism import ALPHAS
from metrics import CLASSES_3, binary_from_3class
from paired import MODELS as FINETUNED, baseline_per_repeat, model_per_repeat
from paper3_eval import REP, load_cond
from probes import ENCODERS, FEATURES, OUT as RUNS3
from subjects import load_subjects

ENC_X = ENCODERS + ["pixels_56"]


# ---------------------------------------------------------------- metrics on one resample
def macro_auc(y, p):
    return roc_auc_score(y, p, multi_class="ovr", average="macro", labels=[0, 1, 2])


def bin_auc(y, p):
    return roc_auc_score((y > 0).astype(int), binary_from_3class(p)[:, 1])


def bal3(y, p):
    pred = p.argmax(1)
    return np.mean([(pred[y == k] == k).mean() for k in range(3)])


def per_class(y, p):
    pred = p.argmax(1)
    out = {f"recall_{c}": (pred[y == k] == k).mean() for k, c in enumerate(CLASSES_3)}
    out["precision_VMD"] = (y[pred == 1] == 1).mean() if (pred == 1).any() else np.nan
    out["pred_share_VMD"] = (pred == 1).mean()
    return out


def rep_mean(fn, y, ps, i):
    return float(np.mean([fn(y[i], p[i]) for p in ps]))


def paired(fn, y, a, b, seed=SEED):
    """Value of a, of b, a - b, and 95% paired subject-bootstrap CI of a - b (and of a)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    full = np.arange(n)
    va, vb = rep_mean(fn, y, a, full), (rep_mean(fn, y, b, full) if b is not None else np.nan)
    da, dd = [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) < len(np.unique(y)):
            continue
        sa = rep_mean(fn, y, a, i)
        da.append(sa)
        if b is not None:
            dd.append(sa - rep_mean(fn, y, b, i))
    q = lambda v: np.quantile(v, [0.025, 0.975]) if len(v) else (np.nan, np.nan)
    (alo, ahi), (dlo, dhi) = q(da), q(dd)
    return {"value": va, "lo": alo, "hi": ahi, "other_value": vb, "diff": va - vb, "diff_lo": dlo, "diff_hi": dhi}


def fmt(v, lo, hi, sign=""):
    return f"{v:{sign}.3f} [{lo:{sign}.3f}, {hi:{sign}.3f}]"


# ---------------------------------------------------------------- A1
def a1(subj):
    rows = []
    for enc in ["clip", "biomedclip", "llavamed"]:
        f = RUNS3 / "ZA" / enc / "subjects.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f, index_col="subject")
        d = d[(d["Age"] < 40) | (d["Age"] >= 60)]
        for grp, g in [("all", d), ("Non-Demented", d[d["label"] == "ND"])]:
            y, s = (g["Age"] >= 60).to_numpy(int), g["p_older"].to_numpy()
            rng = np.random.default_rng(SEED)
            bs = [roc_auc_score(y[i], s[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(N_BOOT))
                  if 0 < y[i].sum() < len(i)]
            lo, hi = np.quantile(bs, [0.025, 0.975])
            rows.append({"model": enc, "subjects": grp, "n_young": int((y == 0).sum()), "n_older": int(y.sum()),
                         "auc": roc_auc_score(y, s), "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- A4
def a4(subj, idx, folds):
    feats = {e: np.load(FEATURES / f"{e}.npy").astype(np.float32) for e in ENC_X}
    rows = []
    for enc, x in feats.items():
        emb = pd.DataFrame(x).groupby(idx["subject"].to_numpy()).mean().reindex(subj.index)
        for cohort in ["full", "age60"]:
            keep = (subj["label"] == "ND") & (subj["age60"] if cohort == "age60" else True)
            X = emb[keep].to_numpy()
            age = subj.loc[keep, "Age"].to_numpy(float)
            for target in ["nWBV", "nWBV | age", "eTIV"]:
                y = subj.loc[keep, target.split()[0]].to_numpy(float)
                r2s = []
                for r, fr in folds.groupby("repeat"):
                    f = subj.loc[keep].index.map(fr.set_index("subject")["fold"]).to_numpy()
                    yt, pred = np.empty(len(y)), np.empty(len(y))
                    for k in range(5):
                        tr, te = f != k, f == k
                        ytr, yte = y[tr], y[te]
                        if target == "nWBV | age":  # residual on age, fitted on training subjects
                            lin = LinearRegression().fit(age[tr, None], y[tr])
                            ytr, yte = y[tr] - lin.predict(age[tr, None]), y[te] - lin.predict(age[te, None])
                        m = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(X[tr], ytr)
                        pred[te], yt[te] = m.predict(X[te]), yte
                    r2s.append(r2_score(yt, pred))
                rows.append({"encoder": enc, "cohort": cohort, "target": target, "n": int(keep.sum()),
                             "r2": np.mean(r2s), "r2_sd": np.std(r2s, ddof=1)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- A6 letter mass
def letter_mass():
    out = {}
    for name, d in [("dementia (§4.2)", RUNS3 / "ZL" / "parts"), ("age control (A1)", RUNS3 / "ZA" / "llavamed" / "parts")]:
        parts = sorted(d.glob("chunk*.npz"))
        if not parts:
            continue
        m = np.concatenate([np.load(p)["mass"] for p in parts]).mean(1)
        out[name] = {"n_slices": len(m), "q25": np.quantile(m, 0.25), "median": np.median(m),
                     "q75": np.quantile(m, 0.75), "max": m.max(), "share_below_0.5": (m < 0.5).mean()}
    return pd.DataFrame(out).T


def main():
    REP.mkdir(parents=True, exist_ok=True)
    idx, _ = load_index()
    subj = load_subjects().set_index("subject")
    folds = pd.read_csv(FOLDS)
    df = B.load_subjects()
    label_of = idx.groupby("subject")["label"].first()
    lines = ["# Paper 3: post hoc additions (design.md §9.1)", "",
             "Recorded 2026-11-06 before any of these was run; every result here is post hoc. "
             f"Paired subject bootstrap, {N_BOOT} resamples, each scored on every CV repeat.", ""]

    # A1
    r1 = a1(subj)
    r1.to_csv(REP / "posthoc_a1_age_control.csv", index=False, float_format="%.4f", lineterminator="\n")
    lines += ["## A1: zero-shot age control (young < 40 vs older ≥ 60, full cohort)", "",
              "Pre-specified: the control works if the CI lies above 0.5.", "",
              "| model | subjects | n young / older | AUC of P(older) [95% CI] |", "|---|---|---|---|"]
    lines += [f"| {r.model} | {r.subjects} | {r.n_young} / {r.n_older} | {fmt(r.auc, r.lo, r.hi)} |"
              for r in r1.itertuples()]
    for enc in ["clip", "biomedclip", "llavamed"]:
        f = RUNS3 / "ZA" / enc / "info.json"
        if enc == "llavamed" and f.exists():
            info = json.loads(f.read_text())
            lines += ["", f"LLaVA-Med age control: share of slices answered 'older' "
                          f"{info['slice_pred_share_older']:.3f}."]

    # Shared per-cohort inputs
    jobs, keys = [], []
    a6rows, a2rows = [], []
    for cohort in ["age60", "full"]:
        base = baseline_per_repeat(df, folds, "3class", cohort)
        s3 = base[0].index
        y = label_of.reindex(s3).map(LABELS).to_numpy(int)
        bp = [b.to_numpy() for b in base]
        get = lambda reps: [r.reindex(s3)[CLASSES_3].to_numpy() for r in reps]
        ft = {m: get(model_per_repeat(cohort, m, idx)) for m in FINETUNED}
        models = {"baseline": bp, **{f"ft {m}": p for m, p in ft.items()}}
        # Binary AUC uses the binary subject set (Moderate counted positive), as in paper3_eval.py
        sb = baseline_per_repeat(df, folds, "binary", cohort)[0].index
        yb = (label_of.reindex(sb) != "ND").to_numpy(int)
        getb = lambda reps: [r.reindex(sb)[CLASSES_3].to_numpy() for r in reps]
        raw = {}
        for cond in ["P", "PB", "S", "L", "R"]:
            for enc in ENC_X:
                reps = load_cond(cond, cohort, enc)
                if reps is not None:
                    models[f"{cond} {enc}"] = get(reps)
                    raw[f"{cond} {enc}"] = reps
        # A5: macro AUC vs baseline and Q2
        for name, p in models.items():
            if name == "baseline":
                continue
            if name.split()[0] in ("P", "PB"):
                keys.append(("vs_baseline", cohort, name, "baseline"))
                jobs.append((macro_auc, y, p, bp))
            if name.split()[0] == "P":
                for m in FINETUNED:
                    keys.append(("vs_finetuned", cohort, name, f"ft {m}"))
                    jobs.append((macro_auc, y, p, ft[m]))
        for m in ["baseline"] + [f"ft {m}" for m in FINETUNED]:
            keys.append(("value", cohort, m, ""))
            jobs.append((macro_auc, y, models[m], None))
        # A2: R vs S and L vs R
        for enc in ENC_X:
            if f"R {enc}" not in models:
                continue
            for fn, met in [(bin_auc, "binary auc"), (bal3, "3class balanced_acc")]:
                for a, b in [("R", "S"), ("L", "R")]:
                    if f"{a} {enc}" in models and f"{b} {enc}" in models:
                        keys.append(("a2", cohort, f"{a} {enc}", f"{b} {enc}|{met}"))
                        if fn is bin_auc:
                            jobs.append((fn, yb, getb(raw[f"{a} {enc}"]), getb(raw[f"{b} {enc}"])))
                        else:
                            jobs.append((fn, y, models[f"{a} {enc}"], models[f"{b} {enc}"]))
        # A6: per-class recall and VMD precision (point values, mean over repeats)
        for name, p in models.items():
            if name.split()[0] in ("baseline", "ft", "P", "PB", "S"):
                pc = pd.DataFrame([per_class(y, q) for q in p]).mean()
                a6rows.append({"cohort": cohort, "model": name, **pc.to_dict(), "bal_acc": rep_mean(bal3, y, p, np.arange(len(y)))})

    res = Parallel(n_jobs=16)(delayed(paired)(fn, y, a, b) for fn, y, a, b in jobs)
    r5 = pd.DataFrame([{"kind": k, "cohort": c, "model": m, "other": o, **r} for (k, c, m, o), r in zip(keys, res)])
    r5.to_csv(REP / "posthoc_a5_a2.csv", index=False, float_format="%.4f", lineterminator="\n")

    for cohort in ["age60", "full"]:
        sub = r5[r5["cohort"] == cohort]
        val = sub[sub["kind"] == "value"].set_index("model")
        vb = sub[sub["kind"] == "vs_baseline"]
        vf = sub[sub["kind"] == "vs_finetuned"]
        lines += ["", f"## A5: macro one-vs-rest AUC, three classes ({cohort} cohort)", "",
                  "| model | macro AUC [95% CI] | minus baseline [95% CI] |", "|---|---|---|"]
        lines += [f"| {m} | {fmt(r.value, r.lo, r.hi)} | |" for m, r in val.iterrows()]
        lines += [f"| {r.model} | {fmt(r.value, r.lo, r.hi)} | {fmt(r.diff, r.diff_lo, r.diff_hi, '+')} |"
                  for r in vb.itertuples()]
        lines += ["", f"Q2 in macro AUC (P probe minus fine-tuned), {cohort}:", "",
                  "| P probe | " + " | ".join(FINETUNED) + " |", "|---|" + "---|" * len(FINETUNED)]
        for m, g in vf.groupby("model", sort=False):
            g = g.set_index("other")
            lines.append(f"| {m} | " + " | ".join(fmt(g.loc[f'ft {f}', 'diff'], g.loc[f'ft {f}', 'diff_lo'],
                                                      g.loc[f'ft {f}', 'diff_hi'], '+') for f in FINETUNED) + " |")
        a2 = sub[sub["kind"] == "a2"]
        if len(a2):
            lines += ["", f"## A2: scan-level split R beside S and L ({cohort} cohort)", "",
                      "| comparison | metric | first | second | difference [95% CI] |", "|---|---|---|---|---|"]
            for r in a2.itertuples():
                other, met = r.other.split("|")
                lines.append(f"| {r.model} − {other} | {met} | {r.value:.3f} | {r.value - r.diff:.3f} | "
                             f"{fmt(r.diff, r.diff_lo, r.diff_hi, '+')} |")
            sl = []
            for enc in ENC_X:
                accs = {}
                for cond in ["S", "R", "L"]:
                    f = RUNS3 / cond / cohort / enc / "info.json"
                    if f.exists():
                        accs[cond] = np.mean([x["slice_acc"] for x in json.loads(f.read_text())["folds"]])
                if "R" in accs:
                    sl.append(f"| {enc} | " + " | ".join(f"{accs.get(c, np.nan):.3f}" for c in ["S", "R", "L"]) + " |")
            lines += ["", "Slice accuracy (mean over folds):", "", "| encoder | S | R | L |", "|---|---|---|---|"] + sl

    # A3: pixels vs baseline from paper3_eval output
    vbf = REP / "vs_baseline.csv"
    if vbf.exists():
        vb = pd.read_csv(vbf)
        px = vb[vb["encoder"] == "pixels_56"]
        if len(px):
            lines += ["", "## A3: raw-pixel probes (pixels_56) minus the baseline", "",
                      "| cohort | condition | task | metric | value [95% CI] | minus baseline [95% CI] |",
                      "|---|---|---|---|---|---|"]
            lines += [f"| {r.cohort} | {r.cond} | {r.task} | {r.metric} | {fmt(r.value, r.ci_lo, r.ci_hi)} | "
                      f"{fmt(r.diff, r.diff_lo, r.diff_hi, '+')} |" for r in px.itertuples()]

    # A4
    r4 = a4(subj, idx, folds)
    r4.to_csv(REP / "posthoc_a4_m3.csv", index=False, float_format="%.4f", lineterminator="\n")
    lines += ["", "## A4 (M3): brain volume in the features (Non-Demented, out-of-fold ridge R², mean ± SD over repeats)", "",
              "| encoder | cohort | n | nWBV | nWBV, age partialled out | eTIV |", "|---|---|---|---|---|---|"]
    for (enc, cohort), g in r4.groupby(["encoder", "cohort"], sort=False):
        g = g.set_index("target")
        lines.append(f"| {enc} | {cohort} | {g['n'].iloc[0]} | " + " | ".join(
            f"{g.loc[t, 'r2']:.3f} ± {g.loc[t, 'r2_sd']:.3f}" for t in ["nWBV", "nWBV | age", "eTIV"]) + " |")

    # A6
    r6 = pd.DataFrame(a6rows)
    r6.to_csv(REP / "posthoc_a6_perclass.csv", index=False, float_format="%.4f", lineterminator="\n")
    for cohort in ["age60", "full"]:
        lines += ["", f"## A6: per-class recall and Very Mild precision ({cohort} cohort; mean over repeats)", "",
                  "| model | balanced acc | recall ND | recall VMD | recall MD | precision VMD | share predicted VMD |",
                  "|---|---|---|---|---|---|---|"]
        lines += [f"| {r.model} | {r.bal_acc:.3f} | {r.recall_ND:.3f} | {r.recall_VMD:.3f} | {r.recall_MD:.3f} | "
                  f"{r.precision_VMD:.3f} | {r.pred_share_VMD:.3f} |" for r in r6[r6["cohort"] == cohort].itertuples()]
    lm = letter_mass()
    lines += ["", "## A6: LLaVA-Med letter mass per slice (mean over option orders)", "",
              "Design criterion (§4.2): format not followed if the letters get < 0.5 of the first-token "
              "probability on most slices.", "",
              "| question | slices | 25% | median | 75% | max | share < 0.5 |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {k} | {int(r.n_slices)} | {r.q25:.3f} | {r['median']:.3f} | {r.q75:.3f} | {r['max']:.3f} | "
              f"{r['share_below_0.5']:.3f} |" for k, r in lm.iterrows()]
    (REP / "posthoc.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
