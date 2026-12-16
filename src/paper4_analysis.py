"""Paper 4 main analysis: H0 to H4 (analysis_plan.md sections 5-7; tag prereg-paper4).

Reads reports/paper4/main/<model>/f<f>/ and runs/paper4/main_maps/<model>/f<f>.npz
(src/paper4_main_explain.py) and the run records in runs/paper4/main/ and
Paper 1's runs/. Writes reports/paper4/analysis/*.csv and summary.md.

Statistics (plan section 7): the subject is the unit. Image measures are
averaged per subject and condition; differences use a paired bootstrap over
subjects (2000 resamples); equivalence and non-inferiority need the 90% CI
inside the margin; directional tests are one-sided bootstrap tests; Holm within
each hypothesis family. Detection scores: logistic regression on maps pooled to
28 x 28, cross-validated by outer fold (each fold's images are explained by
that fold's model of each condition), with every model that explained a test
image removed from training, so the score generalises to unseen models and
unseen people; AUROC of the pooled held-out scores; CI by bootstrap over
subjects; permutation null reassigning condition labels among the 10
fold-models (252 assignments).

Choices where the plan is not specific are listed in summary.md and labelled.

Usage: python src/paper4_analysis.py [--jobs 24] [--quick]
"""

import argparse
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "reports" / "paper4" / "main"
MAPS = ROOT / "runs" / "paper4" / "main_maps"
RUNS = ROOT / "runs" / "paper4" / "main"
OUT = ROOT / "reports" / "paper4" / "analysis"
MODELS = ["resnet18", "densenet121", "efficientnet_b0", "vit_b_16"]
CNNS = MODELS[:3]
SHORT = {"resnet18": "ResNet18", "densenet121": "DenseNet121", "efficientnet_b0": "EfficientNet-B0",
         "vit_b_16": "ViT-B/16"}
B, SEED = 2000, 20261214
LOC_MARGIN = 0.05
ENRICH_MARGIN = {"hippocampus_enrich": 0.15, "lateral_ventricles_enrich": 0.30}
DET_MARGIN = 0.10
SANITY = 0.80
REGIONS = ["hippocampus_enrich", "lateral_ventricles_enrich"]
LOCATION = ["background_share", "rim_share", "brain_share"]


def methods_for(m):
    """Plan section 4: LRP for ResNet18 and DenseNet121 only. The map script also wrote
    EfficientNet-B0 LRP maps; they are excluded from every analysis here."""
    extra = {"vit_b_16": ["rollout"], "resnet18": ["lrp"], "densenet121": ["lrp"], "efficientnet_b0": []}[m]
    return ["gradcam", "ig", "smoothgrad"] + extra + ["occlusion"]


def planned(d):
    return d[[x in methods_for(m) for m, x in zip(d["model"], d["method"])]].reset_index(drop=True)


def method_label(model, method):
    if model == "vit_b_16" and method == "gradcam":
        return "gradcam (ViT variant)"
    if method == "ig":
        return "ig (flagged)"
    return method


# ---------------------------------------------------------------- statistics
def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    order = np.argsort(q)
    adj = np.maximum.accumulate((len(q) - np.arange(len(q))) * q[order])
    res = np.empty(len(q))
    res[order] = np.minimum(adj, 1)
    out[ok] = res
    return out


def boot_idx(n, rng):
    return rng.integers(0, n, (B, n))


def paired(a, b, rng):
    """a, b: Series indexed by subject. Mean of a - b over common subjects."""
    s = a.index.intersection(b.index)
    d = (a.loc[s] - b.loc[s]).to_numpy()
    bt = d[boot_idx(len(d), rng)].mean(1)
    return {"n_subjects": len(d), "diff": d.mean(), "ci90_lo": np.quantile(bt, 0.05),
            "ci90_hi": np.quantile(bt, 0.95), "ci95_lo": np.quantile(bt, 0.025), "ci95_hi": np.quantile(bt, 0.975),
            "p_one_sided": (np.sum(bt <= 0) + 1) / (B + 1)}


# ---------------------------------------------------------------- data
def load_measures():
    fr = []
    for m in MODELS:
        for f in range(5):
            d = pd.read_csv(MAIN / m / f"f{f}" / "measures.csv.gz")
            fr.append(d.assign(model=m, fold=f))
    return planned(pd.concat(fr, ignore_index=True))


def load_table(name):
    return pd.concat([pd.read_csv(MAIN / m / f"f{f}" / name).assign(model=m, fold=f)
                      for m in MODELS for f in range(5)], ignore_index=True)


def subj_mean(d, cols):
    return d.groupby(["model", "kind", "method", "subject"])[cols].mean()


# ---------------------------------------------------------------- detection
def model_ids(meas):
    """{(model, method): Series (kind, row) -> id of the network that made the map}."""
    d = meas[["model", "kind", "method", "row", "model_dir"]].copy()
    base = d["kind"].map({"Gm": "G", "Pm": "P", "Ppm": "Pp"}).fillna(d["kind"])
    base = base.where(~d["kind"].str.startswith("Gr"), "Gr")
    d["mid"] = base + "/" + d["model_dir"]
    return {k: g.set_index(["kind", "row"])["mid"] for k, g in d.groupby(["model", "method"])}


def pool28(x):
    x = x.astype(np.float32)
    return x.reshape(len(x), 28, 2, 28, 2).mean((2, 4)).reshape(len(x), -1)


def det_data(model, method, kinds, mids, subj_of):
    """Rows of maps of `kinds` (dict class -> kind) for one model and method."""
    X, y, fold, mid, subj, rows = [], [], [], [], [], []
    for f in range(5):
        z = np.load(MAPS / model / f"f{f}.npz")
        for cls, kind in kinds.items():
            r = z[f"{kind}__{method}__rows"]
            X.append(pool28(z[f"{kind}__{method}"]))
            y += [cls] * len(r)
            fold += [f] * len(r)
            rows += list(r)
            mid += list(mids.loc[[(kind, int(i)) for i in r]].to_numpy())
    rows = np.asarray(rows)
    return (np.concatenate(X), np.asarray(y), np.asarray(fold), np.asarray(mid),
            subj_of.loc[rows].to_numpy(), rows)


def cv_scores(X, y, fold, mid, unit_label=None, cross=None):
    """Held-out decision scores, leave one outer fold out, test models removed from training.
    With `cross` (each image's fold in a grouped repeat r), the test set is one cell
    (outer fold f, repeat-r fold k) and training excludes fold f and fold k, so that
    both the repeat-0 and the repeat-r model of a test image are unseen."""
    lab = y if unit_label is None else unit_label
    score = np.full(len(y), np.nan)
    cells = [(f, None) for f in range(5)] if cross is None else [(f, k) for f in range(5) for k in range(5)]
    for f, k in cells:
        te = (fold == f) if k is None else (fold == f) & (cross == k)
        if not te.any():
            continue
        tr = (fold != f) if k is None else (fold != f) & (cross != k)
        tr &= ~np.isin(mid, np.unique(mid[te]))
        if len(np.unique(lab[tr])) < 2:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
        clf.fit(X[tr], lab[tr])
        score[te] = clf.decision_function(X[te])
    return score


def w_auc(y, s, w):
    ok = w > 0
    return roc_auc_score(y[ok], s[ok], sample_weight=w[ok])


def detection_cell(model, method, contrast, kinds, mids, subj_of, n_perm, cross_of=None):
    os.environ["OMP_NUM_THREADS"] = "1"
    X, y, fold, mid, subj, rows = det_data(model, method, kinds, mids, subj_of)
    cross = None if cross_of is None else pd.Series(subj).map(cross_of).to_numpy()
    s = cv_scores(X, y, fold, mid, cross=cross)
    n_nan = int(np.isnan(s).sum())
    ok = ~np.isnan(s)
    y, s, subj, rows = y[ok], s[ok], subj[ok], rows[ok]
    X, fold, mid = X[ok], fold[ok], mid[ok]
    auc = roc_auc_score(y, s)
    # permutation null over the 10 fold-models (class x outer fold)
    unit = np.array([f"{c}_{f}" for c, f in zip(y, fold)])
    units = sorted(set(unit))
    perms = []
    if n_perm:
        for ones in itertools.combinations(range(len(units)), len(units) // 2):
            lab_of = {u: int(i in ones) for i, u in enumerate(units)}
            yl = np.array([lab_of[u] for u in unit])
            sp = cv_scores(X, y, fold, mid, unit_label=yl)
            if np.isnan(sp).any():
                continue
            perms.append(roc_auc_score(yl, sp))
    perms = np.asarray(perms)
    return {"model": model, "method": method, "contrast": contrast, "n_maps": len(y),
            "n_subjects": len(set(subj)), "n_unscored": n_nan, "auroc": auc,
            "perm_n": len(perms), "perm_p": (np.sum(perms >= auc) / len(perms)) if len(perms) else np.nan,
            "perm_q95": np.quantile(perms, 0.95) if len(perms) else np.nan}, \
        pd.DataFrame({"model": model, "method": method, "contrast": contrast, "row": rows, "subject": subj,
                      "y": y, "score": s})


def det_boot(scores, rng):
    """Bootstrap over subjects of AUROCs and of the planned differences."""
    out = []
    for (model, method), g in scores.groupby(["model", "method"]):
        subs = np.array(sorted(g["subject"].unique()))
        bi = boot_idx(len(subs), rng)
        cnt = np.stack([np.bincount(b, minlength=len(subs)) for b in bi])  # (B, n_subjects)
        pos = {s: i for i, s in enumerate(subs)}
        aucs = {}
        for c, h in g.groupby("contrast"):
            w_ix = h["subject"].map(pos).to_numpy()
            y, s = h["y"].to_numpy(), h["score"].to_numpy()
            aucs[c] = (roc_auc_score(y, s), np.array([w_auc(y, s, cnt[k, w_ix]) for k in range(B)]))
        for name, pre in [("G'", "Gr"), ("Lx", "Lx")]:  # means over the four repeats (crossed CV)
            cs = [c for c in aucs if c.startswith(pre)]
            if cs:
                aucs[name] = (np.mean([aucs[c][0] for c in cs]), np.mean([aucs[c][1] for c in cs], 0))
        for c, (a, bt) in aucs.items():
            out.append({"model": model, "method": method, "quantity": f"D({c},G)", "estimate": a,
                        "ci90_lo": np.quantile(bt, 0.05), "ci90_hi": np.quantile(bt, 0.95),
                        "ci95_lo": np.quantile(bt, 0.025), "ci95_hi": np.quantile(bt, 0.975)})
        pairs = [("Lx", "G'")] + [(c, "L") for c in ["P", "Pp", "Pm", "Ppm"]]
        for a, b in pairs:
            if a in aucs and b in aucs:
                d = aucs[a][1] - aucs[b][1]
                out.append({"model": model, "method": method, "quantity": f"D({a},G) - D({b},G)",
                            "estimate": aucs[a][0] - aucs[b][0],
                            "ci90_lo": np.quantile(d, 0.05), "ci90_hi": np.quantile(d, 0.95),
                            "ci95_lo": np.quantile(d, 0.025), "ci95_hi": np.quantile(d, 0.975),
                            "p_one_sided": (np.sum(d <= 0) + 1) / (B + 1)})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- stability
def rank_rows(x):
    return rankdata(x.reshape(len(x), -1).astype(np.float32), axis=1).astype(np.float32)


def corr_rows(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def stability(subj_of):
    """Per image: Spearman of 56 x 56 maps within an architecture (pairs of the
    five repeat models G, Gr1-Gr4) and between architectures (same repeat)."""
    recs = []
    reps = ["G", "Gr1", "Gr2", "Gr3", "Gr4"]
    meths = ["gradcam", "ig", "smoothgrad", "lrp", "rollout", "occlusion"]
    for f in range(5):
        z = {m: np.load(MAPS / m / f"f{f}.npz") for m in MODELS}
        for method in meths:
            have = [m for m in MODELS if method in methods_for(m)]
            R = {}
            rows = None
            for m in have:
                for k in reps:
                    r = z[m][f"{k}__{method}__rows"]
                    if rows is None:
                        rows = r
                    assert np.array_equal(r, rows)
                    R[(m, k)] = rank_rows(z[m][f"{k}__{method}"])
            sub = subj_of.loc[rows].to_numpy()
            for m in have:
                w = np.nanmean([corr_rows(R[(m, a)], R[(m, b)]) for a, b in itertools.combinations(reps, 2)], 0)
                others = [o for o in have if o != m]
                bt = np.nanmean([corr_rows(R[(m, k)], R[(o, k)]) for o in others for k in reps], 0) if others \
                    else np.full(len(rows), np.nan)
                recs.append(pd.DataFrame({"model": m, "method": method, "fold": f, "row": rows, "subject": sub,
                                          "within": w, "between": bt}))
    return pd.concat(recs, ignore_index=True)


def sanity(subj_of):
    recs = []
    for m in MODELS:
        z = np.load(MAPS / m / "f0.npz")
        for method in methods_for(m):
            a, b = rank_rows(z[f"G__{method}"]), rank_rows(z[f"random__{method}"])
            with np.errstate(invalid="ignore", divide="ignore"):
                r = corr_rows(a, b)
            med = np.nanmedian(r) if (~np.isnan(r)).any() else np.nan
            recs.append({"model": m, "method": method, "n_images": len(r),
                         "n_constant_maps": int(np.isnan(r).sum()), "median_spearman": med,
                         "flagged": bool(med > SANITY)})
    return pd.DataFrame(recs)


# ---------------------------------------------------------------- report
def table(df, floatfmt=3):
    cols = list(df.columns)
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.{floatfmt}f}"
        return str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--quick", action="store_true", help="no permutations, 200 bootstrap resamples")
    ap.add_argument("--reuse-detection", action="store_true",
                    help="read detection.csv and detection_scores.csv.gz (fits and permutations) of an earlier full run")
    args = ap.parse_args()
    global B
    if args.quick:
        B = 200
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    meas = load_measures()
    subj_of = meas.drop_duplicates("row").set_index("row")["subject"]
    print(f"measures: {len(meas)} rows ({time.time() - t0:.0f} s)", flush=True)
    rep = []  # summary.md
    choices = []

    # ---- retraining check vs Paper 1 logged runs (plan section 2)
    rr = []
    p1 = {"G": ("grouped", "age60"), "Gr": ("grouped", "age60"), "L": ("leaked", "age60"),
          "M": ("leaked_matched", "age60"), "GF": ("grouped", "full")}
    for code, (proto, coh) in p1.items():
        for m in MODELS:
            for d in sorted((RUNS / code / m).iterdir()):
                ref = ROOT / "runs" / proto / coh / m / d.name / "metrics.json"
                if not ref.exists():
                    continue
                a, b = json.loads((d / "metrics.json").read_text()), json.loads(ref.read_text())
                rr.append({"code": code, "model": m, "run": d.name, "bacc_p4": a["3class_balanced_acc"],
                           "bacc_p1": b["3class_balanced_acc"], "epochs_p4": a["epochs_run"],
                           "epochs_p1": b["epochs_run"],
                           "exact": a["3class_balanced_acc"] == b["3class_balanced_acc"]
                           and a["epochs_run"] == b["epochs_run"]})
    rr = pd.DataFrame(rr)
    rr.to_csv(OUT / "retrain_check.csv", index=False, float_format="%.6g")
    rrs = rr.assign(d=(rr.bacc_p4 - rr.bacc_p1).abs()).groupby(["code", "model"]).agg(
        runs=("exact", "size"), exact=("exact", "sum"), max_abs_bacc_diff=("d", "max")).reset_index()
    rep += ["## Retraining check against Paper 1's logged runs", "",
            f"{int(rr['exact'].sum())} of {len(rr)} retrained runs match Paper 1's logged run exactly "
            "(balanced accuracy and epochs).", "", table(rrs, 4), ""]

    # ---- model performance (all conditions)
    perf = []
    for code in ["G", "L", "M", "P", "Pp", "GF", "A", "Gr", "Gs"]:
        for m in MODELS:
            for d in sorted((RUNS / code / m).iterdir()):
                j = json.loads((d / "metrics.json").read_text())
                perf.append({"code": code, "model": m, "run": d.name,
                             "bacc": j.get("3class_balanced_acc", j.get("clean_3class_balanced_acc", np.nan)), "mae_years": j.get("mae_years_nd", np.nan),
                             "r_nd": j.get("r_nd", np.nan), "epochs": j["epochs_run"]})
    perf = pd.DataFrame(perf)
    perf.to_csv(OUT / "performance.csv", index=False, float_format="%.5g")
    ps = perf.groupby(["code", "model"]).agg(runs=("run", "size"), bacc=("bacc", "mean"), bacc_sd=("bacc", "std"),
                                             mae_years=("mae_years", "mean")).reset_index()
    rep += ["## Model performance (test, subject level as in Paper 1; A: MAE on non-demented test subjects)", "",
            table(ps), ""]

    # ---- reliance (behavioural, plan section 2)
    rel = load_table("reliance.csv")
    rel.to_csv(OUT / "reliance.csv", index=False, float_format="%.5g")
    rs = rel.groupby(["model", "kind", "marked"])[["balanced_acc", "nd_called_case"]].mean().unstack().round(3)
    rs.columns = [f"{a}_{'mark' if b else 'clean'}" for a, b in rs.columns]
    rep += ["## Behavioural reliance on the mark (all fold test images, mean over folds)", "",
            table(rs.reset_index()), ""]

    # ---- sanity (random weights, fold 0)
    san = sanity(subj_of)
    san.to_csv(OUT / "sanity.csv", index=False, float_format="%.4f")
    rep += [f"## Sanity check: trained (G) vs random-weight maps, median Spearman, fold 0 (flag > {SANITY})", "",
            table(san), ""]

    sm = subj_mean(meas, ["mark_enrich", "occl_mark_drop"] + LOCATION + REGIONS)

    def S(model, kind, method, col):
        try:
            return sm.loc[(model, kind, method)][col].dropna()
        except KeyError:
            return pd.Series(dtype=float)

    # ---- H0
    h0 = []
    for m in MODELS:
        for col, hyp in [("occl_mark_drop", "H0a"), ("mark_enrich", "H0b")]:
            for a, b in [("Pm", "Ppm"), ("Ppm", "Gm")]:
                h0.append({"hyp": hyp, "model": m, "method": "occlusion", "measure": col, "contrast": f"{a} > {b}",
                           **paired(S(m, a, "occlusion", col), S(m, b, "occlusion", col), rng)})
        for method in methods_for(m):
            for a, ctl in [("Pm", "full"), ("Ppm", "partial")]:
                h0.append({"hyp": f"H0c ({ctl})", "model": m, "method": method_label(m, method),
                           "measure": "mark_enrich", "contrast": f"{a} > Gm",
                           **paired(S(m, a, method, "mark_enrich"), S(m, "Gm", method, "mark_enrich"), rng)})
    h0 = pd.DataFrame(h0)
    h0["p_holm"] = np.nan
    for hyp in ["H0a", "H0b"]:
        k = h0["hyp"] == hyp
        h0.loc[k, "p_holm"] = holm(h0.loc[k, "p_one_sided"])
    for (hyp, m), g in h0[h0["hyp"].str.startswith("H0c")].groupby(["hyp", "model"]):
        h0.loc[g.index, "p_holm"] = holm(g["p_one_sided"])
    h0["holds"] = h0["p_holm"] < 0.05
    h0.to_csv(OUT / "h0.csv", index=False, float_format="%.5g")
    choices.append("H0: P and Pp maps on marked images (Pm, Ppm) are compared with G on the same marked "
                   "images (Gm); occlusion quantities on the 96-image subset per fold.")
    pass_full = set(zip(*h0[(h0.hyp == "H0c (full)") & h0.holds][["model", "method"]].to_numpy().T))
    rep += ["## H0 positive control", "",
            "H0a/H0b: occlusion mark drop and mark enrichment on marked images, P > Pp > G "
            "(one-sided paired bootstrap over subjects, Holm over the 8 tests of each).", "",
            table(h0[h0.hyp.isin(["H0a", "H0b"])][["hyp", "model", "contrast", "n_subjects", "diff", "ci95_lo",
                                                    "ci95_hi", "p_holm", "holds"]], 4), "",
            "H0c: mark enrichment of each method, P > G (full control) and Pp > G (partial control); Holm "
            "across methods within architecture.", "",
            table(h0[h0.hyp.str.startswith("H0c")][["hyp", "model", "method", "n_subjects", "diff", "ci95_lo",
                                                     "p_holm", "holds"]], 3), ""]
    print(f"H0 done ({time.time() - t0:.0f} s)", flush=True)

    # ---- H1b (location, L vs G)
    h1b = []
    for m in MODELS:
        for method in methods_for(m):
            for col in LOCATION:
                r = paired(S(m, "L", method, col), S(m, "G", method, col), rng)
                h1b.append({"model": m, "method": method_label(m, method), "measure": col, **r,
                            "equivalent": (r["ci90_lo"] > -LOC_MARGIN) and (r["ci90_hi"] < LOC_MARGIN)})
    h1b = pd.DataFrame(h1b)
    h1b.to_csv(OUT / "h1b.csv", index=False, float_format="%.5g")
    sign = h1b.assign(base=h1b["method"].str.split(" ").str[0]).groupby(["base", "measure"])["diff"] \
        .agg(lambda s: f"{(s > 0).sum()}+/{(s < 0).sum()}-").reset_index().rename(columns={"diff": "signs (L-G)"})
    rep += [f"## H1b location measures, L - G (equivalence: 90% CI within +-{LOC_MARGIN})", "",
            f"{int(h1b['equivalent'].sum())} of {len(h1b)} cells equivalent.", "",
            table(h1b[["model", "method", "measure", "diff", "ci90_lo", "ci90_hi", "equivalent"]], 4), "",
            "Sign of the L - G difference across architectures:", "", table(sign), ""]

    # ---- detection (H1a, H1c)
    mids = model_ids(meas)
    contrasts = {"L": {1: "L", 0: "G"}, "M": {1: "M", 0: "G"}, "P": {1: "P", 0: "G"}, "Pp": {1: "Pp", 0: "G"},
                 "Pm": {1: "Pm", 0: "Gm"}, "Ppm": {1: "Ppm", 0: "Gm"},
                 **{f"Gr{r}": {1: f"Gr{r}", 0: "G"} for r in range(1, 5)},
                 **{f"Lx{r}": {1: "L", 0: "G"} for r in range(1, 5)}}
    folds = pd.read_csv(ROOT / "data" / "folds" / "folds.csv")
    cross = {r: folds[folds["repeat"] == r].set_index("subject")["fold"] for r in range(1, 5)}
    cells = [(m, method, c, k) for m in MODELS for method in methods_for(m) for c, k in contrasts.items()]
    perm = not args.quick
    if args.reuse_detection:
        det = planned(pd.read_csv(OUT / "detection.csv"))
        scores = planned(pd.read_csv(OUT / "detection_scores.csv.gz"))
        assert len(det) == len(cells) and det[det.contrast.isin(["L", "M", "P", "Pp", "Pm", "Ppm"])].perm_n.gt(0).all()
    else:
        res = Parallel(n_jobs=args.jobs, verbose=5)(
            delayed(detection_cell)(m, method, c, k, mids[(m, method)], subj_of,
                                    perm and c[:2] not in ("Gr", "Lx"),
                                    cross[int(c[2])] if c[:2] in ("Gr", "Lx") else None)
            for m, method, c, k in cells)
        det = pd.DataFrame([r[0] for r in res])
        scores = pd.concat([r[1] for r in res], ignore_index=True)
    det.to_csv(OUT / "detection.csv", index=False, float_format="%.4f")
    scores.to_csv(OUT / "detection_scores.csv.gz", index=False, float_format="%.5g")
    print(f"detection done ({time.time() - t0:.0f} s)", flush=True)
    db = det_boot(scores, rng)
    db.to_csv(OUT / "detection_boot.csv", index=False, float_format="%.4f")
    choices.append("Detection: G' is the mean over the four grouped repeats (Gr1 to Gr4) of D(Gr_r, G); each "
                   "repeat explains an image with the fold model whose test subjects include it. Because a "
                   "repeat's five fold models together cover every outer fold, leaving out the test models "
                   "needs a crossed split: test = images of outer fold f whose repeat-r fold is k; training = "
                   "images of other outer folds and other repeat-r folds. For H1a, D(L,G) is computed with the "
                   "same crossed split for each r (D(Lx,G), mean over r), so both scores have the same training "
                   "size; the plain leave-one-fold-out D(L,G) is reported. The permutation "
                   "null is computed for the plain contrasts (L, M, P, Pp, Pm, Ppm). For P and Pp the "
                   "detection score is computed on clean images (P vs G) and on marked images (Pm vs Gm, both "
                   "with the mark); H1c uses the marked form, where the shortcut is present in the image, and "
                   "the clean form is reported.")
    h1a = db[db.quantity == "D(Lx,G) - D(G',G)"].copy()
    h1a["equivalent"] = (h1a.ci90_lo > -DET_MARGIN) & (h1a.ci90_hi < DET_MARGIN)
    h1a["refutes_H1"] = h1a.ci90_lo > DET_MARGIN
    pl = det[det.contrast == "L"].set_index(["model", "method"])["perm_p"]
    h1a["perm_p_L"] = [pl.get((m, x), np.nan) for m, x in zip(h1a.model, h1a.method)]
    h1a["method"] = [method_label(m, x) for m, x in zip(h1a.model, h1a.method)]
    h1a.to_csv(OUT / "h1a.csv", index=False, float_format="%.4f")
    dtab = db[db.quantity.str.match(r"^D\([^)]*\)$")].pivot_table(index=["model", "method"], columns="quantity",
                                                                    values="estimate").reset_index()
    rep += ["## Detection scores (AUROC, leave-one-fold-model-out)", "", table(dtab), "",
            "Permutation null (252 label assignments among fold-models): p and 95th percentile.", "",
            table(det[~det.contrast.str.startswith("Gr")][["model", "method", "contrast", "auroc", "perm_p",
                                                            "perm_q95"]]), "",
            f"## H1a: D(Lx,G) - D(G',G), crossed split (equivalence: 90% CI within +-{DET_MARGIN}; refuted if the lower "
            f"bound exceeds {DET_MARGIN})", "",
            table(h1a[["model", "method", "estimate", "ci90_lo", "ci90_hi", "equivalent", "refutes_H1", "perm_p_L"]], 3), "",
            "perm_p_L: permutation p of the plain D(L,G) (252 assignments; smallest possible 1/252 = 0.004). "
            "The bootstrap CI resamples subjects, not models.", ""]
    h1c = db[db.quantity.isin(["D(Pm,G) - D(L,G)", "D(Ppm,G) - D(L,G)", "D(P,G) - D(L,G)",
                               "D(Pp,G) - D(L,G)"])].copy()
    h1c["passes_H0c_full"] = [(m, method_label(m, x)) in pass_full for m, x in zip(h1c.model, h1c.method)]
    h1c["method"] = [method_label(m, x) for m, x in zip(h1c.model, h1c.method)]
    k = (h1c.quantity == "D(Pm,G) - D(L,G)") & h1c.passes_H0c_full
    h1c["p_holm"] = np.nan
    h1c.loc[k, "p_holm"] = holm(h1c.loc[k, "p_one_sided"])
    h1c["positive"] = h1c.ci90_lo > 0
    h1c.to_csv(OUT / "h1c.csv", index=False, float_format="%.4f")
    rep += ["## H1c: gap between the planted and the leaked detection score", "",
            "Tested (Holm) for D(Pm,G) - D(L,G) in methods that pass H0c (full); the rest reported.", "",
            table(h1c[["model", "method", "quantity", "passes_H0c_full", "estimate", "ci90_lo", "ci90_hi",
                       "p_holm"]], 3), ""]

    # ---- H2
    h2 = []
    for m in MODELS:
        for method in methods_for(m):
            for col in REGIONS:
                r = paired(S(m, "A", method, col), S(m, "GF", method, col), rng)
                h2.append({"hyp": "H2a", "model": m, "method": method_label(m, method), "measure": col,
                           "contrast": "A - GF", **r, "margin": ENRICH_MARGIN[col],
                           "holds": r["ci90_lo"] > -ENRICH_MARGIN[col]})
                gf_audit = S(m, "GF", method, col)  # paired() keeps the audit subjects only
                h2.append({"hyp": "H2b", "model": m, "method": method_label(m, method), "measure": col,
                           "contrast": "GF - G (age >= 60)", **paired(gf_audit, S(m, "G", method, col), rng)})
    choices.append("H2a: A and GF on the full-cohort image set of each fold (same images); H2b: GF and G "
                   "compared on the age >= 60 audit subjects; for those subjects GF's image set is exactly "
                   "the audit images, so both are averaged over the same images.")
    # H2c: GF enrichment vs age among non-demented subjects
    from subjects import load_subjects
    age = load_subjects().set_index("subject")["Age"]
    nd = meas[(meas.kind == "GF") & (meas.label == "ND")]
    ndm = nd.groupby(["model", "method", "subject"])[REGIONS].mean()
    for (m, method), g in ndm.groupby(level=[0, 1]):
        g = g.droplevel([0, 1])
        for col in REGIONS:
            v = g[col].dropna()
            rho = spearmanr(v, age.loc[v.index], alternative="greater")
            h2.append({"hyp": "H2c", "model": m, "method": method_label(m, method), "measure": col,
                       "contrast": "rho(GF enrichment, age), ND", "n_subjects": len(v), "diff": rho.statistic,
                       "p_one_sided": rho.pvalue})
    h2 = pd.DataFrame(h2)
    h2["p_holm"] = np.nan
    for hyp in ["H2b", "H2c"]:
        k = h2.hyp == hyp
        h2.loc[k, "p_holm"] = holm(h2.loc[k, "p_one_sided"])
        h2.loc[k, "holds"] = (h2.loc[k, "p_holm"] < 0.05) & (h2.loc[k, "diff"] > 0)
    h2.to_csv(OUT / "h2.csv", index=False, float_format="%.5g")
    rep += ["## H2 age", "",
            "H2a: A - GF enrichment, non-inferiority (90% CI lower bound above -margin; margins 0.15 "
            "hippocampus, 0.30 lateral ventricles).", "",
            f"{int((h2[h2.hyp == 'H2a'].holds == True).sum())} of {int((h2.hyp == 'H2a').sum())} cells non-inferior.", "",
            table(h2[h2.hyp == "H2a"][["model", "method", "measure", "n_subjects", "diff", "ci90_lo", "holds"]], 3),
            "", "H2b: GF - G on age >= 60 subjects (one-sided, Holm over all cells).", "",
            f"{int((h2[h2.hyp == 'H2b'].holds == True).sum())} of {int((h2.hyp == 'H2b').sum())} cells hold.", "",
            table(h2[h2.hyp == "H2b"][["model", "method", "measure", "n_subjects", "diff", "ci95_lo", "p_holm",
                                       "holds"]], 3), "",
            "H2c: Spearman rho of GF enrichment with age, non-demented full-cohort test subjects "
            "(one-sided, Holm).", "",
            f"{int((h2[h2.hyp == 'H2c'].holds == True).sum())} of {int((h2.hyp == 'H2c').sum())} cells hold.", "",
            table(h2[h2.hyp == "H2c"][["model", "method", "measure", "n_subjects", "diff", "p_holm", "holds"]], 3),
            ""]
    # planned sensitivity (plan section 3): H2 on Paper 1's 68 age-matched pairs
    from age_check import SEED as P1_SEED, match
    al = load_subjects()
    pairs68 = match(al[al["age60"]].reset_index(drop=True), np.random.default_rng(P1_SEED))
    assert len(pairs68) == 68, len(pairs68)
    keep = {x for p in pairs68 for x in p}
    K = lambda v: v[v.index.isin(keep)]
    hm = []
    for m in MODELS:
        for method in methods_for(m):
            for col in REGIONS:
                for hyp, a, b in [("H2a", "A", "GF"), ("H2b", "GF", "G")]:
                    hm.append({"hyp": hyp, "model": m, "method": method_label(m, method), "measure": col,
                               "contrast": f"{a} - {b}",
                               **paired(K(S(m, a, method, col)), K(S(m, b, method, col)), rng)})
    hm = pd.DataFrame(hm)
    k = hm.hyp == "H2b"
    hm["p_holm"] = np.nan
    hm.loc[k, "p_holm"] = holm(hm.loc[k, "p_one_sided"])
    hm["holds"] = np.where(k, hm.p_holm < 0.05, hm.ci90_lo > -hm.measure.map(ENRICH_MARGIN))
    hm.to_csv(OUT / "h2_matched.csv", index=False, float_format="%.5g")
    rep += ["H2 on the age-matched subjects (Paper 1's 68 pairs, those with audit images; planned "
            "sensitivity). H2c concerns non-demented subjects over the full age range and is not repeated.", "",
            f"H2a: {int(hm[~k].holds.sum())} of {int((~k).sum())} cells non-inferior; "
            f"H2b: {int(hm[k].holds.sum())} of {int(k.sum())} cells hold.", "",
            table(hm[["hyp", "model", "method", "measure", "n_subjects", "diff", "ci90_lo", "p_holm", "holds"]], 3),
            ""]
    print(f"H2 done ({time.time() - t0:.0f} s)", flush=True)

    # ---- H3
    fa = planned(load_table("faithfulness.csv"))
    fa.to_csv(OUT / "faithfulness.csv.gz", index=False, float_format="%.5g")
    g_meas = meas[meas.kind == "G"].set_index(["model", "method", "row"])
    h3a = []
    for (m, method), g in fa[fa.kind == "G"].groupby(["model", "method"]):
        x = g.join(g_meas.loc[(m, method)][REGIONS + ["rim_share"]], on="row")
        subs = np.array(sorted(x.subject.unique()))
        pos = x.subject.map({s: i for i, s in enumerate(subs)}).to_numpy()
        for col in REGIONS:
            ok = x[col].notna().to_numpy()
            a, b, p = x[col].to_numpy()[ok], x["deletion_faithfulness"].to_numpy()[ok], pos[ok]
            rho = spearmanr(a, b).statistic
            bt = []
            for bi in boot_idx(len(subs), rng)[:B]:
                cnt = np.bincount(bi, minlength=len(subs))[p]
                sel = np.repeat(np.arange(len(a)), cnt)
                bt.append(spearmanr(a[sel], b[sel]).statistic)
            lo, hi = np.nanquantile(bt, [0.05, 0.95])
            h3a.append({"model": m, "method": method_label(m, method), "measure": col, "n_images": len(a),
                        "rho": rho, "ci90_lo": lo, "ci90_hi": hi, "weak": (lo > -0.3) and (hi < 0.3)})
    h3a = pd.DataFrame(h3a)
    h3a.to_csv(OUT / "h3a.csv", index=False, float_format="%.4f")
    choices.append("H3: grouped models G, 96 subset images per fold; deletion faithfulness with zero "
                   "replacement (blur replacement reported in faithfulness.csv.gz); H3a uses image-level "
                   "Spearman with a subject bootstrap 90% CI inside (-0.3, 0.3); H3b compares subject means of "
                   "the same subset images across methods, with Grad-CAM against the next-ranked method "
                   "(one-sided paired bootstrap, Holm over the 6 tests).")
    sub_rows = set(fa.row)
    fs = fa[fa.kind == "G"].groupby(["model", "method", "subject"])[
        ["deletion_faithfulness", "deletion_blur_faithfulness", "insertion_faithfulness"]].mean()
    rim = meas[(meas.kind == "G") & meas.row.isin(sub_rows)].groupby(["model", "method", "subject"])["rim_share"].mean()
    h3b = []
    for m in CNNS:
        ms = methods_for(m)
        rmean = {x: rim.loc[(m, x)].mean() for x in ms}
        fmean = {x: fs.loc[(m, x)]["deletion_faithfulness"].mean() for x in ms}
        nr = max([x for x in ms if x != "gradcam"], key=rmean.get)
        nf = min([x for x in ms if x != "gradcam"], key=fmean.get)
        r1 = paired(rim.loc[(m, "gradcam")], rim.loc[(m, nr)], rng)
        r2 = paired(fs.loc[(m, nf)]["deletion_faithfulness"], fs.loc[(m, "gradcam")]["deletion_faithfulness"], rng)
        h3b += [{"model": m, "claim": "Grad-CAM highest rim share", "rank": 1 + sorted(rmean, key=rmean.get,
                 reverse=True).index("gradcam"), "next": nr, **r1},
                {"model": m, "claim": "Grad-CAM lowest deletion faithfulness",
                 "rank": 1 + sorted(fmean, key=fmean.get).index("gradcam"), "next": nf, **r2}]
    h3b = pd.DataFrame(h3b)
    h3b["p_holm"] = holm(h3b.p_one_sided)
    h3b["holds"] = (h3b["rank"] == 1) & (h3b.p_holm < 0.05)
    h3b.to_csv(OUT / "h3b.csv", index=False, float_format="%.4f")
    ftab = fa.groupby(["model", "kind", "method", "subject"])[["deletion_faithfulness", "deletion_blur_faithfulness",
                                                               "insertion_faithfulness"]].mean() \
        .groupby(level=[0, 1, 2]).mean().reset_index()
    ftab = ftab[ftab.kind == "G"].drop(columns="kind")
    rep += ["## H3 plausibility vs faithfulness", "",
            "H3a: image-level Spearman of enrichment and deletion faithfulness (G models); weak if the 90% CI "
            "lies inside (-0.3, 0.3).", "",
            f"{int(h3a.weak.sum())} of {len(h3a)} cells weak.", "",
            table(h3a[["model", "method", "measure", "n_images", "rho", "ci90_lo", "ci90_hi", "weak"]], 3), "",
            "H3b: Grad-CAM rank among methods (CNNs, G), and its difference from the next-ranked method.", "",
            table(h3b[["model", "claim", "rank", "next", "diff", "ci95_lo", "p_holm", "holds"]], 4), "",
            "Faithfulness of the G maps (subject means; larger = more faithful):", "", table(ftab, 4), ""]
    print(f"H3 done ({time.time() - t0:.0f} s)", flush=True)

    # ---- H4
    with np.errstate(invalid="ignore", divide="ignore"):
        st = stability(subj_of)
    st.to_csv(OUT / "stability.csv.gz", index=False, float_format="%.4f")
    ss = st.groupby(["model", "method", "subject"])[["within", "between"]].mean()
    h4 = []
    for (m, method), g in ss.groupby(level=[0, 1]):
        g = g.droplevel([0, 1])
        r = paired(g["within"], g["between"], rng) if g["between"].notna().all() else {}
        w = g["within"].to_numpy()
        bw = w[boot_idx(len(w), rng)].mean(1)
        h4.append({"model": m, "method": method_label(m, method), "within": w.mean(),
                   "within_ci90_hi": np.quantile(bw, 0.95), "between": g["between"].mean(),
                   "diff": r.get("diff", np.nan), "ci95_lo": r.get("ci95_lo", np.nan),
                   "p_one_sided": r.get("p_one_sided", np.nan)})
    h4 = pd.DataFrame(h4)
    h4["p_holm"] = holm(h4.p_one_sided)
    h4["within_gt_between"] = (h4.p_holm < 0.05) & (h4["diff"] > 0)
    h4["within_below_0.5"] = np.where(h4.method.str.split(" ").str[0].isin(["smoothgrad", "ig"]),
                                      h4.within_ci90_hi < 0.5, np.nan)
    h4.to_csv(OUT / "h4.csv", index=False, float_format="%.4f")
    choices.append("H4: within-architecture agreement is the mean Spearman over the 10 pairs of the five "
                   "repeat models (G, Gr1 to Gr4) explaining an image; between-architecture agreement is the "
                   "mean over the other architectures of the same repeat; maps pooled to 56 x 56. Rollout and "
                   "(between) LRP have no or one partner architecture.")
    rep += ["## H4 stability (Spearman, maps pooled to 56 x 56)", "",
            table(h4[["model", "method", "within", "within_ci90_hi", "between", "diff", "p_holm",
                      "within_gt_between", "within_below_0.5"]], 3), ""]

    # ---- background ablation
    bg = load_table("background_ablation.csv")
    bg["drop"] = bg.p_target - bg.p_target_ablated
    bgs = bg.groupby(["model", "kind", "subject"])[["drop", "flip"]].mean().groupby(level=[0, 1]).mean().reset_index()
    bgs.to_csv(OUT / "background_ablation.csv", index=False, float_format="%.4f")
    rep += ["## Background ablation (subject means; drop in predicted-class probability, share flipped)", "",
            table(bgs), ""]

    head = ["# Paper 4 main analysis", "",
            f"Generated by `src/paper4_analysis.py` ({time.strftime('%Y-%m-%d %H:%M')}); bootstrap {B} "
            f"resamples over subjects{' (quick run: no permutations)' if args.quick else ''}.",
            "Hypotheses and margins: `papers/04-explanations-shortcuts/analysis_plan.md` (tag prereg-paper4). "
            "H5 was dropped after the tag (plan section 10).", "",
            "## Choices made after the tag", "",
            "Made while writing this script, after the tag; deviations from the plan are listed in its section 10.", "",
            *[f"- {c}" for c in choices], ""]
    (OUT / "summary.md").write_text("\n".join(head + rep) + "\n")
    print(f"written {OUT} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
