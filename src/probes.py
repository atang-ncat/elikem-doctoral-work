"""Linear probes on frozen-encoder features (Paper 3, design.md §3).

Conditions
  P    subject probe: one vector per subject = mean embedding over all of its
       slices and scan runs
  PB   age, nWBV, eTIV + the first k principal components of the subject
       embedding (k in {4, 8, 16, 32}; scaler and PCA fitted on training
       subjects only, inside the pipeline)
  S    slice probe: one vector per slice, subject-grouped inner CV; subject
       score = mean of slice logits (as in Paper 1)
  L    leaked slice probe: as S, on Paper 1's image-level random folds
       (src/data.py split(..., "leaked")), with image-level inner CV
  R    scan-level split (post hoc, design.md §9.1 A2): as L, but the unit
       assigned to folds is a scan (one repeat run within a session), so all
       slices of a run stay together while a person's runs fall on both
       sides; inner CV grouped by run

Encoder pixels_56 (post hoc, A3): the raw-pixel reference of M2. Under P it
gets standardise -> PCA (k in K_GRID) -> the P classifier, k and C chosen
jointly by the inner CV as for PB; under PB it is used exactly as an embedding.

Classifier (all conditions): standardise, then multinomial L2 logistic
regression with balanced class weights; C in {1e-4, 1e-3, 0.01, 0.1, 1}
(jointly with k for PB), chosen by inner 5-fold CV on the training data
(macro-F1). Trained on ND / VMD / MD only; Moderate subjects in the test
fold are predicted and scored only as cases. The outer folds and cohorts
are Paper 1's (data/folds/folds.csv, 5 x 5; age60 and full).

Output per (condition, cohort, encoder): runs/paper3/<cond>/<cohort>/<encoder>/
  r<k>.csv  out-of-fold subject probabilities for CV repeat k
            (subject, ND, VMD, MD), every subject in the cohort
  info.json chosen hyperparameters per fold; for S and L also slice accuracy

Usage: python src/probes.py --cond P [--encoders clip dinov2 ...] [--cohorts age60 full] [--jobs 25]
"""

import argparse
import json
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import log_softmax, softmax
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from data import FOLDS, LABELS, load_index, split
from subjects import ROOT, load_subjects

FEATURES = ROOT / "data" / "features"
OUT = ROOT / "runs" / "paper3"
ENCODERS = ["resnet18", "vit_b_16", "clip", "biomedclip", "dinov2"]
CLASSES = ["ND", "VMD", "MD"]
C_GRID = [1e-4, 1e-3, 0.01, 0.1, 1]
K_GRID = [4, 8, 16, 32]
BASE = ["Age", "nWBV", "eTIV"]
SEED = 20261105


def lr():
    return LogisticRegression(class_weight="balanced", max_iter=5000)


def model_for(cond, n_emb=None, pca=False):
    if cond == "P" and pca:
        pipe = Pipeline([("scale", StandardScaler()), ("pca", PCA(random_state=SEED)),
                         ("scale2", StandardScaler()), ("lr", lr())])
        return pipe, {"pca__n_components": K_GRID, "lr__C": C_GRID}
    if cond == "PB":
        pre = ColumnTransformer([
            ("base", "passthrough", list(range(len(BASE)))),
            ("emb", make_pipeline(StandardScaler(), PCA(random_state=SEED)),
             list(range(len(BASE), len(BASE) + n_emb))),
        ])
        pipe = Pipeline([("pre", pre), ("scale", StandardScaler()), ("lr", lr())])
        grid = {"pre__emb__pca__n_components": K_GRID, "lr__C": C_GRID}
    else:
        pipe = Pipeline([("scale", StandardScaler()), ("lr", lr())])
        grid = {"lr__C": C_GRID}
    return pipe, grid


def ordered_logits(model, X):
    """Class log-probabilities in CLASSES order (a class absent from training gets -inf)."""
    lp = model.predict_log_proba(X)
    cols = list(model.classes_)
    return np.column_stack([lp[:, cols.index(c)] if c in cols else np.full(len(X), -np.inf)
                            for c in CLASSES])


def scan_split(idx, cohort, rep, fold):
    """Condition R: runs (subject, session, repeat run) assigned to 5 folds at random per CV repeat."""
    rows = idx[(idx["present"] == 1) & ((cohort == "full") | idx["age60"])]
    unit = idx["subject"] + "_s" + idx["session"].astype(str) + "_r" + idx["repeat"].astype(str)
    units = np.sort(unit.unique())
    f_of = pd.Series(np.random.default_rng(SEED + 1000 * rep).integers(0, 5, len(units)), index=units)
    f = unit.map(f_of).loc[rows.index]
    test = rows[f == fold]
    train = rows[(f != fold) & (rows["label"] != "MOD")]
    return train, test, unit


def subject_fold(cond, cohort, rep, fold, subj, emb_subj, slices, feats, pca=False):
    """One outer fold. Returns (test-subject log-probabilities DataFrame, info dict)."""
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    in_cohort = subj["age60"] if cohort == "age60" else pd.Series(True, index=subj.index)
    info = {"repeat": rep, "fold": fold}

    if cond in ("P", "PB"):
        fold_of = subj[f"fold{rep}"]
        tr = in_cohort & (fold_of != fold) & (subj["label"] != "MOD")
        te = in_cohort & (fold_of == fold)
        X = emb_subj if cond == "P" else np.hstack([subj[BASE].to_numpy(float), emb_subj])
        pipe, grid = model_for(cond, emb_subj.shape[1], pca)
        inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
        gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=inner, n_jobs=1)
        gs.fit(X[tr.to_numpy()], subj.loc[tr, "label"])
        info["best"] = {k.split("__")[-1]: v for k, v in gs.best_params_.items()}
        lp = ordered_logits(gs.best_estimator_, X[te.to_numpy()])
        return pd.DataFrame(lp, index=subj.index[te], columns=CLASSES), info

    # Slice conditions: rows of the image index.
    if cond == "R":
        train, test, unit = scan_split(slices, cohort, rep, fold)
    else:
        protocol = "grouped" if cond == "S" else "leaked"
        train, val, test = split(slices, protocol, cohort, rep, fold)
        train = pd.concat([train, val])  # the inner CV below replaces the early-stopping split
    pipe, grid = model_for(cond)
    if cond == "S":
        inner = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
        groups = train["subject"].to_numpy()
    elif cond == "R":
        inner = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
        groups = unit.loc[train.index].to_numpy()
    else:
        inner, groups = StratifiedKFold(5, shuffle=True, random_state=SEED), None
    gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=inner, n_jobs=1)
    gs.fit(feats[train.index.to_numpy()], train["label"], groups=groups)
    info["best"] = {"C": gs.best_params_["lr__C"]}
    lp = ordered_logits(gs.best_estimator_, feats[test.index.to_numpy()])
    keep = test["label"].isin(CLASSES).to_numpy()
    info["slice_acc"] = float((lp[keep].argmax(1) == test.loc[keep, "label"].map(LABELS)).mean())
    info["n_train_slices"], info["n_test_slices"] = len(train), len(test)
    # Slice logits; main() pools them per subject over the folds of a repeat
    # (Paper 1, src/aggregate.py). Under L a subject's slices fall in several
    # test folds; under S in one, so pooling equals the per-fold mean.
    df = pd.DataFrame(lp, columns=CLASSES)
    df["subject"] = test["subject"].to_numpy()
    return df, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=["P", "PB", "S", "L", "R"])
    ap.add_argument("--encoders", nargs="+", default=ENCODERS)
    ap.add_argument("--cohorts", nargs="+", default=["age60", "full"])
    ap.add_argument("--jobs", type=int, default=25)
    args = ap.parse_args()

    idx, meta = load_index()
    subj = load_subjects().set_index("subject")
    folds = pd.read_csv(FOLDS)
    for r, fr in folds.groupby("repeat"):
        subj[f"fold{r}"] = fr.set_index("subject")["fold"].reindex(subj.index)
    assert subj[[f"fold{r}" for r in range(5)]].notna().all().all()

    for enc in args.encoders:
        info_f = json.loads((FEATURES / f"{enc}.json").read_text())
        assert info_f["inventory_sha256"] == meta["inventory_sha256"], "features not aligned"
        feats = np.load(FEATURES / f"{enc}.npy").astype(np.float32)
        emb = pd.DataFrame(feats).groupby(idx["subject"].to_numpy()).mean()
        emb_subj = emb.reindex(subj.index).to_numpy()
        for cohort in args.cohorts:
            if (OUT / args.cond / cohort / enc / "info.json").exists():
                print(f"{args.cond}/{cohort}/{enc}: exists, skipped", flush=True)
                continue
            jobs = [(r, f) for r in range(5) for f in range(5)]
            res = Parallel(n_jobs=args.jobs)(
                delayed(subject_fold)(args.cond, cohort, r, f, subj, emb_subj, idx, feats,
                                      pca=(enc == "pixels_56"))
                for r, f in jobs)
            out = OUT / args.cond / cohort / enc
            out.mkdir(parents=True, exist_ok=True)
            infos = []
            for r in range(5):
                parts = [res[i][0] for i, (rr, _) in enumerate(jobs) if rr == r]
                if args.cond in ("S", "L", "R"):
                    # Subject score = mean of all its out-of-fold slice logits (Paper 1).
                    mean = pd.concat(parts).groupby("subject")[CLASSES].mean()
                    parts = [pd.DataFrame(log_softmax(mean.to_numpy(), axis=1),
                                          index=mean.index, columns=CLASSES)]
                lp = pd.concat(parts).sort_index()
                assert not lp.index.duplicated().any()
                p = pd.DataFrame(softmax(lp.to_numpy(), axis=1), index=lp.index, columns=CLASSES)
                p.rename_axis("subject").to_csv(out / f"r{r}.csv", float_format="%.6f",
                                                lineterminator="\n")
            infos = [i for _, i in res]
            (out / "info.json").write_text(json.dumps(
                {"cond": args.cond, "cohort": cohort, "encoder": enc,
                 "features_sha256": info_f["features_sha256"], "folds": infos}, indent=1) + "\n")
            msg = f"{args.cond}/{cohort}/{enc}: n_subjects={len(p)}"
            if args.cond in ("S", "L", "R"):
                msg += f"  slice_acc={np.mean([i['slice_acc'] for i in infos]):.3f}"
            print(msg, flush=True)


if __name__ == "__main__":
    main()
