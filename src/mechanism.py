"""Paper 3 mechanism and error-overlap analyses (design.md §5: M1, M2, Q4).

M1  Age in the features. Ridge regression from the subject embedding to age,
    Non-Demented subjects only, on the Paper 1 subject folds (5 x 5); alpha by
    inner CV (RidgeCV). Out-of-fold R^2 and MAE, mean over repeats. Full
    cohort (ages 18-94) and age >= 60.
M2  Identity in the features. Query: every slice of a subject's first
    session, first scan run. Gallery: every other slice at the same slice
    index that is not a first-session first-run slice (so each query subject
    has its own other runs in the gallery, and every other subject has theirs).
    Top-1 rate at which the cosine nearest neighbour belongs to the same
    participant. Chance is about 1 / number of subjects. A raw-pixel reference
    (cache image block-averaged to 56 x 56, z-scored in the head) is reported
    alongside, as context.
Q4  Very Mild error overlap, age >= 60 (primary) and full. For each Very Mild
    subject and model, the miss rate over the 5 repeats (3-class prediction
    not VMD); missed = rate >= 0.5. Cohen's kappa between models' missed
    indicators; subjects missed by every model; age, MMSE and nWBV of
    always-missed vs sometimes-caught subjects (descriptive).

Usage: python src/mechanism.py -> reports/paper3/mechanism.md, m1.csv, m2.csv, q4_*.csv
"""

import json

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeCV
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import baselines as B
from data import FOLDS, load_index, open_cache
from paired import MODELS as FINETUNED, model_per_repeat
from paper3_eval import REP
from probes import ENCODERS, FEATURES, OUT as RUNS3
from subjects import load_subjects

ALPHAS = np.logspace(-2, 5, 15)


def m1(feats_by_enc, idx, subj, folds):
    rows = []
    for enc, feats in feats_by_enc.items():
        emb = pd.DataFrame(feats).groupby(idx["subject"].to_numpy()).mean().reindex(subj.index)
        for cohort in ["full", "age60"]:
            keep = (subj["label"] == "ND") & (subj["age60"] if cohort == "age60" else True)
            X, y = emb[keep].to_numpy(), subj.loc[keep, "Age"].to_numpy(float)
            r2s, maes = [], []
            for r, fr in folds.groupby("repeat"):
                f = subj.loc[keep].index.map(fr.set_index("subject")["fold"]).to_numpy()
                pred = np.empty(len(y))
                for k in range(5):
                    tr, te = f != k, f == k
                    m = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(X[tr], y[tr])
                    pred[te] = m.predict(X[te])
                r2s.append(r2_score(y, pred))
                maes.append(mean_absolute_error(y, pred))
            rows.append({"encoder": enc, "cohort": cohort, "n": int(keep.sum()),
                         "age_sd": y.std(ddof=1), "r2": np.mean(r2s), "r2_sd": np.std(r2s, ddof=1),
                         "mae": np.mean(maes)})
    return pd.DataFrame(rows)


def pixels(idx, meta):
    cache = open_cache(meta)
    out = np.empty((len(idx), 56 * 56), np.float32)
    for i in range(0, len(idx), 4096):
        x = torch.from_numpy(np.asarray(cache[i:i + 4096])).float()
        m = x > 0
        n = m.sum((1, 2), keepdim=True).clamp_min(1)
        mu = (x * m).sum((1, 2), keepdim=True) / n
        sd = (((x - mu) * m) ** 2).sum((1, 2), keepdim=True).div(n).sqrt().clamp_min(1e-3)
        z = torch.where(m, (x - mu) / sd, torch.zeros_like(x))
        out[i:i + len(x)] = torch.nn.functional.avg_pool2d(z[:, None], 4).flatten(1).numpy()
    return out


def m2(feats_by_enc, idx, device="cuda:0"):
    first = (idx["session"] == 1) & (idx["repeat"] == 1)
    subjects = idx["subject"].to_numpy()
    rows = []
    for enc, feats in feats_by_enc.items():
        f = torch.from_numpy(np.asarray(feats, np.float32)).to(device)
        f = f / f.norm(dim=1, keepdim=True)
        hits, n = 0, 0
        for s, g in idx.groupby("slice"):
            q = g.index[first[g.index]].to_numpy()
            gal = g.index[~first[g.index]].to_numpy()
            nn = (f[q] @ f[gal].T).argmax(1).cpu().numpy()
            hits += int((subjects[gal[nn]] == subjects[q]).sum())
            n += len(q)
        rows.append({"encoder": enc, "top1_same_person": hits / n, "n_queries": n,
                     "chance": 1 / idx["subject"].nunique()})
    return pd.DataFrame(rows)


def q4(subj, idx, cohort):
    df = B.load_subjects()
    folds = pd.read_csv(FOLDS)
    vmd = subj.index[(subj["label"] == "VMD") & (subj["age60"] if cohort == "age60" else True)]
    miss = {}
    # Baseline: per-repeat 3-class out-of-fold predictions.
    from paired import baseline_per_repeat
    reps = baseline_per_repeat(df, folds, "3class", cohort)
    miss["baseline"] = np.mean([r.reindex(vmd).to_numpy().argmax(1) != 1 for r in reps], axis=0)
    for m in FINETUNED:
        reps = model_per_repeat(cohort, m, idx)
        miss[f"ft_{m}"] = np.mean([r.reindex(vmd)[["ND", "VMD", "MD"]].to_numpy().argmax(1) != 1
                                   for r in reps], axis=0)
    for enc in ENCODERS:
        reps = [pd.read_csv(RUNS3 / "P" / cohort / enc / f"r{r}.csv", index_col="subject") for r in range(5)]
        miss[f"P_{enc}"] = np.mean([r.reindex(vmd)[["ND", "VMD", "MD"]].to_numpy().argmax(1) != 1
                                    for r in reps], axis=0)
    rate = pd.DataFrame(miss, index=vmd)
    missed = rate >= 0.5
    kappa = pd.DataFrame(index=missed.columns, columns=missed.columns, dtype=float)
    for a in missed:
        for b in missed:
            kappa.loc[a, b] = cohen_kappa_score(missed[a], missed[b]) if missed[a].nunique() > 1 \
                and missed[b].nunique() > 1 else np.nan
    all_missed = missed.all(axis=1)
    g = subj.loc[vmd, ["Age", "MMSE", "nWBV"]].groupby(
        np.where(all_missed, "missed by every model", "caught by at least one"))
    desc = pd.DataFrame({"n": g.size()})
    for c, d in [("Age", 1), ("MMSE", 1), ("nWBV", 3)]:
        desc[c] = [f"{m:.{d}f} ± {s:.{d}f}" for m, s in zip(g[c].mean(), g[c].std())]
    desc.index.name = "Very Mild subjects"
    return rate, kappa, all_missed, desc


def main():
    REP.mkdir(parents=True, exist_ok=True)
    idx, meta = load_index()
    subj = load_subjects().set_index("subject")
    folds = pd.read_csv(FOLDS)
    feats = {enc: np.load(FEATURES / f"{enc}.npy").astype(np.float32) for enc in ENCODERS}

    r1 = m1(feats, idx, subj, folds)
    r1.to_csv(REP / "m1.csv", index=False, float_format="%.4f", lineterminator="\n")
    r2 = m2({**feats, "pixels_56": pixels(idx, meta)}, idx)
    r2.to_csv(REP / "m2.csv", index=False, float_format="%.4f", lineterminator="\n")

    lines = ["# Paper 3: mechanism and error overlap", "",
             "## M1: age from the subject embedding (Non-Demented subjects, out-of-fold ridge)", "",
             "| encoder | cohort | n | age SD | R² (mean ± SD over repeats) | MAE (years) |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.encoder} | {r.cohort} | {r.n} | {r.age_sd:.1f} | {r.r2:.3f} ± {r.r2_sd:.3f} | {r.mae:.1f} |"
              for r in r1.itertuples()]
    lines += ["", "## M2: identity retrieval (top-1 nearest neighbour is the same person)", "",
              f"Queries: first-session first-run slices (n = {r2.n_queries.iloc[0]}); gallery: all other "
              f"slices at the same index. Chance ≈ {r2.chance.iloc[0]:.4f}. `pixels_56` is a raw-image reference.", "",
              "| encoder | top-1 same person |", "|---|---|"]
    lines += [f"| {r.encoder} | {r.top1_same_person:.3f} |" for r in r2.itertuples()]
    for cohort in ["age60", "full"]:
        rate, kappa, all_missed, desc = q4(subj, idx, cohort)
        rate.to_csv(REP / f"q4_missrate_{cohort}.csv", float_format="%.2f", lineterminator="\n")
        kappa.to_csv(REP / f"q4_kappa_{cohort}.csv", float_format="%.3f", lineterminator="\n")
        k = kappa.to_numpy(float)
        off = k[~np.eye(len(k), dtype=bool)]
        pk = kappa.loc[[c for c in kappa.index if c.startswith("P_")],
                       [c for c in kappa.columns if c.startswith("ft_")]].to_numpy(float)
        lines += ["", f"## Q4: Very Mild misses, {cohort} cohort (n = {len(rate)} Very Mild subjects)", "",
                  "Share of Very Mild subjects missed (miss rate ≥ 0.5 over repeats):", "",
                  "| model | missed |", "|---|---|"]
        lines += [f"| {c} | {(rate[c] >= 0.5).mean():.2f} |" for c in rate.columns]
        lines += ["", f"Missed by every model (baseline, 4 fine-tuned, 5 probes): {int(all_missed.sum())} "
                  f"of {len(rate)}.",
                  f"Cohen's κ between missed indicators: all pairs median {np.nanmedian(off):.2f} "
                  f"(range {np.nanmin(off):.2f} to {np.nanmax(off):.2f}); probe vs fine-tuned median "
                  f"{np.nanmedian(pk):.2f}.", "",
                  "Always-missed vs caught at least once (descriptive):", "",
                  B.md_table(desc), ""]
    (REP / "mechanism.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
