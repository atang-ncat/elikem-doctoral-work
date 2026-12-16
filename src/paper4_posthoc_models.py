"""Paper 4, post hoc (2026-12-16, after all results were seen): how far do the detection
results depend on which networks were trained?

The planned intervals resample participants only. From the stored held-out scores (nothing
is fitted or trained) this gives, per method and architecture,
  1. a two-level bootstrap: the 5 outer folds are drawn with replacement, then participants
     within each drawn fold. A fold carries its leaked (or matched) network, its grouped
     network and its participants, so the interval reflects a change of networks as well;
  2. the AUROC within each fold (one leaked against one grouped network on the same
     images) and the number of folds above 0.5.
Limits: 5 folds make the interval coarse, and the detectors are not refitted, so it is a
rough check and probably too narrow.

Quantities as in paper4_analysis.py (H1a: crossed split, mean over repeats 1 to 4) and
paper4_posthoc.py (M: plain split).
Output: reports/paper4/analysis/posthoc_models.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

A = "reports/paper4/analysis/"
B, MARGIN, R = 2000, 0.10, range(1, 5)


def auc(y, s, w):
    ok = w > 0
    return roc_auc_score(y[ok], s[ok], sample_weight=w[ok])


def main():
    s = pd.read_csv(A + "detection_scores.csv.gz")
    im = pd.concat([pd.read_csv(f"reports/paper4/main/resnet18/f{f}/images.csv").assign(fold=f) for f in range(5)])
    im = im[im["audit"]]
    fold_of = im.groupby("subject")["fold"].first()
    assert im.groupby("subject")["fold"].nunique().max() == 1
    s["fold"] = s["subject"].map(fold_of)
    assert s["fold"].notna().all()
    rng, out = np.random.default_rng(20261217), []
    for (m, k), g in s.groupby(["model", "method"]):
        subs = np.array(sorted(g["subject"].unique()))
        by = [np.flatnonzero(fold_of[subs].to_numpy() == f) for f in range(5)]
        cnt = np.zeros((B, len(subs)))
        for b in range(B):
            for f in rng.integers(0, 5, 5):
                np.add.at(cnt[b], rng.choice(by[f], len(by[f])), 1)
        pos, pt, bt = {u: i for i, u in enumerate(subs)}, {}, {}
        for c in ["M"] + [f"Gr{r}" for r in R] + [f"Lx{r}" for r in R]:
            h = g[g["contrast"] == c]
            ix, y, v = h["subject"].map(pos).to_numpy(), h["y"].to_numpy(), h["score"].to_numpy()
            pt[c] = roc_auc_score(y, v)
            bt[c] = np.array([auc(y, v, w[ix]) for w in cnt])
        mean = lambda d, p: np.mean([d[f"{p}{r}"] for r in R], axis=0)
        row = {"model": m, "method": k}
        for n, p, b in [("L", mean(pt, "Lx") - mean(pt, "Gr"), mean(bt, "Lx") - mean(bt, "Gr")),
                        ("M", pt["M"] - mean(pt, "Gr"), bt["M"] - mean(bt, "Gr"))]:
            row |= {f"{n}_null": p, f"{n}_lo": np.quantile(b, .05), f"{n}_hi": np.quantile(b, .95)}
            row[f"{n}_exceeds_margin"] = row[f"{n}_lo"] > MARGIN
            row[f"{n}_exceeds_zero"] = row[f"{n}_lo"] > 0
        for c in "LM":
            a = [roc_auc_score(h["y"], h["score"]) for _, h in g[g["contrast"] == c].groupby("fold")]
            assert len(a) == 5
            row |= {f"{c}_fold_min": min(a), f"{c}_fold_max": max(a), f"{c}_folds_above": sum(x > .5 for x in a)}
        out.append(row)
    d = pd.DataFrame(out)
    h = pd.read_csv(A + "h1a.csv")
    h["method"] = h["method"].str.split(" ").str[0]
    d = d.merge(h[["model", "method", "estimate", "refutes_H1"]], on=["model", "method"])
    assert np.allclose(d["L_null"], d["estimate"], atol=2e-3), "does not reproduce H1a"
    d.drop(columns="estimate").to_csv(A + "posthoc_models.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(d.round(2).to_string())


if __name__ == "__main__":
    main()
