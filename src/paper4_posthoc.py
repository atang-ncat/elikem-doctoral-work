"""Paper 4, post hoc (2026-12-16, after all H0 to H4 results were seen): is the H1a
signal still there when the leaked models use the grouped training recipe?

The plan reports D(M,G) (section 5) but sets no test for it. Here D(M,G) is compared with
the retraining null by the H1a rule, and with D(L,G), by a paired bootstrap over subjects.
Reads the stored held-out scores only; no model or detector is fitted.
M and L scores use the plain leave-one-fold-out split, the null the crossed split; for L the
two splits give almost the same score (D(L,G) and D(Lx,G) in detection_boot.csv).

Output: reports/paper4/analysis/posthoc_matched.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

A = "reports/paper4/analysis/"
B, MARGIN = 2000, 0.10


def main():
    s = pd.read_csv(A + "detection_scores.csv.gz")
    det = pd.read_csv(A + "detection.csv").set_index(["model", "method", "contrast"])
    h1a = pd.read_csv(A + "h1a.csv")
    h1a["method"] = h1a["method"].str.split(" ").str[0]
    h1a = h1a.set_index(["model", "method"])
    rng, out = np.random.default_rng(20261216), []
    for (m, k), g in s.groupby(["model", "method"]):
        subs = np.array(sorted(g["subject"].unique()))
        cnt = np.stack([np.bincount(rng.integers(0, len(subs), len(subs)), minlength=len(subs))
                        for _ in range(B)])
        pos = {u: i for i, u in enumerate(subs)}
        pt, bt = {}, {}
        for c in ["L", "M", "Gr1", "Gr2", "Gr3", "Gr4"]:
            h = g[g["contrast"] == c]
            ix, y, v = h["subject"].map(pos).to_numpy(), h["y"].to_numpy(), h["score"].to_numpy()
            pt[c] = roc_auc_score(y, v)
            bt[c] = np.array([roc_auc_score(y, v, sample_weight=w[ix]) for w in cnt])
        null = np.mean([pt[f"Gr{r}"] for r in range(1, 5)])
        nullb = np.mean([bt[f"Gr{r}"] for r in range(1, 5)], 0)
        r = {"model": m, "method": k, "D_L": pt["L"], "D_M": pt["M"], "D_null": null,
             "perm_p_L": det.loc[(m, k, "L"), "perm_p"], "perm_p_M": det.loc[(m, k, "M"), "perm_p"],
             "L_refutes_H1a": bool(h1a.loc[(m, k), "refutes_H1"])}
        for n, p, b in [("M_null", pt["M"] - null, bt["M"] - nullb), ("M_L", pt["M"] - pt["L"], bt["M"] - bt["L"])]:
            r |= {n: p, n + "_lo": np.quantile(b, .05), n + "_hi": np.quantile(b, .95)}
        r["M_exceeds_margin"] = r["M_null_lo"] > MARGIN
        out.append(r)
    d = pd.DataFrame(out)
    d.to_csv(A + "posthoc_matched.csv", index=False, float_format="%.4f")
    print(d.round(3).to_string())


if __name__ == "__main__":
    main()
