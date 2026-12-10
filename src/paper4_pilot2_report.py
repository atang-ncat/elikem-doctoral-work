"""Paper 4 pilot, part 2: summary and candidate [pilot] margins.

Reads reports/paper4/pilot2/*.csv (src/paper4_pilot2.py) and the run metrics
of the pilot trainings; writes reports/paper4/pilot2/summary.md.

Unit: the subject (image measures averaged per subject and model first).
Retraining spread of a measure = the largest absolute subject-mean
difference among the three same-recipe pairs (G-G1, G-G2, G1-G2), with a
2000-resample bootstrap 90% upper bound over subjects. These spreads are the
candidates for the [pilot] margins; the choice of rule is the user's.
"""

import json

import numpy as np
import pandas as pd

from subjects import ROOT

IN = ROOT / "reports" / "paper4" / "pilot2"
RUNS = ROOT / "runs" / "paper4"
SEED = 20261210
LOC = ["background_share", "rim_share", "brain_share"]
ENR = ["hippocampus_enrich", "lateral_ventricles_enrich"]
MARK_AREA = 100 / 224 ** 2
RETRAIN = [("G", "G1"), ("G", "G2"), ("G1", "G2")]
H2A_MARGINS = [0.15, 0.30]  # hippocampus, lateral ventricles (analysis_plan.md, section 6)


def boot_hi(d, rng, n=2000, q=0.95):
    d = d[~np.isnan(d)]
    b = rng.choice(d, (n, len(d))).mean(1)
    return float(np.quantile(np.abs(b), q))


def table(df, digits=3):
    """Markdown table (no tabulate dependency); index levels become columns."""
    t = df.reset_index()
    cols = [str(c) for c in t.columns]
    out = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in t.iterrows():
        out += "| " + " | ".join(f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in r) + " |\n"
    return out


def main():
    rng = np.random.default_rng(SEED)
    m = pd.read_csv(IN / "measures.csv")
    det = pd.read_csv(IN / "detection.csv")
    st = pd.read_csv(IN / "stability.csv")
    bg = pd.read_csv(IN / "background_ablation.csv")
    sub = m.groupby(["model", "method", "kind", "subject"])[LOC + ENR + ["mark_share"]].mean()
    L = []

    L += ["# Paper 4 pilot, part 2 (pilot numbers; used only to set parameters)", "",
          "Models: G, L (Paper 1, r0 f0, age >= 60), G1 and G2 (grouped retrains, new seeds),",
          "P (planted artefact; Pm = same model, mark added to the image), A (age regressor).",
          f"Audit images: {m['row'].nunique()} images of {m['subject'].nunique()} subjects.", ""]

    # trainings
    rows = []
    for d in sorted((RUNS / "artefact").glob("*/*/r0_f0")):
        k = json.loads((d / "metrics.json").read_text())
        rows.append({"model": d.parent.name, "condition": "P", "epochs": k["epochs_run"],
                     "clean bal. acc (3-class)": k["clean_3class_balanced_acc"],
                     "ND called case, clean": k["clean_nd_images_called_case"],
                     "ND called case, marked": k["marked_nd_images_called_case"]})
    L += ["## Pilot trainings", "", "Planted artefact (rows/cols 6-15, +2.5, p 0.90 / 0.05):", "",
          table(pd.DataFrame(rows).set_index("model")), ""]
    rows = []
    for d in sorted((RUNS / "age").glob("*/*/r0_f0")):
        k = json.loads((d / "metrics.json").read_text())
        rows.append({"model": d.parent.name, "MAE years (ND test)": k["mae_years_nd"], "r": k["r_nd"],
                     "n": k["n_nd_test"], "epochs": k["epochs_run"]})
    L += ["Age regressor (full cohort, non-demented only):", "", table(pd.DataFrame(rows).set_index("model")), ""]
    rows = []
    for d in sorted((RUNS / "retrain" / "grouped" / "age60").glob("*/s*_r0_f0")) + \
            sorted((ROOT / "runs" / "attribution" / "grouped").glob("*")):
        if not (d / "metrics.json").exists():
            continue
        k = json.loads((d / "metrics.json").read_text())
        seed = d.name.split("_")[0] if d.name.startswith("s") else "original"
        rows.append({"model": d.parent.name if seed != "original" else d.name, "seed": seed,
                     "3-class bal. acc": k["3class_balanced_acc"], "binary AUC": k["binary_auc"]})
    L += ["Grouped retrains (same recipe and split, new seed; inner validation redrawn):", "",
          table(pd.DataFrame(rows).sort_values(["model", "seed"]).set_index(["model", "seed"])), ""]

    # detection
    piv = det.pivot_table(index=["model", "method"], columns="pair", values="auroc")
    L += ["## Detection score, one model per condition (leave-subjects-out only)", "",
          "AUROC of a classifier on 28 x 28 maps telling two models apart. G-G1, G-G2 and G1-G2",
          "are same-recipe retrains.", "", table(piv, 2), "",
          f"Median AUROC over methods and architectures: retrain pairs "
          f"{piv[['G-G1', 'G-G2', 'G1-G2']].stack().median():.2f}, G-L {piv['G-L'].median():.2f}, "
          f"G-Pm {piv['G-Pm'].median():.2f}.", ""]

    # stability
    s = st.groupby(["model", "method", "pair", "subject"])["spearman"].mean() \
        .groupby(["model", "method", "pair"]).median().unstack()
    L += ["## Stability (median over subjects of Spearman, maps at 56 x 56)", "", table(s, 2), ""]

    # mark
    mk = sub["mark_share"].groupby(["model", "method", "kind"]).mean().unstack()[["P", "Pm"]]
    mk["Pm enrichment"] = mk["Pm"] / MARK_AREA
    L += ["## Planted mark: share of the map on the mark square", "",
          f"The square is {MARK_AREA:.4f} of the image; enrichment = share / area.", "", table(mk, 3), ""]

    # location and enrichment: means and retraining spread
    means = sub.groupby(["model", "method", "kind"]).mean()
    rows = []
    for (model, method), g in sub.groupby(level=["model", "method"]):
        g = g.droplevel(["model", "method"])
        for meas in LOC + ENR:
            w = g[meas].unstack("kind")
            spread = max(abs((w[a] - w[b]).mean()) for a, b in RETRAIN)
            hi = max(boot_hi((w[a] - w[b]).to_numpy(), rng) for a, b in RETRAIN)
            rows.append({"model": model, "method": method, "measure": meas,
                         "G": w["G"].mean(), "G1": w["G1"].mean(), "G2": w["G2"].mean(),
                         "L": w["L"].mean(), "A": w["A"].mean(),
                         "L-G": (w["L"] - w["G"]).mean(), "A-G": (w["A"] - w["G"]).mean(),
                         "retrain spread": spread, "spread 90% hi": hi})
    loc = pd.DataFrame(rows).set_index(["measure", "model", "method"]).sort_index()
    L += ["## Location and enrichment: subject means, and retraining spread", "",
          "retrain spread = largest |mean difference| among G-G1, G-G2, G1-G2;",
          "spread 90% hi = the largest bootstrap 95th percentile of those |differences|.", "",
          table(loc, 3), ""]
    summ = loc.groupby("measure")[["retrain spread", "spread 90% hi"]].median()
    summ["share of L-G within spread"] = loc.assign(w=loc["L-G"].abs() <= loc["retrain spread"]) \
        .groupby("measure")["w"].mean()
    L += ["Median over architectures and methods:", "", table(summ, 3), ""]

    # background ablation
    bg["drop"] = bg["p_target"] - bg["p_target_ablated"]
    b = bg.groupby(["model", "kind", "subject"])[["drop", "flip"]].mean().groupby(["model", "kind"]).mean()
    L += ["## Background ablation (scalp, skull, eyes and mark set to background)", "",
          table(b.unstack("kind"), 2), ""]

    # H2a pilot: age regressor A vs GF (grouped, full cohort), run with --kinds GF A G --tag _gf
    f = IN / "measures_gf.csv"
    if f.exists():
        g = pd.read_csv(f)
        g = g[~((g["model"] == "efficientnet_b0") & (g["method"] == "lrp"))]  # LRP not used for EfficientNet-B0
        w = g.groupby(["model", "method", "kind", "subject"])[ENR].mean().unstack("kind")
        rows = []
        for (model, method), x in w.groupby(level=["model", "method"]):
            for meas, margin in zip(ENR, H2A_MARGINS):
                d = (x[(meas, "A")] - x[(meas, "GF")]).dropna().to_numpy()
                lo = float(np.quantile(rng.choice(d, (2000, len(d))).mean(1), 0.05))
                rows.append({"model": model, "method": method, "measure": meas,
                             "G": x[(meas, "G")].mean(), "GF": x[(meas, "GF")].mean(), "A": x[(meas, "A")].mean(),
                             "A-GF": d.mean(), "90% CI low": lo, "margin": margin,
                             "non-inferior": bool(lo > -margin)})
        h = pd.DataFrame(rows).set_index(["measure", "model", "method"]).sort_index()
        L += ["## H2a in the pilot: age regressor A vs GF, enrichment on the audit images", "",
              "One-sided 90% bound of A - GF over subjects (2000 resamples); non-inferior if above",
              "minus the margin. LRP rows for EfficientNet-B0 dropped (not used).", "", table(h, 2), "",
              "Non-inferior cells: " + ", ".join(f"{k} {v.sum()} of {len(v)}" for k, v in
                                                 h.groupby(level="measure")["non-inferior"]), ""]

    (IN / "summary.md").write_text("\n".join(L) + "\n")
    print("written", IN / "summary.md")


if __name__ == "__main__":
    main()
