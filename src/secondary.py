"""Secondary analyses of the main runs (research plan, Paper 1 pre-registration:
"reported, not used for claims").

  C1 leakage     leaked minus grouped, same model and cohort, paired over the
                 same subjects (both protocols score every cohort subject once
                 per repeat).
  architectures  pairwise differences between grouped models, paired.
  vote           majority vote over slices instead of mean logits.
  ordinal        mean absolute CDR-step error (ND 0, VMD 1, MD 2).
  confusion      subject-level confusion matrices, summed over repeats.
  ND by age      ND recall for under-60 vs >= 60 ND subjects (full cohort).
  calibration    3-class ECE, one-vs-rest ECE of P(VMD), reliability bins.
  Moderate       predicted class of the two Moderate subjects, every repeat.

All differences: repeat-mean metric difference, 95% paired subject-level
bootstrap CI (same resample for both arms). Usage: python src/secondary.py
-> reports/models/secondary/*.csv and secondary.md
"""

from itertools import combinations

import numpy as np
import pandas as pd

from aggregate import N_BOOT, REPORTS, RUNS, SEED, softmax
from data import LABELS, load_index
from metrics import CLASSES_2, CLASSES_3, binary_from_3class, ece, metrics
from subjects import load_subjects

MODELS = ["densenet121", "efficientnet_b0", "resnet18", "vit_b_16"]
COHORTS = ["age60", "full"]
PRIMARY = [("binary", "auc"), ("3class", "balanced_acc"), ("3class", "recall_VMD")]
OUT = REPORTS / "models" / "secondary"


def load_repeats(protocol, cohort, model, idx):
    """Per repeat: subject probs (mean logits), subject vote, image accuracy."""
    reps = []
    for r in range(5):
        rows, logits = [], []
        for f in range(5):
            z = np.load(RUNS / protocol / cohort / model / f"r{r}_f{f}" / "image_logits.npz")
            rows.append(z["rows"])
            logits.append(z["logits"].astype(np.float32))
        rows, logits = np.concatenate(rows), np.concatenate(logits)
        df = pd.DataFrame(logits, columns=CLASSES_3)
        df["subject"] = idx.loc[rows, "subject"].to_numpy()
        lab = idx.loc[rows, "label"].to_numpy()
        keep = np.isin(lab, list(LABELS))
        img_acc = float((logits[keep].argmax(1) == pd.Series(lab[keep]).map(LABELS).to_numpy()).mean())
        ml = df.groupby("subject")[CLASSES_3].mean()
        probs = pd.DataFrame(softmax(ml.to_numpy()), index=ml.index, columns=CLASSES_3)
        df["pred"] = logits.argmax(1)
        vote = df.groupby("subject")["pred"].agg(lambda v: np.bincount(v, minlength=3).argmax())
        reps.append({"probs": probs, "vote": vote.reindex(probs.index), "img_acc": img_acc})
    return reps


class Scorer:
    """Scores a list of per-repeat probability matrices on a subject resample."""

    def __init__(self, subjects, label_of):
        lab = label_of.reindex(subjects)
        self.keep3 = lab.isin(LABELS).to_numpy()
        self.y3 = lab[self.keep3].map(LABELS).to_numpy(int)
        self.y2 = (lab != "ND").to_numpy(int)
        self.subjects = subjects

    def arrays(self, reps):
        p3 = [r["probs"].reindex(self.subjects)[CLASSES_3].to_numpy() for r in reps]
        return [p[self.keep3] for p in p3], [binary_from_3class(p) for p in p3]

    def score(self, arrs, i3, i2):
        p3s, p2s = arrs
        out = []
        for p3, p2 in zip(p3s, p2s):
            m = {f"3class_{k}": v for k, v in metrics(self.y3[i3], p3[i3], CLASSES_3).items()}
            m.update({f"binary_{k}": v for k, v in metrics(self.y2[i2], p2[i2], CLASSES_2).items()})
            m["3class_ordinal_mae"] = float(np.abs(p3[i3].argmax(1) - self.y3[i3]).mean())
            out.append(m)
        return pd.DataFrame(out).mean()


def paired(sc, a, b, keys):
    """Difference a - b of repeat-mean metrics with a paired bootstrap CI."""
    A, Bq = sc.arrays(a), sc.arrays(b)
    n3, n2 = len(sc.y3), len(sc.y2)
    full3, full2 = np.arange(n3), np.arange(n2)
    point = sc.score(A, full3, full2) - sc.score(Bq, full3, full2)
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        i3, i2 = rng.integers(0, n3, n3), rng.integers(0, n2, n2)
        boot.append(sc.score(A, i3, i2) - sc.score(Bq, i3, i2))
    boot = pd.DataFrame(boot)
    return {k: (point[k], boot[k].quantile(0.025), boot[k].quantile(0.975)) for k in keys}


def fmt(t):
    d, lo, hi = t
    star = " *" if lo > 0 or hi < 0 else ""
    return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}"


def main():
    idx, _ = load_index()
    label_of = idx.groupby("subject")["label"].first()
    subj = load_subjects().set_index("subject")
    OUT.mkdir(parents=True, exist_ok=True)
    keys = [f"{t}_{m}" for t, m in PRIMARY]
    md = ["# Paper 1 secondary analyses", "",
          "Differences: repeat-mean metric, 95% paired subject-level bootstrap CI "
          f"({N_BOOT} resamples); * = CI excludes zero. Grouped protocol unless stated.", ""]

    data = {(p, c, m): load_repeats(p, c, m, idx)
            for p in ["grouped", "leaked"] for c in COHORTS for m in MODELS}

    # C1 leakage
    rows = []
    md += ["## C1: leaked minus grouped", ""]
    for c in COHORTS:
        sc = Scorer(data[("grouped", c, MODELS[0])][0]["probs"].index, label_of)
        md += [f"### {c}", "", "| model | image accuracy | " + " | ".join(keys) + " |",
               "|---|---|" + "---|" * len(keys)]
        for m in MODELS:
            g, l = data[("grouped", c, m)], data[("leaked", c, m)]
            assert l[0]["probs"].index.equals(g[0]["probs"].index)
            d = paired(sc, l, g, keys)
            ia = np.mean([r["img_acc"] for r in l]) - np.mean([r["img_acc"] for r in g])
            rows += [{"cohort": c, "model": m, "metric": k, "diff": v[0], "ci_lo": v[1], "ci_hi": v[2]}
                     for k, v in d.items()]
            rows.append({"cohort": c, "model": m, "metric": "image_accuracy", "diff": ia})
            md.append(f"| {m} | {ia:+.3f} | " + " | ".join(fmt(d[k]) for k in keys) + " |")
        md.append("")
    pd.DataFrame(rows).to_csv(OUT / "c1_leakage.csv", index=False, float_format="%.4f")

    # Architecture pairs
    rows = []
    md += ["## Architectures, pairwise (first minus second)", ""]
    for c in COHORTS:
        sc = Scorer(data[("grouped", c, MODELS[0])][0]["probs"].index, label_of)
        md += [f"### {c}", "", "| pair | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
        for a, b in combinations(MODELS, 2):
            d = paired(sc, data[("grouped", c, a)], data[("grouped", c, b)], keys)
            rows += [{"cohort": c, "a": a, "b": b, "metric": k, "diff": v[0], "ci_lo": v[1], "ci_hi": v[2]}
                     for k, v in d.items()]
            md.append(f"| {a} − {b} | " + " | ".join(fmt(d[k]) for k in keys) + " |")
        md.append("")
    pd.DataFrame(rows).to_csv(OUT / "architecture_pairs.csv", index=False, float_format="%.4f")

    # Vote, ordinal, ND by age, calibration, confusion
    rows, conf_rows, rel_rows = [], [], []
    for c in COHORTS:
        for m in MODELS:
            reps = data[("grouped", c, m)]
            subjects = reps[0]["probs"].index
            lab = label_of.reindex(subjects)
            k3 = lab.isin(LABELS).to_numpy()
            y3 = lab[k3].map(LABELS).to_numpy(int)
            r = {"cohort": c, "model": m}
            vb, vv, om, mb, ece3, ecev, nd_y, nd_o = [], [], [], [], [], [], [], []
            cm = np.zeros((3, 3), int)
            for rep in reps:
                p3 = rep["probs"][CLASSES_3].to_numpy()[k3]
                pred = p3.argmax(1)
                vote = rep["vote"].to_numpy()[k3].astype(int)
                onehot = np.eye(3)[vote]
                mv = metrics(y3, onehot, CLASSES_3)
                vb.append(mv["balanced_acc"]); vv.append(mv["recall_VMD"])
                mb.append(metrics(y3, p3, CLASSES_3)["balanced_acc"])
                om.append(np.abs(pred - y3).mean())
                ece3.append(ece(y3, p3))
                isv = (y3 == 1).astype(int)
                pv = np.column_stack([1 - p3[:, 1], p3[:, 1]])
                ecev.append(ece(isv, pv))
                cm += np.bincount(y3 * 3 + pred, minlength=9).reshape(3, 3)
                # reliability of P(VMD), 10 bins
                bins = np.minimum((p3[:, 1] * 10).astype(int), 9)
                for b in range(10):
                    s = bins == b
                    if s.any():
                        rel_rows.append({"cohort": c, "model": m, "bin": b, "n": int(s.sum()),
                                         "mean_p": p3[s, 1].mean(), "frac_vmd": isv[s].mean()})
                ages = subj.loc[subjects[k3], "Age"].to_numpy()
                nd = y3 == 0
                nd_y.append((pred[nd & (ages < 60)] == 0).mean() if (nd & (ages < 60)).any() else np.nan)
                nd_o.append((pred[nd & (ages >= 60)] == 0).mean())
            r.update({"mean_logit_bal_acc": np.mean(mb), "vote_bal_acc": np.mean(vb),
                      "vote_recall_VMD": np.mean(vv), "ordinal_mae": np.mean(om),
                      "ece_3class": np.mean(ece3), "ece_VMD_ovr": np.mean(ecev),
                      "ND_recall_under60": np.nanmean(nd_y) if c == "full" else np.nan,
                      "ND_recall_60plus": np.mean(nd_o)})
            rows.append(r)
            for i, t in enumerate(CLASSES_3):
                for j, p in enumerate(CLASSES_3):
                    conf_rows.append({"cohort": c, "model": m, "true": t, "pred": p, "count": int(cm[i, j])})
    sec = pd.DataFrame(rows)
    sec.to_csv(OUT / "vote_ordinal_calibration.csv", index=False, float_format="%.4f")
    conf = pd.DataFrame(conf_rows)
    conf.to_csv(OUT / "confusion_grouped.csv", index=False)
    pd.DataFrame(rel_rows).groupby(["cohort", "model", "bin"]).apply(
        lambda g: pd.Series({"n": g["n"].sum(), "mean_p": np.average(g["mean_p"], weights=g["n"]),
                             "frac_vmd": np.average(g["frac_vmd"], weights=g["n"])}),
        include_groups=False).reset_index().to_csv(OUT / "reliability_vmd.csv", index=False,
                                                    float_format="%.4f")
    md += ["## Vote, ordinal error, calibration, ND recall by age (grouped)", "",
           "| cohort | model | bal. acc (mean logits) | bal. acc (vote) | VMD recall (vote) | "
           "ordinal MAE | ECE 3-class | ECE P(VMD) | ND recall <60 | ND recall ≥60 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['cohort']} | {r['model']} | {r['mean_logit_bal_acc']:.3f} | {r['vote_bal_acc']:.3f} | "
                  f"{r['vote_recall_VMD']:.3f} | {r['ordinal_mae']:.3f} | {r['ece_3class']:.3f} | "
                  f"{r['ece_VMD_ovr']:.3f} | {r['ND_recall_under60']:.3f} | {r['ND_recall_60plus']:.3f} |")
    md.append("")
    md += ["## Confusion matrices (grouped, subjects summed over 5 repeats; rows true, columns predicted ND/VMD/MD)", ""]
    for c in COHORTS:
        for m in MODELS:
            s = conf[(conf.cohort == c) & (conf.model == m)]
            mat = s.pivot(index="true", columns="pred", values="count").loc[CLASSES_3, CLASSES_3]
            md.append(f"- {c} / {m}: " + "; ".join(f"{t}: {list(mat.loc[t])}" for t in CLASSES_3))
    md.append("")

    # Moderate cases
    md += ["## Moderate (CDR 2) subjects: predicted class per repeat", ""]
    mod_rows = []
    mods = sorted(label_of[label_of == "MOD"].index)
    for p in ["grouped", "leaked"]:
        for c in COHORTS:
            for m in MODELS:
                for s in mods:
                    preds = [CLASSES_3[int(rep["probs"].loc[s, CLASSES_3].to_numpy().argmax())]
                             for rep in data[(p, c, m)]]
                    mod_rows.append({"protocol": p, "cohort": c, "model": m, "subject": s,
                                     "preds": "/".join(preds)})
    mdf = pd.DataFrame(mod_rows)
    mdf.to_csv(OUT / "moderate_cases.csv", index=False)
    for s in mods:
        sub = mdf[mdf.subject == s]
        counts = pd.Series("/".join(sub.preds).split("/")).value_counts().to_dict()
        md.append(f"- {s} (age {subj.loc[s, 'Age']}): {counts} over {len(sub) * 5} predictions; "
                  f"grouped only: {pd.Series('/'.join(sub[sub.protocol == 'grouped'].preds).split('/')).value_counts().to_dict()}")
    md.append("")
    (OUT.parent / "secondary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
