"""Write repeated, stratified, subject-level outer folds.

One row per subject, so grouping is automatic: every image, repeat run, and
MR2 session of a subject inherits that subject's fold.

Strata: class x (age >= 60). Moderate (2 subjects) is stratified with Mild so
the two cases are spread across folds; it is scored only as case studies.

Usage: python src/make_folds.py [--folds 5] [--repeats 5] [--seed 20261102]
Writes data/folds/folds.csv (subject, repeat, fold) and data/folds/SHA256.
"""

import argparse
import hashlib

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from subjects import ROOT, load_subjects


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261102)
    args = ap.parse_args()

    df = load_subjects()
    strat_class = df["label"].replace({"MOD": "MD"})
    strata = strat_class + "_" + df["age60"].map({True: "60+", False: "u60"})

    rows = []
    for r in range(args.repeats):
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed + r)
        for f, (_, test) in enumerate(skf.split(df, strata)):
            rows += [(df.at[i, "subject"], r, f) for i in test]
    folds = pd.DataFrame(rows, columns=["subject", "repeat", "fold"]).sort_values(["repeat", "subject"])

    out = ROOT / "data" / "folds"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "folds.csv"
    folds.to_csv(path, index=False, lineterminator="\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "SHA256").write_text(f"{digest}  folds.csv\n")

    # Report the per-fold composition of repeat 0.
    comp = folds[folds["repeat"] == 0].merge(df[["subject", "label", "age60"]], on="subject")
    print(pd.crosstab(comp["fold"], [comp["label"], comp["age60"]]))
    print(f"{len(df)} subjects x {args.repeats} repeats; sha256 {digest}")


if __name__ == "__main__":
    main()
