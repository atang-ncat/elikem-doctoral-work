"""Paper 4: tables of the explanation-map extraction (analysis_plan.md section 7b).

Reads papers/04-explanations-shortcuts/extraction/maps_extraction.csv and
E17_leakage_risk of Paper 2's extraction (read only). Writes
reports/paper4/extraction/{crosstab.csv,summary.md} and, if missing, the blank
sheet for the second reader (20 studies, fixed seed); once the sheet is filled
in, its agreement with the first extractor.

Usage: python src/paper4_extraction.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from paper4_analysis import table

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "papers" / "04-explanations-shortcuts" / "extraction"
P2 = ROOT / "papers" / "02-evaluation-review" / "search" / "labels" / "extraction.csv"
OUT = ROOT / "reports" / "paper4" / "extraction"
SEED, N_SECOND = 20261216, 20
FIELDS = ["maps_shown", "map_methods", "map_evaluation", "leakage_discussed", "other_shortcut_discussed"]


def main():
    d = pd.read_csv(EX / "maps_extraction.csv", keep_default_na=False)
    p2 = pd.read_csv(P2)[["study_id", "stratum", "title", "E1_doi", "E17_leakage_risk"]]
    d = d.merge(p2, on="study_id", validate="one_to_one")
    assert len(d) == 100
    OUT.mkdir(parents=True, exist_ok=True)
    sheet = EX / "second_reader_sheet.csv"
    if not sheet.exists():
        pick = np.sort(np.random.default_rng(SEED).choice(len(d), N_SECOND, replace=False))
        d.iloc[pick][["study_id", "title", "E1_doi"]].assign(**{f: "" for f in FIELDS}, notes="") \
            .to_csv(sheet, index=False)
    y = d[d.maps_shown == "y"]
    rows = []
    for g, s in [("all", d)] + [(f"leakage risk {k}", d[d.E17_leakage_risk == k]) for k in ["high", "unclear", "low"]] \
            + [(k, d[d.stratum == k]) for k in sorted(d.stratum.unique())]:
        m = s[s.maps_shown == "y"]
        ev = m.map_evaluation
        rows.append({"group": g, "studies": len(s), "maps shown": len(m), "claimed only": int((s.maps_shown == "claimed").sum()),
                     "evaluation: qualitative only": int((ev == "qualitative").sum()),
                     "region-quantitative": int(ev.str.contains("region-quantitative").sum()),
                     "perturbation": int(ev.str.contains("perturbation").sum()),
                     "sanity check": int(ev.str.contains("sanity").sum()), "reader study": int(ev.str.contains("reader").sum()),
                     "none": int((ev == "none").sum()),
                     "leakage discussed": int((s.leakage_discussed == "y").sum()),
                     "other shortcut discussed": int((s.other_shortcut_discussed == "y").sum()),
                     "maps shown and leakage discussed": int((m.leakage_discussed == "y").sum())})
    ct = pd.DataFrame(rows)
    ct.to_csv(OUT / "crosstab.csv", index=False)
    meth = y.map_methods.str.split(";").explode().value_counts().rename_axis("method").reset_index(name="studies")
    L = ["# Explanation maps in Paper 2's 100 studies (plan section 7b, descriptive)", "",
         "One extractor; coding rules and limits in `papers/04-explanations-shortcuts/extraction/README.md`.", "",
         table(ct.set_index("group").T.rename_axis("count").reset_index()), "", "Methods in the studies that show maps:", "",
         table(meth), "", f"Rows marked uncertain: {int((d.uncertain == 'y').sum())}.", "", "## Second reader", ""]
    s = pd.read_csv(sheet, keep_default_na=False)
    done = s[s.maps_shown != ""]
    if len(done) < N_SECOND:
        L.append(f"Sheet not filled in yet ({len(done)} of {N_SECOND}).")
    else:
        m = done.merge(d, on="study_id", suffixes=("_2", "_1"))
        ag = [{"field": f, "agree": int((m[f + "_1"] == m[f + "_2"]).sum()), "of": len(m)}
              for f in ["maps_shown", "map_evaluation", "leakage_discussed", "other_shortcut_discussed"]]
        L.append(table(pd.DataFrame(ag)))
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
