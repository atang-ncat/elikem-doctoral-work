"""Extraction sheet, labelling page, and E17 (protocol §7, extraction_guide.md).

Usage (from the repository root):
  python -I papers/02-evaluation-review/search/make_extraction.py sheet
      -> search/labels/extraction.csv        (100 sampled studies, E1 pre-filled)
         search/labels/extraction_pilot.csv  (10 known items, drawn with PILOT_SEED)
         search/processed/extraction.html, extraction_pilot.html (offline pages)
  python -I .../make_extraction.py merge <downloaded_labels.csv> <main|pilot|reextract>
      -> writes the downloaded answers into the matching sheet, then computes E17
  python -I .../make_extraction.py reextract
      -> search/labels/reextraction.csv (random 20 of the 100, REEXTRACT_SEED);
         refuses to run twice

The sheet files never contain abstracts. Existing answers are never
overwritten by `sheet`.
"""

import csv
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = HERE / "labels"
PROCESSED = HERE / "processed"
REVIEW = HERE.parent
PILOT_SEED = 20261104
REEXTRACT_SEED = 20261118

# (column, label, kind, values) ; kind: one | many | text
ITEMS = [
    ("E1_year", "E1 year", "text", None),
    ("E1_venue", "E1 venue", "text", None),
    ("E1_venue_type", "E1 venue type", "one", ["journal", "conference"]),
    ("E1_doi", "E1 DOI", "text", None),
    ("E2_datasets", "E2 datasets", "many", ["ADNI", "OASIS-1", "OASIS-2", "OASIS-3", "OASIS-unspec", "AIBL",
                                             "NACC", "UKB", "Kaggle-OASIS", "Kaggle-4class", "other", "unclear"]),
    ("E2_other", "E2 other dataset(s)", "text", None),
    ("E3_input", "E3 input", "many", ["2D", "2.5D", "3D", "patch", "ROI", "features", "unclear"]),
    ("E4_tasks", "E4 all tasks (e.g. CN/AD; CN/MCI/AD)", "text", None),
    ("E4_primary_task", "E4 primary task", "text", None),
    ("E5_subjects_reported", "E5 subjects reported", "one", ["y", "n"]),
    ("E5_n_subjects", "E5 n subjects", "text", None),
    ("E5_n_scans", "E5 n scans", "text", None),
    ("E5_n_images", "E5 n images", "text", None),
    ("E6_family", "E6 architecture family", "many", ["CNN-2D", "CNN-3D", "transformer", "hybrid", "RNN", "GNN",
                                                      "autoencoder", "SNN", "deep-features+classical", "other"]),
    ("E6_pretrained", "E6 pretrained", "one", ["y", "n", "nr"]),
    ("E6_pretrain_source", "E6 pretraining source", "text", None),
    ("E7_eval_design", "E7 evaluation design", "one", ["holdout", "kfold", "repeated-kfold", "LOSO", "other", "unclear"]),
    ("E8_split_unit", "E8 split unit", "one", ["subject", "scan", "image", "unclear"]),
    ("E8_evidence", "E8 evidence (page, quote)", "text", None),
    ("E9_verifiability", "E9 split verifiability", "one", ["stated-only", "method-or-counts", "code", "not-verifiable"]),
    ("E9_evidence", "E9 evidence", "text", None),
    ("E10a_visits_not_grouped", "E10a visits not grouped", "one", ["y", "n", "nr"]),
    ("E10b_aug_before_split", "E10b augmentation/oversampling before split", "one", ["y", "n", "nr"]),
    ("E10c_fit_on_all_data", "E10c normalisation/feature selection on all data", "one", ["y", "n", "nr"]),
    ("E10d_no_validation_set", "E10d model selection on the test set", "one", ["y", "n", "nr"]),
    ("E10_evidence", "E10 evidence", "text", None),
    ("E11_early_stage", "E11 early stage reported separately", "one", ["y", "n", "na"]),
    ("E12_metrics", "E12 metrics", "many", ["accuracy", "balanced-accuracy", "per-class", "AUC", "confusion-matrix",
                                             "CI-or-variance"]),
    ("E13_baselines", "E13 baselines", "many", ["non-imaging", "classical-ML", "other-deep", "none"]),
    ("E14_external", "E14 external validation", "one", ["y", "n"]),
    ("E14_which", "E14 external dataset", "text", None),
    ("E15_task", "E15 headline task", "text", None),
    ("E15_metric", "E15 headline metric", "text", None),
    ("E15_value", "E15 headline value (decimal)", "text", None),
    ("E15_evidence", "E15 evidence", "text", None),
    ("E16_availability", "E16 availability", "many", ["code", "trained-model", "split-files", "none"]),
    ("uncertain", "uncertain (which items, why)", "text", None),
    ("notes", "notes", "text", None),
]
ID_COLS = ["study_id", "stratum", "position", "record_id", "title", "pdf_hint"]
TAIL = ["E17_leakage_risk", "extracted_on"]
HEADER = ID_COLS + [c for c, *_ in ITEMS] + TAIL


def doi_of(link):
    return link.replace("https://doi.org/", "")


def pdf_hint(stratum, row_no, position):
    if stratum == "2018-2020":
        if row_no == 1:
            return "Downloads/fultext_2018_2020/ft_18_20_001.pdf"
        if row_no <= 67:
            return f"Downloads/fultext_2018_2020/{row_no}_*.pdf"
        return f"Downloads/{position}_*.pdf"
    if row_no == 27:
        return "Downloads/fulltext_2021_2026/26_*.pdf"
    return f"Downloads/fulltext_2021_2026/{row_no:02d}_*.pdf"


def sampled():
    out = []
    for stratum in ["2018-2020", "2021-2026"]:
        rows = list(csv.DictReader((LABELS / f"fulltext_{stratum}.csv").open(encoding="utf-8")))
        for n, r in enumerate(rows, 1):
            if r["in_sample (1/0)"] == "1":
                out.append((stratum, n, r))
    assert len(out) == 100, len(out)
    return out


def records():
    return {r["record_id"]: r for r in csv.DictReader((PROCESSED / "records.csv").open(encoding="utf-8"))}


def blank(**kw):
    row = dict.fromkeys(HEADER, "")
    row.update(kw)
    return row


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, HEADER, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(path):
    return list(csv.DictReader(path.open(encoding="utf-8")))


def main_rows():
    rec = records()
    rows = []
    for k, (stratum, n, r) in enumerate(sampled(), 1):
        m = rec[r["record_id"]]
        rows.append(blank(study_id=f"S{k:03d}", stratum=stratum, position=r["position"], record_id=r["record_id"],
                          title=r["title"], pdf_hint=pdf_hint(stratum, n, r["position"]),
                          E1_year=r["year"], E1_venue=r["venue"],
                          E1_venue_type={"JOUR": "journal", "CONF": "conference"}.get(m["type"], ""),
                          E1_doi=doi_of(r["doi_link"])))
    return rows


def pilot_rows():
    known = [r for r in csv.DictReader((REVIEW / "known_items.csv").open(encoding="utf-8")) if r["decision"] == "include"]
    pick = sorted(random.Random(PILOT_SEED).sample(known, 10), key=lambda r: int(r["local_id"]))
    return [blank(study_id=f"P{int(r['local_id']):02d}", stratum="pilot", position="", record_id="",
                  title=r["title"], pdf_hint="drive-folder/Alzheimer's ML lit review articles/ (known item "
                  f"{r['local_id']})", E1_year=r["year"], E1_doi=r["doi"]) for r in pick]


def e17(r):
    e10 = [r[c] for c in ["E10a_visits_not_grouped", "E10b_aug_before_split", "E10c_fit_on_all_data",
                          "E10d_no_validation_set"]]
    if not r["E8_split_unit"]:
        return ""
    if r["E8_split_unit"] == "image" or "y" in e10:
        return "high"
    if r["E8_split_unit"] == "subject" and r["E9_verifiability"] in ("method-or-counts", "code"):
        return "low"
    return "unclear"


PAGE = (HERE / "extraction_page.html").read_text(encoding="utf-8") if (HERE / "extraction_page.html").exists() else ""


def page(name, rows):
    data = [{c: r[c] for c in HEADER} for r in rows]
    js = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    items = json.dumps(ITEMS).replace("</", "<\\/")
    out = PROCESSED / f"{name}.html"
    out.write_text(PAGE.replace("__DATA__", js).replace("__ITEMS__", items)
                   .replace("__HEADER__", json.dumps(HEADER)).replace("__NAME__", name), encoding="utf-8")
    return out


def cmd_sheet():
    for name, make in [("extraction", main_rows), ("extraction_pilot", pilot_rows)]:
        path = LABELS / f"{name}.csv"
        if path.exists():
            rows = read(path)
            print(f"{path.name} exists; kept ({sum(bool(r['E8_split_unit']) for r in rows)} extracted)")
        else:
            rows = make()
            write(path, rows)
            print(f"{path.name}: {len(rows)} rows")
        print(page(name, rows))


def cmd_reextract():
    path = LABELS / "reextraction.csv"
    if path.exists():
        sys.exit(f"{path.name} exists; the re-extraction draw is fixed")
    main = read(LABELS / "extraction.csv")
    if sum(bool(r["E8_split_unit"]) for r in main) < 100:
        sys.exit("main extraction is not complete")
    pick = sorted(random.Random(REEXTRACT_SEED).sample([r["study_id"] for r in main], 20))
    rows = [blank(**{c: r[c] for c in ID_COLS}) for r in main if r["study_id"] in pick]
    write(path, rows)
    print(path, page("reextraction", rows))


def cmd_merge(src, which):
    path = LABELS / {"main": "extraction.csv", "pilot": "extraction_pilot.csv", "reextract": "reextraction.csv"}[which]
    rows = read(path)
    got = {r["study_id"]: r for r in csv.DictReader(open(src, encoding="utf-8-sig"))}
    n = 0
    for r in rows:
        g = got.get(r["study_id"])
        if not g:
            continue
        flags = [t for t in r["notes"].split() if t.startswith("FLAG-") and t not in g.get("notes", "")]
        for c, *_ in ITEMS:
            if c in g and g[c] != r[c]:
                r[c] = g[c]
        # FLAG tags added in the sheet after the reviewer's page was loaded survive a merge.
        if flags:
            r["notes"] = (r["notes"].rstrip() + " " + " ".join(flags)).strip()
        if g.get("extracted_on"):
            r["extracted_on"] = g["extracted_on"]
        r["E17_leakage_risk"] = e17(r)
        n += bool(r["E8_split_unit"])
    write(path, rows)
    print(f"{path.name}: {n}/{len(rows)} with E8 filled")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "sheet"
    if cmd == "sheet":
        cmd_sheet()
    elif cmd == "reextract":
        cmd_reextract()
    elif cmd == "merge":
        cmd_merge(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
