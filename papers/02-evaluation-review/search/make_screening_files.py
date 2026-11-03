"""Build the screening files from search/processed/records.csv.

Writes to search/processed/ (gitignored, contains abstracts):
  asreview_import.csv          all in-date-range records, for ASReview LAB
  calibration_elikem.csv       the same 100 random records, one blank label
  calibration_atang.csv        column each, for the calibration round (§6.1)
Writes to search/ (committed):
  calibration_ids.csv          which records are in the calibration set
  asreview_prior_knowledge.csv record_ids of the 3 seed papers (§5.1)

Usage: python -I papers/02-evaluation-review/search/make_screening_files.py
"""

import csv
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROCESSED = HERE / "processed"
SEED = 20261103
N_CALIBRATION = 100


def main():
    rows = list(csv.DictReader((PROCESSED / "records.csv").open(encoding="utf-8")))
    eligible = [r for r in rows if r["in_date_range"] == "1"]

    cols = ["record_id", "title", "abstract", "authors", "year", "venue", "doi", "keywords"]
    with (PROCESSED / "asreview_import.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(eligible)

    recall = list(csv.DictReader((HERE / "known_item_recall.csv").open()))
    known_ids = {r["record_id"] for r in recall if r["record_id"]}
    seeds = [r for r in recall if r["role"] == "seed"]
    with (HERE / "asreview_prior_knowledge.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["record_id", "local_id", "doi", "label"], lineterminator="\n")
        w.writeheader()
        for s in seeds:
            w.writerow({"record_id": s["record_id"], "local_id": s["local_id"], "doi": s["doi"],
                        "label": "relevant"})

    # Calibration: random records, excluding known items so neither screener
    # recognises them from Elikem's collection.
    pool = [r for r in eligible if r["record_id"] not in known_ids]
    cal = random.Random(SEED).sample(pool, N_CALIBRATION)
    with (HERE / "calibration_ids.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["order", "record_id"])
        w.writerows([(i, r["record_id"]) for i, r in enumerate(cal, 1)])
    for who in ["elikem", "atang"]:
        with (PROCESSED / f"calibration_{who}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["order", "record_id", "title", "abstract", "year", "venue",
                        "include (1/0)", "exclusion_reason_if_0", "notes"])
            for i, r in enumerate(cal, 1):
                w.writerow([i, r["record_id"], r["title"], r["abstract"], r["year"], r["venue"], "", "", ""])

    print(f"ASReview import: {len(eligible)} records ({len(rows) - len(eligible)} excluded on date)")
    print(f"seed (prior knowledge): {[s['record_id'] for s in seeds]}")
    print(f"calibration: {N_CALIBRATION} records, seed {SEED}")


if __name__ == "__main__":
    main()
