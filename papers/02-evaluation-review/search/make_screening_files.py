"""Build the screening files from search/processed/records.csv.

Writes to search/processed/ (gitignored, contains abstracts):
  asreview_import.csv          all in-date-range records, for ASReview LAB
  calibration_round1.csv       100 random records, blank label columns
  calibration_round2.csv       the same 100 in a different order, for the
                               test-retest round >= 7 days later (§6.1)
Writes to search/ (committed):
  calibration_ids.csv          calibration records and their order per round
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

    # Calibration: random records, excluding the known items so none is
    # recognised from the existing collection.
    pool = [r for r in eligible if r["record_id"] not in known_ids]
    cal = random.Random(SEED).sample(pool, N_CALIBRATION)
    round2 = cal[:]
    random.Random(SEED + 1).shuffle(round2)
    order2 = {r["record_id"]: i for i, r in enumerate(round2, 1)}
    with (HERE / "calibration_ids.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["record_id", "order_round1", "order_round2"])
        w.writerows([(r["record_id"], i, order2[r["record_id"]]) for i, r in enumerate(cal, 1)])
    for name, recs in [("round1", cal), ("round2", round2)]:
        with (PROCESSED / f"calibration_{name}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["order", "record_id", "title", "abstract", "year", "venue",
                        "include (1/0)", "exclusion_reason_if_0", "uncertain (1/0)", "notes"])
            for i, r in enumerate(recs, 1):
                w.writerow([i, r["record_id"], r["title"], r["abstract"], r["year"], r["venue"],
                            "", "", "", ""])

    print(f"ASReview import: {len(eligible)} records ({len(rows) - len(eligible)} excluded on date)")
    print(f"seed (prior knowledge): {[s['record_id'] for s in seeds]}")
    print(f"calibration: {N_CALIBRATION} records, seed {SEED}")


if __name__ == "__main__":
    main()
