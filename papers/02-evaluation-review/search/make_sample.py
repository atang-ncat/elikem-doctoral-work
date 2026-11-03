"""Fix the random screening order and write screening batches (protocol §6.2).

Frame: search/processed/screening_frame.csv minus the calibration records.
Strata: 2018-2020 and 2021-2026 (online-first 2027 records join the second).
Each stratum is shuffled once with SEED; the order is committed to
search/screening_order.csv and must not be regenerated after screening
starts (the script refuses to overwrite it).

Usage:
  python -I papers/02-evaluation-review/search/make_sample.py order
  python -I papers/02-evaluation-review/search/make_sample.py batch 2018-2020 1 160
      -> processed/screen_2018-2020_b1.csv (positions 1-160 of that stratum)
"""

import csv
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROCESSED = HERE / "processed"
ORDER = HERE / "screening_order.csv"
SEED = 20261103
STRATA = {"2018-2020": (2018, 2020), "2021-2026": (2021, 2100)}


def make_order():
    if ORDER.exists():
        sys.exit(f"{ORDER.name} already exists; the screening order is fixed")
    rows = list(csv.DictReader((PROCESSED / "screening_frame.csv").open(encoding="utf-8")))
    cal = {r["record_id"] for r in csv.DictReader((HERE / "calibration_ids.csv").open())}
    frame = [r for r in rows if r["record_id"] not in cal]
    out = []
    for k, (name, (lo, hi)) in enumerate(STRATA.items()):
        ids = sorted(r["record_id"] for r in frame if lo <= int(r["year"]) <= hi)
        random.Random(SEED + k).shuffle(ids)
        out += [(name, i, rid) for i, rid in enumerate(ids, 1)]
        print(f"{name}: {len(ids)} records")
    with ORDER.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["stratum", "position", "record_id"])
        w.writerows(out)


def make_batch(stratum, batch, n):
    rows = {r["record_id"]: r for r in csv.DictReader((PROCESSED / "screening_frame.csv").open(encoding="utf-8"))}
    order = [r for r in csv.DictReader(ORDER.open()) if r["stratum"] == stratum]
    done = 0
    for p in PROCESSED.glob(f"screen_{stratum}_b*.csv"):
        if not p.name.endswith("_labels.csv"):
            done = max(done, max(int(r["order"]) for r in csv.DictReader(p.open(encoding="utf-8"))))
    sel = order[done:done + n]
    out = PROCESSED / f"screen_{stratum}_b{batch}.csv"
    if out.exists():
        sys.exit(f"{out.name} exists")
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["order", "record_id", "title", "abstract", "year", "venue",
                    "include (1/0)", "exclusion_reason_if_0", "uncertain (1/0)", "notes"])
        for r in sel:
            x = rows[r["record_id"]]
            w.writerow([r["position"], r["record_id"], x["title"], x["abstract"], x["year"], x["venue"],
                        "", "", "", ""])
    print(f"{out.name}: positions {done + 1}-{done + len(sel)} of {len(order)}")


if __name__ == "__main__":
    if sys.argv[1] == "order":
        make_order()
    elif sys.argv[1] == "batch":
        make_batch(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
