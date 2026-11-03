"""Cohen's kappa between two calibration label files (protocol §6.1).

Usage: python -I papers/02-evaluation-review/search/calibration_kappa.py \
         labels/calibration_round1.csv labels/calibration_round2.csv
Accepts the committed format (include, reason, uncertain, notes) or the
labelling page's download (include (1/0), exclusion_reason_if_0, ...).
"""
import csv
import sys

ALIAS = {"include (1/0)": "include", "exclusion_reason_if_0": "reason", "uncertain (1/0)": "uncertain"}


def load(path):
    rows = csv.DictReader(open(path, encoding="utf-8-sig"))
    return {r["record_id"]: {ALIAS.get(k, k): (v or "").strip() for k, v in r.items()} for r in rows}


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    ids = sorted(k for k in a if k in b and a[k]["include"] in "01" and b[k]["include"] in "01"
                 and a[k]["include"] and b[k]["include"])
    x = [int(a[k]["include"]) for k in ids]
    y = [int(b[k]["include"]) for k in ids]
    n = len(ids)
    po = sum(i == j for i, j in zip(x, y)) / n
    pa, pb = sum(x) / n, sum(y) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    both0 = [k for k in ids if a[k]["include"] == "0" == b[k]["include"]]
    same = sum(a[k]["reason"] == b[k]["reason"] for k in both0)
    print(f"records {n} (of {len(a)}/{len(b)}); agreement {po:.2f}; kappa {kappa:.3f}")
    print(f"include rate {pa:.2f} / {pb:.2f}; both exclude {len(both0)}, same reason {same}")
    for k in ids:
        if a[k]["include"] != b[k]["include"] or (a[k]["include"] == "0" and a[k]["reason"] != b[k]["reason"]):
            print(f"  {k}: {a[k]['include']} {a[k]['reason']} | {b[k]['include']} {b[k]['reason']}")


if __name__ == "__main__":
    main()
