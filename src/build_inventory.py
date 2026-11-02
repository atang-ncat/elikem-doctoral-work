"""Build the subject-level inventory of the OASIS-1 JPEG release.

Usage:
    python src/build_inventory.py --data-dir drive-folder/TestAT/Data
    python src/build_inventory.py --predictions-csv drive-folder/TestAT/results/<run>/predictions.csv

Either source yields the same relative paths (`<class>/<file>.jpg`). Writes:
    data/inventory/images.csv    one row per image
    data/inventory/subjects.csv  one row per subject
    data/inventory/SHA256        hash of images.csv (cite it in every run)
"""

import argparse
import collections
import csv
import hashlib
import re
from pathlib import Path

NAME = re.compile(r"^(OAS1_\d{4})_MR(\d)_mpr-(\d)_(\d+)\.jpg$")


def rel_paths(args):
    if args.data_dir:
        root = Path(args.data_dir)
        return sorted(str(p.relative_to(root)) for p in root.glob("*/*.jpg"))
    with open(args.predictions_csv, newline="") as f:
        return sorted(r["image_path"].split("/Data/", 1)[1] for r in csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data-dir")
    src.add_argument("--predictions-csv")
    ap.add_argument("--out", default="data/inventory")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, label = [], {}
    for rel in rel_paths(args):
        cls, name = rel.split("/", 1)
        m = NAME.match(name)
        if not m:
            raise ValueError(f"unexpected filename: {rel}")
        subj, session, rep, sl = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
        if label.setdefault(subj, cls) != cls:
            raise ValueError(f"{subj} appears in two classes")
        rows.append((rel, subj, cls, session, rep, sl))

    images = out / "images.csv"
    with images.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["path", "subject", "class", "session", "repeat", "slice"])
        w.writerows(rows)

    runs = collections.defaultdict(set)
    slices = collections.defaultdict(set)
    for _, subj, _, session, rep, sl in rows:
        runs[subj].add((session, rep))
        slices[subj].add(sl)
    n_img = collections.Counter(r[1] for r in rows)
    with (out / "subjects.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["subject", "class", "n_sessions", "n_runs", "n_slice_positions", "n_images"])
        for subj in sorted(label):
            w.writerow([subj, label[subj], len({s for s, _ in runs[subj]}),
                        len(runs[subj]), len(slices[subj]), n_img[subj]])

    digest = hashlib.sha256(images.read_bytes()).hexdigest()
    (out / "SHA256").write_text(f"{digest}  images.csv\n")
    per_class = collections.Counter(label.values())
    print(f"{len(rows)} images, {len(label)} subjects: {dict(sorted(per_class.items()))}")
    print(f"sha256 {digest}")


if __name__ == "__main__":
    main()
