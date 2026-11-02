# Data

Images are not stored in git.

The Drive copy is local at `../drive-folder/TestAT/Data/` with four class
folders. Filenames look like `OAS1_0268_MR1_mpr-3_127.jpg`
(subject, session, repeat run, slice index).

## Inventory (committed)

`inventory/` is the verified list of the release: 86,437 images,
347 subjects (266 Non-Demented, 58 Very Mild, 21 Mild, 2 Moderate).

- `images.csv`: path, subject, class, session, repeat, slice
- `subjects.csv`: one row per subject with session/run/image counts
- `SHA256`: hash of `images.csv`; every training run records it

Rebuild with `python src/build_inventory.py --data-dir ../drive-folder/TestAT/Data`
(or `--predictions-csv` on the saved run). The hash must not change.

## Rules

**Do not train from a random image split, and do not freeze a single
70/15/15 split.** Group by `OAS1_####`: all `MR1`/`MR2` sessions and repeat
runs of a subject go in one fold.

## Demographics (missing)

The public OASIS-1 table (`oasis_cross-sectional.csv`: age, sex, CDR, MMSE,
nWBV, eTIV) is needed before labels and baselines can be checked. When it is
added, record its source URL, download date, and SHA-256 here. MMSE is
never a baseline feature.

`raw/` and `processed/` are gitignored. OASIS-1 volumes are available from
the OASIS project site.
