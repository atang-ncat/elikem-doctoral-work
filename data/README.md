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

## Demographics

`oasis_cross-sectional.csv`: public OASIS-1 clinical table (one row per
session: ID, M/F, Hand, Age, Educ, SES, MMSE, CDR, eTIV, nWBV, ASF, Delay).

- Source: Kaggle `jboysen/mri-and-alzheimers` (CC0-1.0), downloaded
  2026-11-02 with the Kaggle CLI.
- SHA-256: `059f0c5ea237a20e1455c2a22decac1224f542bf108d7befd0e12a9b48abfe57`
- 436 rows = 416 `MR1` sessions + 20 `MR2` reliability rescans. All 347
  released subjects match on `OAS1_####`; use the `MR1` row.
- Original citation: Marcus et al. (2007), *J. Cognitive Neuroscience*
  19(9), 1498–1507. OASIS terms require citing it.

MMSE is never a baseline feature. `oasis_longitudinal.csv` (OASIS-2) came in
the same download; it is not used and not committed.

`raw/` and `processed/` are gitignored. OASIS-1 volumes are available from
the OASIS project site.
