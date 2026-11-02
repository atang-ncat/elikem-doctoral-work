# Source

Shared code for all three papers. The evaluation protocol is defined in
[`../docs/RESEARCH_PLAN.md`](../docs/RESEARCH_PLAN.md#shared-evaluation-protocol-all-three-papers).

Done:

- `build_inventory.py`: parses filenames, writes `data/inventory/`
  (images, subjects, SHA-256).
- `subjects.py`: inventory joined to OASIS-1 demographics (`MR1` row);
  checks that folder labels agree with CDR.
- `make_folds.py`: 5 folds × 5 repeats, one row per subject, stratified by
  class × age ≥ 60; writes `data/folds/folds.csv` and its SHA-256. Every
  image, run, and `MR2` session inherits its subject's fold.
- `baselines.py`: majority / age / age + nWBV + eTIV logistic regression,
  inner-CV tuning, both tasks and cohorts; writes `reports/baselines/`.

Next modules:

- Subject-level image dataset and preprocessing (plan, Data decisions 3–10).
- At evaluation, aggregate slice logits to one prediction per subject
  (mean logits; majority vote as a sensitivity check), then compute
  per-class metrics, macro-F1, balanced accuracy, bootstrap CIs over
  subjects, and calibration.

A slice-level `random_split` loader is kept only to reproduce the leaked
protocol for Paper 1's comparison. It is never used for reported results.

Training scripts come after the fold files exist and are committed.
