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

- `metrics.py`: subject-level metrics shared by baselines and image models.
- `preprocess.py`: head crop, pad to square, 224 px, uint8 cache aligned
  with the inventory (`data/processed/`, gitignored). Rerun to add images
  that arrive later.
- `data.py`: GPU-resident cache, grouped/leaked splits, inner validation,
  subject-balanced sampling, GPU augmentation.
- `train.py`: one model × one fold × protocol × cohort; early stopping on
  inner subject-level macro-F1; writes `runs/` (gitignored). Refuses to run
  on an incomplete cache unless `--allow-incomplete` (pilots only).

Next: a launcher that schedules all folds across the four GPUs, and an
aggregator that turns `runs/` into report tables like `reports/baselines/`.
