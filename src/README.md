# Source

Shared code for all three papers. The evaluation protocol is defined in
[`../docs/RESEARCH_PLAN.md`](../docs/RESEARCH_PLAN.md#shared-evaluation-protocol-all-three-papers).

First modules to add:

- Parse `OAS1_####` from filenames; write an inventory (subjects per class,
  slices and `mpr` repeats per subject) and its hash.
- Join public OASIS-1 demographics (age, sex, CDR, MMSE, nWBV, eTIV).
- Repeated, stratified, subject-grouped k-fold (default 5 folds × 5 repeats).
  Write committed fold assignment files (subject id → repeat, fold). Tuning
  uses a nested inner split of each training fold only.
- Non-imaging baselines on the same folds: age only, age + nWBV + eTIV
  (MMSE excluded).
- At evaluation, aggregate slice logits to one prediction per subject
  (mean logits; majority vote as a sensitivity check), then compute
  per-class metrics, macro-F1, balanced accuracy, bootstrap CIs over
  subjects, and calibration.

A slice-level `random_split` loader is kept only to reproduce the leaked
protocol for Paper 1's comparison. It is never used for reported results.

Training scripts come after the fold files exist and are committed.
