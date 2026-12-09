# Paper 4 feasibility (2026-12-09)

## Retraining with weights saved

Paper 1's 400 main runs kept logits, not weights; only the 8 pilot models in
`runs/attribution/` exist (repeat 0, fold 0, age >= 60, grouped and leaked).
`src/train.py --save-weights` already saves the selected weights, so no
training code change is needed for the Paper 1 protocols.

Costs from `src/paper4_budget.py` (output: `reports/paper4/budget.md`),
computed from Paper 1's measured job times:

- **Core** (216 runs): grouped, leaked and leaked_matched in the age >= 60
  cohort; grouped in the full cohort; an age-only model; a planted-artefact
  model; repeats 1 to 4 of grouped age >= 60 (25 retrains per architecture in
  total) and 4 new seeds of one fold. About 15 GPU-hours, more than half of
  it ViT-B/16, and about 23 GB of weights.
- **Secondary** (40 runs): leaked and leaked_matched in the full cohort.
  About 9 GPU-hours.

With one job at a time this is roughly one day of wall-clock for the core
set, under a quarter of Paper 1's training. Attribution is cheaper per model
than training but runs over many models; it will be timed in the pilot
before the plan is fixed.

Check before relying on the retrained models: retrain with the same folds,
seeds and learning rates (`reports/lr_choice.json`) and compare each run's
metrics with Paper 1's logged ones. cuDNN is not deterministic, so expect
close but not identical numbers; report the agreement.

### New code needed (Paper 1 files stay untouched)

Two conditions need training changes that `src/train.py` and `src/data.py`
do not support. Both go in new Paper 4 modules that import the shared code:

- **Age-only model:** non-demented subjects of the full cohort, label = age
  >= 60. Same grouped folds (subjects keep their fold), so its maps can be
  computed on the same held-out subjects as the disease models.
- **Planted artefact:** a label-correlated mark added on the GPU after
  augmentation, in training images only, with a known correlation; test
  images scored with and without the mark to confirm the model uses it.

## Are atlas-registered volumes or masks needed?

**For regional analysis (hypotheses 2 and 3), yes.** The slices are raw
axial MPRAGE slices (index 100 to 160 of each repeat scan), not skull
stripped and not registered (`docs/RESEARCH_PLAN.md`, data table). A
hippocampus or ventricle region cannot be placed on them without anatomy
from the volumes.

**For the leakage test (hypothesis 1) and faithfulness, no.** Head, rim and
background masks come from the slice itself, as in the pilot. A brain mask
(in-brain vs scalp and skull) is better from the volumes, but a skull
stripper run on the raw volumes would also give it.

Proposed route, to be checked step by step:

1. Download OASIS-1 (open, no data use agreement; `docs/RESEARCH_PLAN.md`,
   "Original volumes"). Each session has raw `mpr-1..4` scans and processed
   atlas-registered (T88), brain-masked and tissue-segmented images.
2. **Correspondence check first.** Reslice each raw `mpr-n` volume to match
   one JPEG (orientation, slice 100 to 160, the 496 × 248 resampling) and
   confirm by correlation that it is the same image. If this fails, stop
   and rethink before any region analysis.
3. Bring region labels into raw space: a hippocampus/ventricle atlas
   (Harvard-Oxford or similar) in template space, mapped to each raw scan
   by inverting the OASIS registration or by registering again, then sliced
   and cropped exactly as `src/preprocess.py` does.
4. QC: overlay a random sample of masks on slices; a reader checks them.

Fallback if step 2 or 3 fails: restrict regional analysis to what the slice
itself supports (ventricles as the central dark compartment, brain vs head),
and drop the hippocampus test with that stated in the paper.

Disk: the OASIS-1 download and derived masks are small next to the 3.4 TB
free on /scratch2.

## Paper 2 extraction (optional)

A short extraction of how the 100 Paper 2 studies evaluated their
explanations (none, visual, atlas overlap, faithfulness test, sanity check)
would give a direct number for the introduction. It would be a new file in
this folder reading Paper 2's included list, not an edit to Paper 2.
