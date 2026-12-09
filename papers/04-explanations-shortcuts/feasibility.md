# Paper 4 feasibility (2026-12-09)

## Run rule

One job at a time, detached, as in Papers 1 and 3. GPU-hours below are
therefore wall-clock hours; the 4 GPUs are not used in parallel (the
machine has crashed under full load).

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

- **Age-only model:** a regressor of age (one output, standardised age),
  trained on the non-demented subjects of the full cohort. Same grouped folds (subjects keep their fold), so its maps can be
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

### Done 2026-12-09: masks built for every cached slice

OASIS-1 discs 1 to 12 are in `data/raw/oasis1/` (gitignored); all 366
sessions of the inventory are present. Code: `src/paper4_atlas.py` (run in
the isolated `data/raw/venv_reg`, so the project's numpy and scipy stay as
Papers 1 to 3 used them) and `src/paper4_masks.py`. What the files showed,
against the route below:

- The `.t4` files map to template **711-2C** (not 711-2B), and `FSL_SEG/`
  sits at the session level, not under `PROCESSED/MPRAGE/`. Processed file
  names carry the number of repeats (`mpr_n3`, `mpr_n4`).
- A released JPEG is axial index k on axis 1 of the raw scan, transposed,
  resampled linearly to 248 × 496, intensity × 255/4095.
- The 4dfp coordinate conventions are not in the files; they were found by
  searching axis order, flips, centres and direction for the highest
  correlation between the atlas image carried into a raw scan and the raw
  scan, then checked on other subjects and every repeat scan. The constants
  and their derivation are in the `src/paper4_masks.py` docstring.
- Tissue codes in `FSL_SEG`: 1 CSF, 2 grey, 3 white matter.
- Gate (`reports/paper4/masks/gate.md`): run on the cached 224 px images
  (the full preprocessing geometry, and no class folder in the path). The
  named slice beat its neighbours and the other repeat scans in every
  checked slice of every scan. The r > 0.98 threshold proposed in the
  second check would have rejected a few correct slices (listed in the
  report), and a near-identical repeat scan can exceed it, so the rule is
  identity plus a floor below the observed range.
- Regions: Harvard-Oxford carried from MNI152 to a group template (mean of
  all MR1 atlas images) with ANTs SyN (`reports/paper4/masks/atlas_qc.png`,
  `atlas_registration.txt`), intersected with each subject's tissue.
- Coverage (`reports/paper4/masks/labels.md`): the released slice range
  holds the whole hippocampus, amygdala and lateral ventricles (median
  share of each region's volume), but only part of the precentral gyrus.
  The control region is therefore mostly occipital cortex.
- QC: `reports/paper4/masks/qc_sample.png` (36 random slices). Still to do:
  a reader looks at it.

Original proposed route, kept for the record:

1. Download OASIS-1 (open, no data use agreement; `docs/RESEARCH_PLAN.md`,
   "Original volumes"). Each session has raw `mpr-1..4` scans and processed
   atlas-registered (T88), brain-masked and tissue-segmented images.
2. **Correspondence check first.** Reslice each raw `mpr-n` volume to match
   one JPEG (orientation, slice 100 to 160, the 496 × 248 resampling) and
   confirm by correlation that it is the same image. If this fails, stop
   and rethink before any region analysis.
3. Bring region labels into raw space. Proposed route (from the second
   literature check; every detail to be verified on the downloaded files):
   - each session ships `PROCESSED/MPRAGE/T88_111/` with the brain-masked
     atlas image (`*_t88_masked_gfc`), the per-scan affine transforms to the
     711-2B template (`t4_files/*_to_711-2B_t4`, text files), and tissue
     segmentation (`FSL_SEG/*_fseg`: CSF, grey and white matter);
   - map Harvard-Oxford regions from MNI152 to the 711-2B template once;
     intersect with each subject's segmentation (CSF for the ventricles,
     grey matter for hippocampus, amygdala and parahippocampal gyrus);
   - carry the masks into each raw `mpr-n` scan with the inverse of its
     `.t4` transform, take axial slices 100 to 160, resample to 496 × 248
     and apply the crop and padding stored in
     `data/processed/cache_224/index.csv` (nearest neighbour for masks);
   - also carry the brain mask, which gives a true in-brain vs scalp and
     skull split, and a control region of similar area unlikely to matter
     for early dementia (for example precentral and occipital cortex).
   Correspondence gate (step 2): correlation between the resliced raw slice
   and the released JPEG inside the head; the threshold (the second check
   proposed r > 0.98) is set on the first subjects, and failing scans are
   logged and inspected. No diagnosis labels are read in this step.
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
