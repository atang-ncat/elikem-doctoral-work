# Research plan

This file is the working plan for the dissertation and the three papers.
It reflects what is actually in the Drive dump, not the claims in the Word
draft.

## Goal

Reimplement the OASIS MRI staging study so the results can be defended, then
write three papers in LaTeX and the matching dissertation chapters.

**Working hypothesis** (state it as a hypothesis in the papers, not a
conclusion): headline accuracy on this dataset is inflated by slice-level
leakage and by the age structure of OASIS-1, and early-stage dementia
(Very Mild, CDR 0.5) is the class that matters and the class that fails.

Elikem’s notebooks and the Word manuscript are source material. They are not
the final experiments or the final text.

## What the data actually is

Local copy: `drive-folder/TestAT/Data/` (gitignored; the Drive download was
still running on 2026-11-02). The full file list is recoverable from the
saved run’s `predictions.csv`, which covers all 86,437 images.

**Inventory (verified 2026-11-02).** `data/inventory/` holds `images.csv`
(one row per image), `subjects.csv` (one row per subject), and the SHA-256
of `images.csv`. Rebuild with `python src/build_inventory.py`. Every run
records that hash.

| Class | Subjects | Images |
|---|---:|---:|
| Non-Demented | 266 | 67,222 |
| Very Mild Dementia | 58 | 13,725 |
| Mild Dementia | 21 | 5,002 |
| Moderate Dementia | 2 | 488 |
| **Total** | **347** | **86,437** |

| Fact (verified) | Implication |
|---|---|
| JPEGs, 496 wide × 248 high, stored RGB but grayscale content | 2D slice models on this copy; volumes are obtainable (see below) |
| Raw axial slices: not skull-stripped (eyes, scalp visible), not registered to a template, rotated (anterior to the right) | Models can learn head size, position, and non-brain tissue; see Data decisions |
| Name pattern `OAS1_0268_MR1_mpr-3_127.jpg` | Subject, session, repeat run, slice index are recoverable; every file matches |
| 19 Non-Demented subjects also have an `MR2` session (4,636 images) | OASIS-1 reliability rescans of the same person days apart, not follow-up. Same subject, same fold |
| Runs per subject: 2–4 normally; `OAS1_0254` has 6; `MR2` subjects have 8 | Subjects carry unequal image counts; scoring must be per subject |
| Every run has exactly 61 slices, indices 100–160 | Fixed index range, not anatomy; slice 130 is at the lateral ventricles in at least one subject, not the hippocampus |
| Repeats of one slice correlate r ≈ 0.93; different people at the same index r ≈ 0.33 | Repeats are near-duplicates; splitting them is leakage |
| No subject appears in two classes | Labels are exclusive |
| Release contains every OASIS-1 subject with ID ≤ 0382 and none above (69 omitted: 16 CDR 0, 12 CDR 0.5, 7 CDR 1, 34 unrated) | Truncated by ID, not by label. Report it; the omitted CDR 0.5/1 subjects are lost early-stage cases |
| No age, sex, or CDR in the JPEGs | Joined from `data/oasis_cross-sectional.csv`; all 347 subjects match |

Every design decision below assumes counts this small: a 15% hold-out would
contain about 3 Mild and 9 Very Mild people.

**Labels and age (verified 2026-11-02 against `oasis_cross-sectional.csv`).**
Every folder label matches the subject’s CDR:

| Class | Subjects | CDR | Age range (median) | Under 60 |
|---|---:|---|---|---:|
| Non-Demented | 266 | 0: 119; **not rated: 147** | 18–94 (43.5) | **181** |
| Very Mild | 58 | 0.5 | 62–90 (77) | 0 |
| Mild | 21 | 1 | 65–96 (78) | 0 |
| Moderate | 2 | 2 | 78, 86 | 0 |

- In OASIS-1, every subject without a CDR is under 60, and the release
  files all 147 such people as Non-Demented. “Non-Demented” is therefore
  more than half assumed, not rated.
- 181 of 266 Non-Demented are under 60; no dementia subject is under 62.
  A rule “age < 60 → Non-Demented” is correct for 181 of 347 subjects
  (52%) without looking at an image. The age confound is confirmed, not
  hypothetical.
- Age ≥ 60 cohort: 85 Non-Demented (all CDR 0, median age 74), 58 Very Mild,
  21 Mild, 2 Moderate.
- Normalised whole-brain volume (nWBV) median: Non-Demented 0.824 overall
  but 0.754 at age ≥ 60; Very Mild 0.727; Mild 0.695. Much of the
  Non-Demented “signal” in the full cohort is youth.

**The 99.4% run, reproduced.** `TestAT/main.py` builds an `ImageFolder` and
calls `random_split(seed=42, val 20%)` on images, then resizes to 160×160
(distorting the 2:1 aspect). Rebuilding that split from the saved file list
reproduces its per-class validation counts and its 0.9936 accuracy exactly.
In that split:

- all 347 validation subjects also appear in training;
- 98.7% of validation images have the same slice of the same person, from
  another repeat run, in training.

The manuscript says evaluation was subject-level. It was not. This is a
reported finding in Paper 1, not only a correction.

**Original volumes.** OASIS-1 is openly downloadable from oasis-brains.org
without a data use agreement. Obtaining the volumes is cheap and enables
anatomy-based slice selection and a 3D ablation. OASIS-3 and ADNI need a DUA
and are the only realistic external test sets.

## Non-imaging baselines (done 2026-11-02)

`src/baselines.py` on the committed folds (`data/folds/folds.csv`,
5 folds × 5 repeats, stratified by class × age ≥ 60). Logistic regression,
class-weighted, C tuned in an inner 5-fold split. Mean over repeats
[95% bootstrap CI over subjects]. Full tables: `reports/baselines/summary.md`.

| Task / cohort | Age only | Age + nWBV + eTIV |
|---|---|---|
| Binary, full (n=347): AUC | 0.84 [0.80, 0.88] | 0.89 [0.85, 0.92] |
| Binary, full: balanced acc | 0.83 | 0.85 |
| Binary, age ≥ 60 (n=166): AUC | 0.38 (no signal) | **0.72** [0.65, 0.80] |
| Binary, age ≥ 60: balanced acc | 0.45 | **0.68** |
| 3-class, full: balanced acc / VMD recall | 0.59 / 0.43 | 0.64 / 0.51 |
| 3-class, age ≥ 60: balanced acc / VMD recall | 0.36 / 0.29 | **0.51 / 0.29** |

- Age alone gives AUC 0.84 on the full cohort. Any image result on the full
  cohort is read against this number.
- Within age ≥ 60, age has no signal (in-sample AUC 0.51); the
  below-chance CV value is the known artefact of a null feature, not a bug.
- The bar for the image models is the age ≥ 60 column: AUC 0.72, 3-class
  balanced accuracy 0.51, Very Mild recall 0.29.
- Both Moderate subjects are predicted Mild by the regression baselines.

## Data decisions (fix before any training)

Each item is decided once, written into the pre-registration, and applied to
every model and paper.

1. **Labels. Resolved.** Folder name is the label; it matches CDR for all
   347 subjects (Non-Demented = CDR 0 or not rated, Very Mild = 0.5,
   Mild = 1, Moderate = 2). No relabelling.
2. **Cohorts. Decided 2026-11-02.** Models are trained and evaluated
   separately in both cohorts (not trained on all and scored on a subset):
   **age ≥ 60 is primary** (85 CDR-0 Non-Demented, all rated); the full
   released cohort (266 Non-Demented, 147 unrated) is reported alongside as
   the literature’s condition.
3. **Grouping unit.** `OAS1_####`. `MR1` and `MR2` sessions and all repeat
   runs of a subject go to the same fold.
4. **Subject weighting.** Training samples subjects, not images, so that
   `OAS1_0254` (6 runs) and the `MR2` subjects (8 runs) do not dominate.
   Default: each epoch draws a fixed number of images per subject.
5. **Class imbalance.** Class-weighted loss on subject counts. No
   oversampling of individual images.
6. **Geometry.** Keep the 2:1 aspect ratio: crop to the head bounding box,
   pad to square, then resize (224 for ImageNet backbones). No squashing.
7. **Intensity.** Per-image z-score inside the head mask. Grayscale
   replicated to three channels for pretrained backbones.
8. **Skull and position. Decided 2026-11-02.** Primary analysis on the
   JPEGs as released (the literature’s condition), with background outside
   the head zeroed. Sensitivity analysis: brain-masked images, to
   test whether models depend on scalp, eyes, or head size. If OASIS-1
   volumes are used, take the skull-stripped, atlas-registered images from
   the same release.
9. **Slices.** Primary: all 61 indices with subject-level aggregation.
   Indices run from skull base (100) to near the vertex (160); in some
   subjects the top slices contain almost no brain (e.g. `OAS1_0267`
   slice 160) yet carry the subject’s label.
   Ablations: a fixed central band; and, with the volumes, slices chosen
   through the medial temporal lobe after registration.
10. **Augmentation.** Small rotation, translation, and intensity jitter
    only. No horizontal flips until checked (left–right asymmetry may carry
    signal).
11. **Leaked-protocol control.** Reproduce `main.py`’s image-level
    `random_split` with the same preprocessing as items 6–10, so the
    leaked-vs-grouped gap measures only the split.

## Training budget and compute

- Per model, per fold: fixed epoch cap (default 30) with early stopping on
  inner-validation subject-level macro-F1 (patience 5). AdamW, cosine
  schedule; learning rate and weight decay chosen by a small grid in the
  inner split, identical grid for every model.
- Runs: 4 deep models × 25 outer folds × 2 protocols × 2 cohorts = 400
  training runs, plus the SNN if kept, plus sensitivity runs.
- **Pilot timing (2026-11-02, 4× RTX 6000 Ada, bf16, cache on GPU, full
  cohort, 64 images per subject per epoch):** seconds per epoch — ResNet18
  ≈3, DenseNet121 ≈10, EfficientNet-B0 ≈15, ViT-B/16 ≈24. Leaked epochs
  (every training image) are ≈3–4× longer. Upper bound at 30 epochs with no
  early stopping: ≈20 GPU-hours grouped + ≈60 leaked, i.e. about one day on
  four GPUs. 5 × 5 repeats are affordable.
- Learning-rate grid: {1e-4, 3e-4, 1e-3}, selected per model on the inner
  validation sets of repeat 0 only, then fixed for all repeats.
- **Pilot sanity check (pilot only, not results; Non-Demented download
  incomplete, 3 epochs):** on one fold, ResNet18 under the leaked protocol
  reached 99.3% image accuracy and 100% subject-level accuracy, with 234 of
  236 test subjects also in training (reproducing the 99.4% run). The same
  model under the grouped protocol reached ≈66% image accuracy.
- Non-imaging baselines and Paper 3 linear probes are CPU-cheap; run them on
  every fold.

## Shared evaluation protocol (all three papers)

This replaces the earlier single frozen train/val/test split. With 21 Mild
and 58 Very Mild subjects, a 15% test set holds about 3 Mild and 9 Very Mild
people; one subject moves Mild recall by ~33 points, and five-model
comparisons on that set are not separable.

- **Splits.** Stratified, subject-grouped k-fold on `OAS1_####`, repeated
  (default 5 folds × 5 repeats). Model selection and tuning happen in a
  nested inner split of each training fold only. `src/` writes fold
  assignment files (subject id → repeat, fold), committed before any
  training.
- **Unit of scoring.** One prediction per subject. Collapse the `mpr`
  repeats and slices with a single rule fixed in advance (default: mean
  logits). Report the other rule (majority vote) as a sensitivity check.
- **Metrics.** Per-class precision, recall, F1; macro-F1; balanced accuracy;
  subject-level confusion matrix. Plain accuracy is reported but never the
  headline.
- **Uncertainty.** Bootstrap 95% CIs over subjects. Paired comparisons
  between models on the same subjects (McNemar per fold, corrected
  resampled t-test across folds).
- **Tasks.** (a) three-class Non-Demented / Very Mild / Mild;
  (b) binary CDR 0 vs CDR ≥ 0.5. CDR is ordinal, so also report an ordinal
  error measure (e.g. mean absolute CDR-step error) or read the confusion
  matrix as ordinal.
- **Moderate Dementia.** Two case studies, never a headline class.
- **Calibration.** Expected calibration error and a reliability plot, with
  Very Mild reported separately.
- **Cohorts.** Report the full cohort and an age ≥ 60 (or age-matched)
  cohort side by side.
- **Reproducibility.** Record seeds, exact preprocessing, and a hash of the
  image→subject inventory, so every number traces to a commit.
- **Pre-registration.** Commit this protocol, the aggregation rule, and the
  analysis plan to the repo before the first training run.

## Paper 1 pre-registration (frozen 2026-11-03, git tag `prereg-paper1`)

Everything above this point that concerns Paper 1 — data decisions,
training budget, shared evaluation protocol — is frozen at this tag, before
any main run. Later changes are listed in an amendment table here, dated,
and reported in the paper.

**Fixed inputs.**

- Inventory `data/inventory/images.csv`, SHA-256 `636c2b88…031d57`.
- Folds `data/folds/folds.csv` (5 × 5), SHA-256 `5bdc3d92…36b66a60`.
- Learning rates `reports/lr_choice.json`, chosen on repeat 0 inner
  validation only (`reports/lr_grid.csv`); everything else at
  `src/train.py` defaults.
- Models: ResNet18, DenseNet121, EfficientNet-B0, ViT-B/16 (ImageNet
  weights). The SNN is not run: no measured-cost justification exists yet.
- Runs: 4 models × 2 protocols (grouped, leaked) × 2 cohorts (age ≥ 60,
  full) × 5 repeats × 5 folds = 400.

**Primary cohort:** age ≥ 60. **Primary unit:** subject (mean logits).

**Primary outcomes** (per model, subject level, mean over repeats with 95%
bootstrap CI):

1. Binary CDR 0 vs ≥ 0.5 AUC.
2. 3-class (ND / VMD / MD) balanced accuracy.
3. Very Mild recall.

**Primary comparisons.**

- **C1 (leakage):** leaked vs grouped, same model and cohort; reported as
  the difference in each primary outcome and in image-level accuracy.
- **C2 (added value of images):** each grouped model vs the age + nWBV +
  eTIV baseline on the same folds (age ≥ 60: AUC 0.72, balanced accuracy
  0.51, VMD recall 0.29), as a paired difference with a subject-level
  bootstrap CI.
- Differences between the four architectures are secondary and reported
  without a winner unless a paired CI excludes zero.

**Hypotheses.**

- **H1.** The leaked protocol reports near-ceiling performance (image
  accuracy > 0.95) for every model; the grouped protocol does not.
- **H2.** In the age ≥ 60 cohort, no grouped image model exceeds the
  age + nWBV + eTIV baseline AUC by a CI that excludes zero.
- **H3.** Very Mild recall stays below 0.5 for every grouped model in the
  age ≥ 60 cohort.

These are predictions, not conclusions: the paper reports whichever way
they come out.

**Secondary (reported, not used for claims):** full cohort; ECE;
majority-vote aggregation; macro-F1; per-architecture comparisons;
Moderate case predictions.

## Three papers

Keep three. Do not add a fourth until 1–3 exist.

### Paper 1 — Leakage, age, and the early-stage ceiling

**Prior work this must go beyond.** Yagis et al. (2021, *Scientific
Reports*) already showed that slice-level splitting inflates 2D CNN accuracy
on OASIS. Wen et al. (2020, *Medical Image Analysis*) already built a
reproducible AD-CNN evaluation framework and documented leakage in the
literature. “Five architectures on a subject split” alone reads as a
replication.

**Question.** On OASIS-1 JPEGs, how much of reported staging performance is
explained by slice leakage and by age, per architecture and per class, and
what is left for Very Mild once both are removed?

**Contribution (the three results together).**

1. **Leaked vs subject protocol, run on purpose.** Train every model under
   both the notebooks’ slice-level `random_split` and the subject-grouped
   protocol. The per-architecture, per-class gap (Very Mild especially) is a
   result. Elikem’s 99.4% becomes the control condition.
2. **Non-imaging baselines.** Logistic regression on (i) age only and
   (ii) age + nWBV + eTIV from the public OASIS-1 table, same folds. MMSE is
   excluded (too close to the label). If these approach the CNNs at subject
   level, that is a headline finding.
3. **Early-stage ceiling.** Very Mild recall, calibration, and confusion
   with Non-Demented, in the full and age ≥ 60 cohorts.

**Models (fixed list).** ResNet18, DenseNet121, EfficientNet-B0, ViT-B/16,
and the snnTorch spiking network **only if** it is given a stated reason
(measured energy/compute cost alongside accuracy). Otherwise drop it; do not
keep it because the notebooks had it. Do not add Swin, ConvNeXt, or extra
CNNs. Protocol, not architecture count, is the failure mode.

Same preprocessing, same folds, same training budget for every model.

**Optional, only if cheap.**

- A classical texture or radiomics baseline on the same folds (the Liu/Basaia
  vs Nielsen contradiction already in the notes).
- With OASIS-1 volumes: anatomy-based slice selection (through the
  hippocampus / medial temporal lobe) instead of fixed indices 100–160, and
  a small multi-slice or 3D ablation.

**Limitations to state.** Single site, single visit, no external test set
unless OASIS-3/ADNI access is obtained. Paper 2 criticises others for
exactly this, so Paper 1 must say it plainly.

**What the Word draft cannot keep.** Per-class figures of 97–100%, “subject-
level splitting,” and Moderate Dementia as a reliable class. Those numbers
come from leaked slices and two people.

**Reuse of the draft.** Full review in `legacy/manuscript_review.md`
(2026-11-03). About 30% of the text carries over: intro ¶2–3, background
§2.1–2.3, and discussion §6.1–6.2, after verifying their cited statistics.
Abstract, dataset, methods, results, §6.3, and conclusions are rewritten.
The draft also wrongly calls OASIS-1 longitudinal, claims identical
preprocessing across models, and promises energy results it never reports.

**First code.** `src/` subject parser, inventory, and fold files. No
training until those exist.

### Paper 2 — Evaluation review

**Prior work this must go beyond.** Wen et al. (2020) already audited data
splitting and leakage in AD deep-learning papers up to ~2019. Generic PRISMA
reviews of “deep learning for Alzheimer’s” also exist; copies are in the
literature folder.

**Design (decided 2026-11-03).** Systematic methodological review
(meta-research), PRISMA 2020, registered on OSF before screening. Full
protocol: `papers/02-evaluation-review/protocol.md`.

**Question.** In deep-learning classification of AD / MCI from structural
MRI, 2018–2026: what share of studies split by subject, can that be
verified, is very mild / MCI performance reported separately, is a second
dataset used, and do leakage-prone studies report higher accuracy? The
2018–2020 window overlaps Wen et al. (2020) for a before/after comparison.

**Method in brief.**

- Sources: PubMed, Scopus, Web of Science, IEEE Xplore, plus a Kaggle
  supplementary search. PubMed scoping count: 1,575 records (2018–2026);
  expect ≈4,000–6,000 after deduplication across sources.
- Screening: random sample of records in a fixed, committed order per
  period, title/abstract then full text, until 50 eligible studies per
  period (≈270 records screened instead of 6,894). Single reviewer
  (A. Tang); test–retest calibration on 100 records; single-reviewer design
  reported as a limitation. Number of eligible studies is estimated, not
  counted.
- The existing ≈24-paper collection is not the sample; its 15 in-scope
  papers are the known items the search must retrieve (12/12 validation
  papers retrieved after merging).
- Full text: random sample of 100 eligible studies, 50 from 2018–2020 and
  50 from 2021–2026 (before/after Wen et al. 2020).
- Extraction form of 17 items mapped to TRIPOD+AI; 20% re-extracted after
  ≥ 14 days (intra-rater agreement);
  mechanical leakage-risk rule (low / high / unclear).
- No meta-analysis of accuracy; proportions, trends, and the
  accuracy-vs-leakage-risk association.

Seed and related-work material: the seven-paper notes (`synthesis`,
`contradiction_analysis`, `methodology_comparison`, `research_gaps`) and the
draft manuscript’s §6.4–7 (see `legacy/manuscript_review.md`). The IEEE
“Targeted publications” files are recommender printouts, not articles. The
file `Alzheimer's ML lit review .docx` has no body text.

If the screening load is too large this year, publish the same argument as a
critical review of 25–40 papers and do not call it systematic.

This is the lowest-risk publication and does not wait on GPUs.

### Paper 3 — Foundation-model features vs task-trained CNNs

**Expectation.** Zero-shot prompting on single axial JPEGs to separate CDR 0
from CDR 0.5 will very likely be near chance. Plan the paper so a negative
result is still a result: linear probes are the main experiment, zero-shot
is a floor.

**Question.** On the same subjects, classes, and folds as Paper 1, do frozen
foundation-model features match the trained classifiers on Very Mild, and do
they make the same errors?

**Conditions.**

1. Frozen CLIP image encoder + linear head on the Paper 1 folds.
2. Frozen medical encoder (e.g. BiomedCLIP) + the same head and folds.
3. Frozen self-supervised general encoder (DINOv2) + the same head and
   folds: a non-medical, non-language reference point.
4. Zero-shot prompt over the class descriptions; no OASIS training (floor).

Optional, decided when Paper 3 is designed: frozen features from a
pretrained diffusion model (e.g. a diffusion-transformer or latent-diffusion
backbone) + the same linear head and folds, as one more encoder. Cheap; it
is a representation comparison, not image generation.

Score one prediction per subject with the shared protocol. Compare error
overlap with Paper 1 models on Very Mild subjects (which people are missed,
not only how many). A generative report model (LLaVA-Med) is later work, and
only if 1–4 already differ.

A prompt on one cerebellar slice is not a clinical claim; subject-level
aggregation is required here too.

**Fallback.** If results are uniformly null, keep this as a dissertation
chapter rather than forcing a standalone paper.

## Out of scope on this dataset

| Idea | Why not now |
|---|---|
| World model of disease progression | One timepoint per person. `MR2` is a same-week reliability rescan and `mpr-*` are repeat runs, not follow-up visits. Needs OASIS-2/3 or ADNI. |
| Full 3D CNN study | Needs volumes. A small 3D ablation in Paper 1 is allowed once OASIS-1 volumes are downloaded. |
| LoRA / Optuna as their own papers | Tuning lives inside the nested CV of Paper 1, not as separate studies. |
| GRAD-CAM-only paper | Figures inside Paper 1. |
| sMRI+fMRI, amyloid-PET, MCI conversion | Not in this folder. Dissertation future work. |
| Other disease folders (calculus, thyroid, hypertension) | Not this project. |
| Diffusion transformers in Paper 1 | Generative, not a classifier. Adding them dilutes the protocol finding, and synthetic augmentation would need a generator trained inside each of 25 training folds on ≈15–45 VMD/MD people. See below. |

Slice-sequence prediction (infer the next axial cut) is 3D context, not a
world model. It may be an ablation in Paper 1. A video-model encoder used as
a frozen backbone is another encoder in Paper 3. Neither is a progression
study.

**Diffusion models: future work (after Papers 1–3).** The question worth
asking is “does synthetic early-stage data help when evaluation is
honest?”: a generator trained only on each training fold’s subjects, with
Very Mild recall measured under the grouped protocol against the committed
baselines. It is better done on the OASIS-1 3D volumes, starting from a
pretrained brain-MRI latent diffusion model (Pinaya et al. 2022, trained on
UK Biobank; check licence and availability) than on unregistered JPEG
slices. The same generator could produce counterfactuals (“this brain at
CDR 0”) for interpretability. Not started until Papers 1–3 exist.

## Dissertation mapping

- Related work / literature chapter ← Paper 2
- Methods + results chapter ← Paper 1 (leakage, age baselines, ceiling)
- Extension chapter ← Paper 3
- Discussion: early-stage ceiling, leakage, age confounding, what this JPEG
  release cannot answer (progression, 3D, multi-site)

## Order of work

Done (2026-11-02): subject inventory from the saved file list
(`data/inventory/`), reproduction of the leaked 99.4% split, demographics
join.

1. Done (2026-11-02): demographics joined (`data/oasis_cross-sectional.csv`,
   Kaggle `jboysen/mri-and-alzheimers`); labels verified; age structure
   confirmed. Data decisions 2 and 8 settled 2026-11-02.
2. Finish the Drive copy; rerun `src/build_inventory.py --data-dir` and check
   the hash matches the committed inventory.
2b. Done (2026-11-02): fold files (`src/make_folds.py`) and non-imaging
   baselines (`src/baselines.py`, results above).
3. Done (2026-11-02): image pipeline — `src/preprocess.py` (cache),
   `src/data.py` (folds, sampling, augmentation), `src/train.py` (one model,
   one fold, both protocols, both cohorts), `src/metrics.py` (shared with
   the baselines).
4. Done (2026-11-02): timing pilot (above). Remaining: finish the Drive copy
   and rerun `src/preprocess.py`; run the LR grid on repeat 0. Commit the
   pre-registration (Data decisions, training budget, evaluation protocol)
   before any deep model is trained.
5. Paper 2, in parallel with everything below (single reviewer, A. Tang):
   protocol v1.0; searches merged (6,894 records); calibration round 1
   done 2026-11-03; screening order fixed. Next: calibration round 2 by
   Elikem as independent second rater (calibration only), inter-rater κ,
   OSF registration, then random-sample screening.
6. LaTeX skeletons for the three papers (results tables empty).
7. Paper 1: train every model under both the leaked image split and the
   subject-grouped folds. Decide on the SNN (justify with measured cost, or
   drop). Then the skull/position and slice sensitivity runs.
8. Optional: download OASIS-1 volumes for brain-masked / registered images
   and medial-temporal slices. Request OASIS-3 or ADNI access early if an
   external test set is wanted.
9. Paper 3 linear probes and zero-shot on the same folds.
10. Fill results and discussion. Do not copy notebook accuracy into the
    manuscripts.

## Key references

- Yagis E. et al. (2021). Effect of data leakage in brain MRI classification
  using 2D convolutional neural networks. *Scientific Reports* 11, 22544.
- Wen J. et al. (2020). Convolutional neural networks for classification of
  Alzheimer’s disease: Overview and reproducible evaluation. *Medical Image
  Analysis* 63, 101694.
- Marcus D. S. et al. (2007). Open Access Series of Imaging Studies (OASIS):
  cross-sectional MRI data in young, middle aged, nondemented, and demented
  older adults. *Journal of Cognitive Neuroscience* 19(9), 1498–1507.

## Original materials (local, gitignored)

- `drive-folder/Deep Learning for Alzheimer's Disease Classification from MRI Imaging.docx`
- `drive-folder/First Az Models/`, `Model 2/`, `Model 2 completed/`, `Dementia XAI/`
- `drive-folder/Papers comparison/`
- `drive-folder/Alzheimer's ML lit review articles/` and `dementia research/`
- `drive-folder/TestAT/` (images, `main.py`, one leaked 99.4% run)
