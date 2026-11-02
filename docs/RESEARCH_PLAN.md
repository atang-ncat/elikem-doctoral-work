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

Local copy: `drive-folder/TestAT/Data/` (gitignored; download may still be
running).

| Fact | Implication |
|---|---|
| Files are 496×248 JPEGs, not NIfTI volumes | 2D slice models on this copy; volumes are obtainable (see below) |
| Name pattern `OAS1_0268_MR1_mpr-3_127.jpg` | Subject, visit, repeat acquisition, slice index are recoverable |
| All files are `MR1` | One visit per person; no progression labels |
| `mpr-1`–`mpr-4` | Repeats of the same visit, not later years |
| Slice indices 100–160 (61 positions) | Fixed index range, not anatomy; many slices are not hippocampal |
| Four class folders | Non-Demented, Very Mild Dementia, Mild Dementia, Moderate Dementia |
| Moderate Dementia = 2 subjects | Cannot support a “100% on moderate” headline |
| No subject appears in two classes | Labels are exclusive |
| No age, sex, or CDR table in the JPEGs | Join public OASIS-1 demographics on `OAS1_####` before reporting |
| Notebooks saw 56,069 then 86,437 images | 86,437 matches the public Kaggle “OASIS Alzheimer’s” release |

A finished subject is typically 61 slices × up to 4 repeats ≈ 244 near-copy
images of one brain. Scoring slices as independent cases inflates N and leaks
identity.

**Expected subject counts (verify in the inventory).** The Kaggle release
has about 67.2k / 13.7k / 5.0k / 488 images per class. At ≈244 images per
subject that is roughly **275 Non-Demented, 56 Very Mild, 21 Mild,
2 Moderate**. Every design decision below assumes counts this small. If the
inventory disagrees, revise this section first.

**Age structure.** OASIS-1 includes young adults (18–59) who are effectively
all CDR 0. Dementia classes are 60+ only. Age alone will therefore separate
much of Non-Demented from the other classes.

The saved `TestAT` run reports 99.4% validation accuracy with a random slice
split. The manuscript says evaluation was subject-level. Every notebook uses
`random_split` on images. Those two statements cannot both stand.

**Original volumes.** OASIS-1 is openly downloadable from oasis-brains.org
without a data use agreement. Obtaining the volumes is cheap and enables
anatomy-based slice selection and a 3D ablation. OASIS-3 and ADNI need a DUA
and are the only realistic external test sets.

## Shared evaluation protocol (all three papers)

This replaces the earlier single frozen train/val/test split. With ~21 Mild
and ~56 Very Mild subjects, a 15% test set holds about 3 Mild and 8 Very Mild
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

**First code.** `src/` subject parser, inventory, and fold files. No
training until those exist.

### Paper 2 — Evaluation review

**Prior work this must go beyond.** Wen et al. (2020) already audited data
splitting and leakage in AD deep-learning papers up to ~2019. Generic PRISMA
reviews of “deep learning for Alzheimer’s” also exist; copies are in the
literature folder.

**Question.** Since 2020, in Alzheimer’s MRI deep-learning papers, how is
data split, how is early-stage (Very Mild / MCI) performance reported, and
how often is a second dataset used, and did any of this improve after the
leakage warnings?

**Scope and method.** A review with search string, dates, inclusion rules,
and a flow diagram, focused on evaluation practice:

- slice split vs subject split (and whether the split is stated at all)
- whether MCI / Very Mild is isolated from overall accuracy
- external validation vs single-site OASIS/Kaggle numbers
- papers built on the Kaggle OASIS and Kaggle ADNI-derived image releases,
  named explicitly in the search strategy (this is where most inflated
  numbers originate)
- transformer and foundation-model papers as a separate stratum

Use the seven-paper notes (`synthesis`, `contradiction_analysis`,
`methodology_comparison`, `research_gaps`) as the seed set. Widen only along
that question. The IEEE “Targeted publications” files are recommender
printouts, not articles. The file `Alzheimer's ML lit review .docx` has no
body text.

If the screening load is too large this year, publish the same argument as a
critical review of 25–40 papers and do not call it systematic.

This is the lowest-risk publication and does not wait on GPUs. Start it now.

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
| World model of disease progression | Every file is `MR1`. Repeats are `mpr-*`, not follow-up visits. Needs OASIS-2/3 or ADNI. |
| Full 3D CNN study | Needs volumes. A small 3D ablation in Paper 1 is allowed once OASIS-1 volumes are downloaded. |
| LoRA / Optuna as their own papers | Tuning lives inside the nested CV of Paper 1, not as separate studies. |
| GRAD-CAM-only paper | Figures inside Paper 1. |
| sMRI+fMRI, amyloid-PET, MCI conversion | Not in this folder. Dissertation future work. |
| Other disease folders (calculus, thyroid, hypertension) | Not this project. |

Slice-sequence prediction (infer the next axial cut) is 3D context, not a
world model. It may be an ablation in Paper 1. A video-model encoder used as
a frozen backbone is another encoder in Paper 3. Neither is a progression
study.

## Dissertation mapping

- Related work / literature chapter ← Paper 2
- Methods + results chapter ← Paper 1 (leakage, age baselines, ceiling)
- Extension chapter ← Paper 3
- Discussion: early-stage ceiling, leakage, age confounding, what this JPEG
  release cannot answer (progression, 3D, multi-site)

## Order of work

1. Finish the Drive copy. Inventory subjects per class and slices per
   subject; confirm the expected counts above. Join OASIS-1 demographics
   (age, sex, CDR, MMSE, nWBV, eTIV).
2. Write the `src` subject-level dataset, repeated grouped fold files, and
   the age / age + nWBV / eTIV baselines. Commit the evaluation protocol
   (pre-registration) before any deep model is trained.
3. Start Paper 2 screening now, in parallel with everything below.
4. LaTeX skeletons for the three papers (results tables empty).
5. Paper 1: train every model under both the leaked slice split and the
   subject-grouped folds. Decide on the SNN (justify with measured cost, or
   drop).
6. Optional: download OASIS-1 volumes for anatomy-based slices / 3D ablation.
   Request OASIS-3 or ADNI access early if an external test set is wanted.
7. Paper 3 linear probes and zero-shot on the same folds.
8. Fill results and discussion. Do not copy notebook accuracy into the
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
