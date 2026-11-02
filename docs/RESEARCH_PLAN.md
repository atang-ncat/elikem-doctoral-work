# Research plan

This file is the working plan for the dissertation and the three papers.
It reflects what is actually in the Drive dump, not the claims in the Word
draft.

## Goal

Reimplement the OASIS MRI staging study so the results can be defended, then
write three papers in LaTeX and the matching dissertation chapters. The
scientific claim is that headline accuracy on this dataset is misleading, and
that early-stage dementia (Very Mild) is the class that matters.

Elikem’s notebooks and the Word manuscript are source material. They are not
the final experiments or the final text.

## What the data actually is

Local copy: `drive-folder/TestAT/Data/` (gitignored; download may still be
running).

| Fact | Implication |
|---|---|
| Files are 496×248 JPEGs, not NIfTI volumes | 2D slice models only, unless original OASIS volumes are obtained later |
| Name pattern `OAS1_0268_MR1_mpr-3_127.jpg` | Subject, visit, repeat acquisition, slice index are recoverable |
| All files are `MR1` | One visit per person; no progression labels |
| `mpr-1`–`mpr-4` | Repeats of the same visit, not later years |
| Slice indices 100–160 (61 positions) | Mid-to-inferior axial cuts; many slices are not hippocampal |
| Four class folders | Non-Demented, Very Mild Dementia, Mild Dementia, Moderate Dementia |
| Moderate Dementia = 2 subjects | Cannot support a “100% on moderate” headline |
| No subject appears in two classes | Labels are exclusive |
| No age, sex, or CDR table in the JPEGs | Join public OASIS-1 demographics on `OAS1_####` before reporting |
| Notebooks saw 56,069 then 86,437 images | ~350 people counted across repeats and slices |

A finished subject is typically 61 slices × up to 4 repeats ≈ 244 near-copy
images of one brain. Scoring slices as independent cases inflates N and leaks
identity.

The saved `TestAT` run reports 99.4% validation accuracy with a random slice
split. The manuscript says evaluation was subject-level. Every notebook uses
`random_split` on images. Those two statements cannot both stand.

## Three papers

Keep three. Do not add a fourth until 1–3 exist.

### Paper 1 — Architecture comparison

**Question.** On OASIS-1 JPEGs, with every slice from a person in only one
split, how do five architectures stage Non-Demented, Very Mild, and Mild
dementia?

**Models (fixed list).** ResNet18, DenseNet121, EfficientNet-B0, snnTorch
spiking network, ViT-B/16. Do not add Swin, ConvNeXt, or extra CNNs. The
notebooks already show that protocol, not architecture count, is the failure
mode.

**Protocol.**

- Split by `OAS1_####`, stratified by class.
- Collapse the four `mpr` repeats and the 61 slices to one prediction per
  subject before scoring (majority vote or mean logits).
- Report per-class precision, recall, F1, and a confusion matrix at the
  subject level.
- Treat Moderate Dementia as two case studies, not as a fourth headline class.
- Join OASIS-1 age and CDR. Younger nondemented adults mixed with older
  patients will otherwise look like “easy” Non-Demented accuracy.
- Same preprocessing, same splits, same training budget for all five models.

**Optional sixth method, only if cheap.** A classical texture or radiomics
baseline on the same split. That is the contradiction already in the notes
(Liu/Basaia vs Nielsen). Another deep backbone is not.

**What the Word draft cannot keep.** Per-class figures of 97–100%, “subject-
level splitting,” and Moderate Dementia as a reliable class. Those numbers
come from leaked slices and two people.

**First code.** `src/` subject parser and split file. No training until that
exists.

### Paper 2 — Evaluation review

**Question.** In Alzheimer’s MRI deep-learning papers, how is data split, how
is early-stage performance reported, and how often is a second dataset used?

**Not this paper.** A PRISMA census of “deep learning for Alzheimer’s.” That
review already exists; copies are in the literature folder.

**Do this instead.** A review with search string, dates, inclusion rules, and
a flow diagram, aimed at evaluation practice:

- slice split vs subject split
- whether MCI / Very Mild is isolated from overall accuracy
- external validation vs single-site OASIS/Kaggle numbers

Use the seven-paper notes (`synthesis`, `contradiction_analysis`,
`methodology_comparison`, `research_gaps`) as the seed set. Widen only along
that question. The IEEE “Targeted publications” files are recommender
printouts, not articles. The file `Alzheimer's ML lit review .docx` has no
body text.

If the screening load is too large this year, publish the same argument as a
critical review of 25–40 papers and do not call it systematic.

### Paper 3 — Vision-language models

**Question.** On the same subjects, classes, and split as Paper 1, do
vision-language models change the Very Mild errors of the five trained
classifiers, or repeat them?

**Three conditions.**

1. Frozen CLIP image encoder + linear head trained on the subject split.
2. Frozen medical encoder (e.g. BiomedCLIP) + the same head and split.
3. Zero-shot prompt over the three class descriptions; no OASIS training.

Score one vote per subject, same metrics as Paper 1. A generative report
model (LLaVA-Med) is later work, and only if 1–3 already differ.

These JPEGs are valid inputs for that experiment. A prompt on one cerebellar
slice is not a clinical claim; subject-level aggregation is required here too.

## Out of scope on this dataset

| Idea | Why not now |
|---|---|
| World model of disease progression | Every file is `MR1`. Repeats are `mpr-*`, not follow-up visits. Needs OASIS-2 or ADNI. |
| 3D CNNs | This dump is JPEGs. Needs original volumes. |
| LoRA / Optuna as their own papers | Ablations inside Paper 1, and only after the subject split exists. |
| GRAD-CAM-only paper | Figures inside Paper 1. |
| sMRI+fMRI, amyloid-PET, MCI conversion | Not in this folder. Dissertation future work. |
| Other disease folders (calculus, thyroid, hypertension) | Not this project. |

Slice-sequence prediction (infer the next axial cut) is 3D context, not a
world model. It may be an ablation in Paper 1. A video-model encoder used as
a frozen backbone is another encoder in Paper 3. Neither is a progression
study.

## Dissertation mapping

- Related work / literature chapter ← Paper 2
- Methods + results chapter ← Paper 1
- Extension chapter ← Paper 3
- Discussion: early-stage ceiling, leakage, what this JPEG release cannot
  answer (progression, 3D, multi-site)

## Order of work

1. Finish the Drive copy. Inventory subjects per class. Join OASIS-1
   demographics.
2. Write `src` subject-level dataset and frozen split files.
3. LaTeX skeletons for the three papers (results tables empty).
4. Retrain the five models on the frozen split (Paper 1).
5. Screen and write Paper 2 in parallel; it does not wait on GPUs.
6. Run Paper 3 on the same split.
7. Fill results and discussion. Do not copy notebook accuracy into the
   manuscripts.

## Original materials (local, gitignored)

- `drive-folder/Deep Learning for Alzheimer's Disease Classification from MRI Imaging.docx`
- `drive-folder/First Az Models/`, `Model 2/`, `Model 2 completed/`, `Dementia XAI/`
- `drive-folder/Papers comparison/`
- `drive-folder/Alzheimer's ML lit review articles/` and `dementia research/`
- `drive-folder/TestAT/` (images, `main.py`, one leaked 99.4% run)
