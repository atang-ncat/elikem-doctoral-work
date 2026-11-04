# Screening guide (title and abstract)

Companion to `protocol.md` §3 and §6. Version 3, 2026-11-03 (inter-rater calibration). If a case comes
up that this guide does not settle, decide it, write the ruling under
“Rulings added during screening” with the record ID, and apply it the same
way from then on.

## The rule

**Include unless the title and abstract show the record fails a criterion.**
When unsure, include and tick *uncertain*. Excluding a relevant paper is
the costly error here; a wrong inclusion only costs one full-text check.

## Six questions, in order

Stop at the first “no”. That criterion is the exclusion reason.

| # | Question | “No” means exclude with reason |
|---|---|---|
| 1 | Is it a **primary study** that trains and evaluates a model? (Not a review, survey, editorial, protocol, dataset paper, or challenge summary.) | `design` |
| 2 | Is it a **peer-reviewed journal article or full conference paper** in English? (Not a book chapter, thesis, preprint, or abstract-only.) | `publication` |
| 3 | Are the subjects **human**? | `population` |
| 4 | Is **structural MRI** (T1, or images derived from it) an input, with an MRI-based result? | `input` |
| 5 | Is the model a **deep neural network**? | `method` |
| 6 | Does it **classify** AD, dementia stage, or MCI against at least one other class? | `task` |

## Borderline cases

| Case | Decision |
|---|---|
| Abstract says “brain images”, “medical images”, “scans”, or names only ADNI/OASIS/AIBL/Kaggle, no modality | **Include**, uncertain (modality is checked at full text) |
| Kaggle “Alzheimer’s Dataset (4 class of images)” or the Kaggle OASIS JPEGs | **Include** (MRI-derived images) |
| Kaggle tabular / clinical Alzheimer’s dataset (no images) | Exclude: `input` |
| Multimodal: MRI + PET, CSF, genetics, or clinical scores | **Include** if an MRI-based model or an MRI-containing model is evaluated |
| PET only, fMRI only, DTI only, EEG, speech, retina, gait, handwriting | Exclude: `input` |
| Structural MRI + fMRI or DTI | **Include** |
| MRI-derived features (FreeSurfer volumes, thickness, radiomics) into a deep network | **Include** |
| The same features into SVM, random forest, XGBoost, logistic regression only | Exclude: `method` |
| Deep features (pretrained CNN) + SVM or other learned classifier | **Include** (protocol §3: deep features with a learned classifier) |
| Classical ML and deep models compared | **Include** (a deep model is evaluated) |
| Segmentation, registration, super-resolution, or synthesis **only** | Exclude: `task` |
| Segmentation or synthesis **plus** a reported AD/MCI classification | **Include** |
| GAN or diffusion augmentation evaluated by a classifier | **Include** |
| Brain-age regression, MMSE/ADAS regression, time-to-event only | Exclude: `task` |
| MCI conversion (sMCI vs pMCI, CN-to-MCI progression) as a classification | **Include** |
| Other dementias only (FTD, Lewy body, vascular, PD) without an AD or MCI class | Exclude: `task` |
| Multi-class including AD among other dementias | **Include** |
| Explainability, federated learning, quantisation, or hardware papers that train and evaluate an AD classifier | **Include** |
| Conference paper and later journal extension (both in the set) | **Include both** here; resolved at full text |
| Springer LNCS / LNNS / CCIS proceedings (sometimes typed as a chapter) | **Include** (a conference paper); a true edited-book chapter: `publication` |
| English abstract, non-English full text | **Include** here; excluded at full text if the paper is not in English |
| Retraction notice or retracted paper | Exclude: `publication` |
| Animal models (mice, rats) | Exclude: `population` |

## Exclusion-reason codes

Use these exact words: `design`, `publication`, `population`, `input`,
`method`, `task`. Use one code, the first that applies in the order above.

## Calibration rounds (protocol §6.1)

1. **Round 1 (A. Tang, done 2026-11-03).** Labelled in
   `search/processed/calibration_round1.html` (built by
   `search/make_label_page.py round1`). Keys: `I`/`E`, `1`–`6` for the
   reason, `U`, arrow keys. **Save CSV** downloads
   `calibration_round1_labels.csv`.
2. **Round 2 (second rater, Elikem, calibration only).** Elikem receives two files:
   this guide and `search/processed/calibration_round2.html` (same 100
   records, different order; self-contained, works offline in Chrome or
   Firefox). Elikem labels independently: no access to round 1, no discussion
   of records until both rounds are in. **Save CSV** downloads
   `calibration_round2_labels.csv`, which Elikem sends back. The page embeds
   abstracts: share it only within the team, not publicly.
3. Tell Claude; inter-rater κ is computed and every disagreement is
   listed. Discuss them against §3; clarifications go into this guide
   (new version, dated) before the main screening starts. If κ < 0.6,
   50 more records go through both raters.

## Main screening: random sample in a fixed order (protocol §6.2)

Two lists, one per period, each shuffled once and fixed in
`search/screening_order.csv`. Work down a list **in order, never skipping**.

1. **Title/abstract batch.** Open the batch page in Chrome, e.g.
   `search/processed/screen_2018-2020_b1.html` (positions 1–160) or
   `screen_2021-2026_b1.html` (positions 1–130). Label every record with the
   same six questions. **Save CSV** downloads `screen_…_b1_labels.csv`.
2. **Full text, in the same order.** For each title/abstract inclusion,
   get the PDF and decide eligibility against §3 (full-text reasons add
   `duplicate` and `not retrievable`). Claude keeps the full-text log
   (`search/labels/fulltext_<period>.csv`); you give the decision, reason,
   and uncertain flag per record.
3. **Stop a period at 50 eligible full texts.** If a batch runs out first,
   Claude makes the next batch (b2, b3, …), continuing from the next
   position.
4. Uncertain full-text decisions are re-assessed at least 7 days later.

Expected: about 150 records (2018–2020) and 120 (2021–2026) at
title/abstract, about 130 full texts in total.

## Working habits

- About 20–40 seconds per record. Most exclusions are obvious from the
  title.
- Sessions of at most 45 minutes; note the date and number of records per
  session (needed for the methods section and to spot fatigue).
- Do not look up full texts during title/abstract screening.

## Rulings added during screening

| Date | Record ID | Case | Ruling |
|---|---|---|---|
| 2026-11-03 | R00736-e2b4f4 | Calibration: SNP-only model in an IEEE conference proceedings; coded `publication` (round 1) vs `input` (round 2) | `input`. Papers in IEEE/ACM/Springer conference proceedings pass question 2; use the first question that fails, in order |
| 2026-11-04 | R06219-0ebbc8 | Full text: 2-page IEEE SysCon paper with methods and results (position 23) | Exclude: `publication`. Papers of 2 pages or fewer are not full conference papers (protocol v1.5). Longer short papers with full methods and results still pass |
