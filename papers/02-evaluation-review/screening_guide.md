# Screening guide (title and abstract)

Companion to `protocol.md` §3 and §6. Version 1, 2026-11-03. If a case comes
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

1. Open `search/processed/calibration_round1.html` in Chrome (built by
   `search/make_label_page.py round1`). Label each record: Include or
   Exclude + reason, uncertain if needed. Keys: `I`/`E`, `1`–`6` for the
   reason, `U`, arrow keys. Answers are kept while you work; **Save CSV**
   downloads `calibration_round1_labels.csv` to `~/Downloads`.
   (Alternative: fill in `calibration_round1.csv` in LibreOffice Calc.)
2. Do not open round 1 again. At least 7 days later, fill in
   `calibration_round2.csv` (same records, different order).
3. Tell Claude; κ is computed and any disagreements are reviewed against
   this guide. Clarifications go into the guide (new version, dated)
   before ASReview screening starts.

## ASReview set-up (after calibration and OSF registration)

1. Start the server: `papers/02-evaluation-review/asreview_lab.sh`, tunnel
   port 5000, open http://127.0.0.1:5000.
2. New project → import `search/processed/asreview_import.csv`.
3. Prior knowledge, **relevant** (search by title): the three seed papers
   in `search/asreview_prior_knowledge.csv`:
   - *DeepCurvMRI: Deep convolutional curvelet transform-based MRI
     approach for early detection of Alzheimer’s disease* (2023)
   - *ML-driven Alzheimer’s disease prediction: A deep ensemble modeling
     approach* (2025)
   - *An integrated predictive model for Alzheimer’s disease progression
     from cognitively normal subjects using generated MRI and
     interpretable AI* (2025)
4. Prior knowledge, **irrelevant**: three records you excluded with
   certainty in calibration round 1, chosen at random by Claude.
5. Keep the default model and write down what ASReview shows (feature
   extractor, classifier, query strategy) for the methods section.
6. Use the same six questions; in ASReview, add the reason code and
   “uncertain” as a note on the record.

## Stopping rule (protocol §6.2), tally as you go

- [ ] At least 10% screened (≥ 690 records)
- [ ] 200 consecutive irrelevant records
- [ ] Switch model; 50 further consecutive irrelevant records
- [ ] Random check of 200 unscreened records (Claude draws them): none
      relevant. If any is relevant, go back to the 200-in-a-row step.

## Working habits

- About 20–40 seconds per record. Most exclusions are obvious from the
  title.
- Sessions of at most 45 minutes; note the date and number of records per
  session (needed for the methods section and to spot fatigue).
- Do not look up full texts during title/abstract screening.

## Rulings added during screening

| Date | Record ID | Case | Ruling |
|---|---|---|---|
| | | | |
