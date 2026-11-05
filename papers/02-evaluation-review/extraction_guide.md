# Extraction guide (protocol §7)

How to fill the extraction sheet for the 100 sampled studies. The items are
E1–E17 of protocol §7.2. This guide fixes what each value means so the same
paper gets the same answer on re-extraction. Rulings added during extraction
go in the table at the end, dated.

**General rules**

- Extract **only what the paper reports**: the main text, its supplement, and
  linked code if a link is given. Do not contact authors. Do not infer from
  other papers by the same group.
- *Not reported* (`nr`) is a valid answer, not missing data.
- When a paper reports several experiments, extract the **primary
  experiment**: the one in the title or abstract, or else the one with the
  headline result (E15). Record the others in the notes.
- Give the **evidence** for E8, E9, E10 and E15: the page or section and a
  short quote or paraphrase (for example, `p4 §3.2 "randomly divided 80/20"`).
  These items decide the leakage-risk rating, and re-extraction is checked
  against them.
- Tick **uncertain** when the text supports more than one answer. Note
  which answers and why.
- Time: about 15–25 minutes per paper. Read the abstract, then the methods
  (data, preprocessing, split, training, evaluation), then the results
  tables. Search the PDF for *split*, *fold*, *subject*, *patient*, *random*,
  *slice*, *augment*, *test*, *validation*, *github*.

## Items

**E1 Bibliographic.** Pre-filled from the records (year, venue, venue type,
DOI). Correct them if the PDF disagrees (for example, a journal extension of
a conference paper).

**E2 Datasets.** Every dataset used to train or test the primary
experiment. Values: `ADNI`, `OASIS-1`, `OASIS-2`, `OASIS-3`, `OASIS-unspec`
(the paper says only "OASIS"), `AIBL`, `NACC`, `UKB`, `Kaggle-OASIS` (the
pre-sliced OASIS-1 JPEG release, 86,437 or about 80,000 images in four
folders), `Kaggle-4class` ("Alzheimer's Dataset (4 class of Images)",
about 6,400 images, 176×208 pixels), `other` (name it), `unclear`.

- A paper that says "OASIS" but describes four folders of JPEGs labelled
  Non/Very Mild/Mild/Moderate Demented is `Kaggle-OASIS`. The same folders
  at about 6,400 images are `Kaggle-4class`.
- When a paper cites Kaggle but the class names and counts do not match
  either release, choose `other` and say so.

**E3 Input.** The unit fed to the network: `2D` (single slices), `2.5D`
(several neighbouring slices or three orthogonal planes stacked as
channels), `3D` (whole volume or a large sub-volume), `patch` (many small
3D or 2D patches per scan), `ROI` (a region such as the hippocampus),
`features` (volumes, thickness or other MRI-derived numbers), `unclear`.
More than one value is allowed for multi-branch models.

**E4 Task.** All classification tasks reported, as class lists separated by
slashes (`CN/AD`, `CN/MCI/AD`, `sMCI/pMCI`, `ND/VMD/MD/MoD`). The
**primary task** is the one E15 reports.

**E5 Sample size.** Whether the number of **subjects** (people) is reported
(`y`/`n`), and the numbers of subjects, scans and images as reported. A
paper that reports only images (for example, "6,400 images") is `n` for
subjects. Do not compute subject counts from the dataset description.

**E6 Architecture.** Family: `CNN-2D`, `CNN-3D`, `transformer`, `hybrid`
(CNN plus transformer or attention blocks as a main component), `RNN`,
`GNN`, `autoencoder`, `SNN`, `deep-features+classical` (a deep network as
feature extractor with an SVM, random forest or similar), `other`.
Pretrained: `y` (give the source, for example ImageNet), `n`, or `nr`.

**E7 Evaluation design.** `holdout` (one train/test or train/val/test
split), `kfold`, `repeated-kfold`, `LOSO` (leave one subject out), `other`
(name it), `unclear`.

**E8 Split unit (key item).** The unit the split is made on:

| Value | When |
|---|---|
| `subject` | The paper states that the split is by subject, patient or participant, or that no subject appears in more than one set. |
| `scan` | The split is by scan, session or visit, and a subject may have several. |
| `image` | The split is by image or slice. This includes: a random split of a folder of slices (such as the Kaggle releases) with no subject grouping; "images were randomly divided"; and *k*-fold over slices. |
| `unclear` | The unit is not stated and cannot be read from the description. |

- The Kaggle releases come as slices. A random split of those images with
  no mention of subjects is `image`, not `unclear`: the description of the
  data determines the unit.
- 3D studies with one scan per subject and a random split of scans are
  `subject` only if one scan per subject is stated. Otherwise they are
  `scan`. If the paper does not say how many scans per subject, choose
  `unclear`.
- A split "by subject" that is then followed by slice-level *k*-fold on the
  training set is still `subject` for the test set. Record the inner
  procedure in the notes.

**E9 Split verifiability** (answer for every study; it is used for
`subject` splits):

| Value | When |
|---|---|
| `stated-only` | One sentence ("split at the subject level"), with no method or counts. |
| `method-or-counts` | Subject counts per set or fold, or a described procedure (for example, grouped *k*-fold by subject ID). |
| `code` | A working link to code or split files is given (it does not have to be run). |
| `not-verifiable` | No unit is stated, or the statement conflicts with the counts. |

Choose the highest level that applies (`code` > `method-or-counts` >
`stated-only`).

**E10 Other leakage risks.** For each, answer `y` (present), `n` (stated
otherwise) or `nr` (not reported):

- **a. Visits not grouped.** Several visits or scans per subject, and the
  split does not keep a subject's visits together.
- **b. Augmentation or oversampling before splitting.** The text or figure
  shows augmentation, SMOTE or oversampling applied to the whole dataset
  before the split.
- **c. Normalisation or feature selection on all data.** Fitted on the whole
  dataset (z-scoring with global statistics, PCA, feature ranking) before
  splitting. Per-image normalisation does not count.
- **d. No separate validation set.** Hyperparameters, early stopping or
  epoch choice were selected on the test set: there is only a train/test
  split, and the paper reports the "best epoch" or tunes on it.

`nr` is not evidence of a risk. Only `y` counts towards E17.

**E11 Early-stage reporting.** `y` if performance for very mild dementia
(CDR 0.5) or MCI is reported **separately**, as a binary task involving MCI
or as a per-class figure for that class. `n` if the paper has an early-stage
class but reports only overall figures. `na` if no task includes an
early-stage class (for example, CN/AD only).

**E12 Metric reporting** (tick every one reported for the primary task):
`accuracy`, `balanced-accuracy`, `per-class` (recall, precision or F1 per
class), `AUC`, `confusion-matrix`, `CI-or-variance` (CI, SD across folds or
runs, or a statistical test).

**E13 Baselines** (tick every one): `non-imaging` (age, demographics,
cognitive scores or volumes, as a model of their own), `classical-ML` (SVM,
random forest or similar on the same data), `other-deep` (other deep
networks trained by the authors), `none`. Comparisons with numbers copied
from other papers do not count.

**E14 External validation.** `y` if a model trained on one dataset or site
is tested on an independent dataset or site without retraining (fine-tuning
on the external data is `n`; note it). Name the dataset.

**E15 Headline result.** The primary task, the metric and the value as
reported in the abstract (or else the main results table), for example
`CN/AD`, `accuracy`, `0.987`. Write proportions as decimals.

**E16 Availability** (tick every one): `code`, `trained-model`,
`split-files`, `none`. "Available on request" is `none`.

**E17 Leakage-risk judgement** is computed by script from E8–E10 (protocol
§7.2). Do not fill it in:

- `high` if E8 is `image`, or any E10 item is `y`;
- `low` if E8 is `subject`, E9 is `method-or-counts` or `code`, and no E10
  item is `y`;
- `unclear` otherwise.

## Pilot and re-extraction

- **Proposals (protocol v1.7).** An LLM fills E2–E16 for each paper with
  evidence; the proposals are saved as `*_proposed.csv` and copied into the
  sheet. The reviewer checks every value against the PDF and corrects it in
  the sheet. Corrections are counted per item.
- **Pilot (§7.1).** Before the main extraction, extract the 10 pilot papers
  (`search/labels/extraction_pilot.csv`, drawn at random from the 15
  in-scope known items). Then revise this guide once, dated, and freeze it.
- **Re-extraction.** At least 14 days after the main extraction, the script
  draws a random 20 of the 100 studies (`make_extraction.py reextract`).
  Extract them again on a fresh sheet, without opening the first
  extraction. Agreement is computed per item, and the protocol requires
  re-extracting E8 for all studies if κ < 0.7.

## Rulings

| Date | Study | Question | Ruling |
|---|---|---|---|
