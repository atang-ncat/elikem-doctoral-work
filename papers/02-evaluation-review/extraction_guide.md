# Extraction guide (protocol §7)

How to fill the extraction sheet for the 100 sampled studies. The items are
E1–E17 of protocol §7.2. This guide fixes what each value means so the same
paper gets the same answer on re-extraction. Rulings added during extraction
go in the table at the end, dated.

**Status: frozen 2026-11-05** (revised once after the pilot, protocol §7.1;
git tag `extraction-guide-paper2`). Later questions are settled by dated
rulings in the table at the end, not by editing the item definitions.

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
- **Linked code** may be used as evidence in two ways only: it can set an
  E10 item to `y` when the code itself carries out the risky step (for
  example, augmenting the whole folder before the split, or keeping
  checkpoints ranked by test accuracy with no validation set), and it can
  make E9 `not-verifiable` when it contradicts the text. It never changes
  E8, which records what the paper states. Give file and line numbers.
- **Flags.** Problems that no item captures go in the notes as fixed tags,
  counted in the synthesis:
  - `FLAG-source-confound`: classes come from different sources (for
    example, AD and CN scans from one upload and MCI scans from another),
    so class is confounded with source.
  - `FLAG-pseudo-external`: the paper calls a test "external" or
    "independent" but trained on that dataset (E14 is then `n`).
  - `FLAG-inferred-E10d`: E10d is `y` because there is no validation set
    and the paper says choices were made "for best performance" or
    "optimised in experiments", without saying on which data. The
    synthesis reports the high-risk rate with and without these studies.
  - `FLAG-borderline`: the rating rests on a judgement call another
    reviewer could make differently (for example, validation accuracy
    reported as the headline, low risk on arithmetic from the paper's own
    counts, visits possibly counted as subjects). Give the one-line reason
    in `search/labels/borderline.csv`; the appendix table of borderline
    cases (protocol §7.2) is generated from the tag and that file.
  - `FLAG-headline-per-image`: the headline accuracy (E15) is computed per
    image or slice, not per person (no subject-level vote or aggregation
    for the reported number). Recorded from the doubt-list studies onward
    and back-filled for the studies already verified.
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
- Identify the dataset by what the paper **describes** (classes, image
  format, counts, cited URL), not by the name it uses: four ND/VMD/MD/MoD
  folders with the Kaggle-4class counts are `Kaggle-4class` even when the
  paper calls them "ADNI". If the description still conflicts (for example,
  the cited release but a different image count), take the cited source,
  note the discrepancy and tick uncertain.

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
`hybrid` means self-attention or transformer blocks; a CNN with channel or
spatial attention add-ons (squeeze-and-excitation, CBAM and similar) is a
CNN. Decide 2D or 3D by the kernels and output shapes, not by layer names.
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

`not-verifiable` takes priority: choose it whenever no unit is stated, or
the statement conflicts with the counts or with the released code.
Otherwise choose the highest level that applies (`code` >
`method-or-counts` > `stated-only`). Fill E9 for every study under this
rule; it affects E17 only when E8 is `subject`. An empty repository is not
`code`.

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

- `y` must rest on the paper's own text, numbers, figures or code. For E10a,
  repeat scans can be shown by the paper's numbers (for example, 86,437
  slices at 61 per volume is 1,417 volumes for 461 patients); knowledge of
  the dataset from outside the paper does not count, so a scan-level split
  with no subject count is `nr`.
- E10c is `y` only when the paper says the statistics came from the whole
  dataset, or the code shows it. "All the data were normalised" alone is
  `nr`.
- E10d is `y` when there is no validation set and the model, epoch or
  hyperparameters are chosen or ranked by test performance (in the text or
  in the code).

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
random forest or similar on the same data; a classical model on MRI-derived
volumes counts as both `non-imaging` and `classical-ML`), `other-deep` (other deep
networks trained by the authors), `none`. Comparisons with numbers copied
from other papers do not count.

**E14 External validation.** `y` if a model trained on one dataset or site
is tested on an independent dataset or site without retraining (fine-tuning
on the external data is `n`; note it). Name the dataset. If the paper does
not state that the model was tested without retraining, choose `n` and note
it.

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
- **Pilot (§7.1), done 2026-11-05.** The 10 pilot papers
  (`search/labels/extraction_pilot.csv`, drawn at random from the 15
  in-scope known items) were extracted; this guide was then revised once and
  frozen. Corrections to the LLM proposals are counted in two groups: 13
  value corrections by the reviewer's check (5 of 10 studies), and 2 from
  applying the revised guide (P18 E6, P25 E10d). Final pilot E17: 1 low,
  2 unclear, 7 high.
- **Re-extraction.** At least 14 days after the main extraction, the script
  draws a random 20 of the 100 studies (`make_extraction.py reextract`).
  Extract them again on a fresh sheet, without opening the first
  extraction. Agreement is computed per item, and the protocol requires
  re-extracting E8 for all studies if κ < 0.7.

## Rulings

| Date | Study | Question | Ruling |
|---|---|---|---|
| 2026-11-05 | P12, P15, P21, P22 | E9 when no unit is stated but code is linked, or the code contradicts the text | `not-verifiable` wins; the ordering applies only when a unit is stated (E9 section) |
| 2026-11-05 | all | Fill E9 for splits not by subject? | Yes, same rule; affects E17 only when E8 = `subject` |
| 2026-11-05 | P03, P22 | E2 when name, citation and counts disagree | The description decides; if still in conflict, the cited source, noted and uncertain (E2 section) |
| 2026-11-05 | P06, P20 | E10a for scan splits without a subject count | `y` only from the paper's own numbers; otherwise `nr` (E10 section) |
| 2026-11-05 | P03, P12 | Problems no item captures | Notes tags `FLAG-source-confound`, `FLAG-pseudo-external` (general rules) |
| 2026-11-05 | S029, S069, S075 (main extraction) | E10d inferred from "best performance" or "optimised" with no validation set | Stays `y`; notes tag `FLAG-inferred-E10d`; sensitivity analysis without them (general rules). Reporting tag only: no coded value changes |
| 2026-11-05 | P14 | E13 for a classical model on MRI volumes | Both `non-imaging` and `classical-ML` |
| 2026-11-05 | P18 | E6 for channel attention in a CNN | CNN; `hybrid` needs self-attention or transformer blocks |
| 2026-11-05 | P21 | E14 when testing without retraining is not stated | `n`, noted |
| 2026-11-05 | P21, P25 | Code that contradicts or goes beyond the text | Code can set E10 to `y` and E9 to `not-verifiable`; never changes E8 (general rules) |
| 2026-11-05 | P25 | E10c for "all the data were normalised" | `nr` unless the source of the statistics is stated or coded |
| 2026-11-06 | S063, S067 (paper-only rating) | Split given as a total plus percentages, subjects per set only in code | Paper-only E9 `stated-only` for both (totals plus percentages or k stay stated-only) |
| 2026-11-06 | S029, S043, S045, S069, S073, S075, S092, S100 | Judgement calls to be listed for readers | Notes tag `FLAG-borderline` with a reason in `borderline.csv` (general rules) |
| 2026-11-06 | all | Headline accuracy per image vs per person | Notes tag `FLAG-headline-per-image` (general rules); reporting tag only |
