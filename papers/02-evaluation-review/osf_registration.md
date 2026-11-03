# OSF registration text (protocol v1.1)

Paste into OSF Registries → **Generalized Systematic Review Registration**
template. One section per form field, in the form's order. If a field
label in the form differs slightly, match by meaning. Attach `protocol.md`
and `screening_guide.md` (and link the repository commit tagged
`prereg-paper2`) as supporting files.

Items in `[[ ]]` need your input before submitting.

---

## Title

Evaluation practice in deep-learning classification of Alzheimer’s disease
from structural MRI, 2018–2026: a systematic methodological review of data
leakage, early-stage reporting and external validation

## Description

A systematic methodological (meta-research) review of how deep-learning
studies that classify Alzheimer’s disease (AD), dementia stage, or mild
cognitive impairment (MCI) from structural MRI evaluate their models. We
estimate how often studies split data by subject versus by image/slice,
whether subject-level splits are verifiable, how often early-stage
performance, per-class metrics, uncertainty and non-imaging baselines are
reported, how often external validation is done, whether leakage-prone
designs report higher accuracy, and whether practice changed between
2018–2020 and 2021–2026. A random sample of 100 eligible studies (50 per
period) is drawn from a fixed, pre-committed random order of the
deduplicated search results.

## Contributors

- [[Full name]] (A. Tang), [[affiliation: North Carolina A&T State
  University, department]]: sole reviewer for search, screening, full-text
  assessment, data extraction, and analysis.
- [[Elikem full name]], [[affiliation]]: second rater for the calibration
  round only (protocol §6.1); no other role in selection or extraction.
- [[Supervisor / other authors, if any]]

## Type of review

Systematic methodological review (meta-research / research-on-research) of
evaluation practice in primary studies. Reported according to PRISMA 2020
and PRISMA-S. No meta-analysis of accuracy.

## Review stages

Stage at registration (2026-11-03), stated in full:

- **Completed:** protocol drafting; search strategy piloting and validation
  against known items; final searches in Scopus, Web of Science Core
  Collection and IEEE Xplore (2026-11-03); export and deduplication
  (10,439 records → 6,896 unique; 6,894 in the date range); calibration of
  the screening criteria on 100 random records by two independent raters
  (κ = 1.00); generation and commit of the random screening order.
- **Not started:** screening of the sampling frame (title/abstract and full
  text), data extraction, analysis.

The 100 calibration records are excluded from the sampling frame. No study
outcomes (split unit, reported accuracy, etc.) have been extracted or
looked at systematically.

## Start date

2026-11-03 (searches run).

## End date

[[Planned: about 2027-03 (protocol §10: 4–5 months)]]

## Background

Deep-learning studies on AD classification from structural MRI routinely
report accuracies above 95%. Two mechanisms can inflate such figures: data
leakage, when slices, scans or visits of one person appear in both training
and test data so the model recognises the person rather than the disease
(Yagis et al. 2021; Wen et al. 2020); and confounding, e.g. age separating
much of the control group from patients in common benchmarks. Wen et al.
(2020) audited this literature up to about 2019 and found a large share of
studies at risk of leakage. Since then, pre-sliced JPEG releases on Kaggle
(an OASIS-1 derivative of 86,437 slices from 347 people, and the
“Alzheimer’s Dataset (4 class of Images)”) have made image-level splitting
easy, new architectures (vision transformers, hybrids, foundation-model
encoders) have appeared, and publication volume has grown about eightfold.
A companion study by the same team measures the size of leakage inflation
on OASIS-1 under leaked versus subject-grouped protocols; this review
measures how common the conditions for that inflation are.

## Primary research question(s)

- RQ1. What share of studies split data by subject, and what share by
  image/slice, by scan, or do not say?
- RQ2. Among studies claiming a subject-level split, what share give enough
  detail (method, counts, or code) to verify it?
- RQ3. What share report very-mild-dementia/MCI performance separately from
  overall accuracy; per-class metrics; uncertainty (CI or variance); and a
  non-imaging baseline (e.g. age)?
- RQ4. What share test on an independent dataset or site?

## Secondary research question(s)

- RQ5. Is a leakage-prone or unclear split associated with higher reported
  accuracy, after accounting for dataset and input type?
- RQ6. Did RQ1–RQ4 change between 2018–2020 (the period audited by Wen et
  al.) and 2021–2026? Do studies using the Kaggle datasets differ from
  studies on ADNI/OASIS source data?

## Expectations / hypotheses

Directional expectations, not confirmatory tests:

- A substantial share of studies (we expect at least a quarter) split by
  image/slice or do not state the split unit.
- Studies rated high leakage risk report higher CN-vs-AD accuracy than
  studies rated low risk.
- The share of image-level or unstated splits has not fallen in 2021–2026
  compared with 2018–2020, and is higher among Kaggle-based studies.
- Separate early-stage performance, uncertainty estimates, non-imaging
  baselines and external validation are reported by a minority of studies.

Differences smaller than about 20 percentage points between periods cannot
be detected reliably at this sample size and will be reported as
inconclusive, not as “no change”.

## Dependent variables

Extraction items (protocol §7.2), chiefly: split unit (E8: subject,
scan/session, image/slice, unclear/not stated); split verifiability (E9);
other leakage risks (E10: ungrouped multiple visits, augmentation or
oversampling before splitting, normalisation or feature selection on all
data, model selection on the test set); early-stage reporting (E11); metric
reporting (E12); baselines (E13); external validation (E14); headline
result as reported (E15); availability of code, model, split files (E16);
leakage-risk judgement (E17, derived by a fixed rule).

## Independent variables

Publication period (2018–2020 vs 2021–2026); dataset family (ADNI, OASIS,
Kaggle, other; E2); leakage-risk category (E17, for RQ5).

## Additional variables

Bibliographic data and venue type (E1); input type (2D, 2.5D, 3D, patch,
ROI; E3); task and classes (E4); sample size in subjects, scans, images
(E5); architecture family and pretraining (E6); evaluation design (E7).

## Software

Python 3 scripts in the project repository for deduplication
(`search/merge.py`), sampling order (`search/make_sample.py`), offline
screening pages (`search/make_label_page.py`) and agreement
(`search/calibration_kappa.py`); analysis in Python. No active-learning or
automated screening tool.

## Funding

[[Funding source, or “None”]]

## Conflicts of interest

[[e.g. “None.” Note: the team also authors a companion primary study on
leakage in OASIS-1 (Paper 1).]]

## Overlapping authorships

Studies authored by review team members, if any are drawn, are assessed by
the same procedure and flagged in the results.

## Databases

Scopus; Web of Science Core Collection; IEEE Xplore. PubMed/MEDLINE was used
for scoping and search-string validation only (all PubMed-indexed
validation papers were retrieved via Scopus or Web of Science).

## Interface

scopus.com (Advanced document search); webofscience.com (Topic field);
ieeexplore.ieee.org (search with All Metadata). Accessed through North
Carolina A&T State University subscriptions.

## Grey literature

None. Preprints, theses, abstracts without a full paper and book chapters
are excluded.

## Inclusion and exclusion criteria

Include if all hold: primary study that trains and evaluates a model; a
deep neural network (CNN, transformer, hybrid, spiking, recurrent,
autoencoder-based classifier, or deep features with a learned classifier);
classification of AD, dementia stage, or MCI (including MCI-conversion
prediction) against at least one other class; structural MRI (T1-weighted
or images derived from it) as input, alone or within a multimodal model
with an MRI-based result; human subjects; peer-reviewed journal article or
full conference paper in English; published from 2018-01-01 to the search
date (online-first records dated 2027 are eligible).

Exclude: reviews, surveys, editorials, protocols; segmentation,
registration, synthesis or regression without a diagnostic classification;
PET-only, fMRI-only, DTI-only, EEG, speech or tabular-only studies;
classical machine learning without a deep network; animal or phantom
studies; preprints; abstracts without a full paper; retracted papers.
Decisions follow `screening_guide.md` (six ordered questions with a single
exclusion reason; borderline rulings).

## Query strings

Executed 2026-11-03 (protocol §5).

Scopus (main):
```
TITLE-ABS-KEY((alzheimer* OR dementia OR "mild cognitive impairment" OR mci)
  AND (mri OR "magnetic resonance" OR neuroimag* OR smri)
  AND ("deep learning" OR "convolutional neural network" OR cnn
       OR "vision transformer" OR transformer* OR "spiking neural"
       OR "neural network" OR "transfer learning")
  AND (classif* OR diagnos* OR detect* OR staging OR predict*))
AND PUBYEAR > 2017 AND (DOCTYPE(ar) OR DOCTYPE(cp)) AND LANGUAGE(english)
```

Web of Science (main; Topic; filters 2018–2026, Article and Proceedings
Paper, English):
```
(alzheimer* OR dementia OR "mild cognitive impairment" OR MCI)
AND (MRI OR "magnetic resonance" OR neuroimag* OR sMRI)
AND ("deep learning" OR "convolutional neural network*" OR CNN
     OR "vision transformer*" OR transformer* OR "spiking neural"
     OR "neural network*" OR "transfer learning")
AND (classif* OR diagnos* OR detect* OR staging OR predict*)
```

IEEE Xplore (main; All Metadata; filters 2018–2026, Journals and
Conferences; shortened because of IEEE’s query limits):
```
(alzheimer* OR dementia OR "mild cognitive impairment")
AND (MRI OR "magnetic resonance" OR neuroimaging)
AND ("deep learning" OR "neural network" OR CNN OR transformer OR "transfer learning")
```

Supplementary dataset-name search (same filters per database): condition
AND (ADNI OR OASIS OR AIBL OR kaggle) AND method NOT imaging terms; exact
strings in protocol §5.

## Search validation procedure

A pre-existing collection of 24 papers was classified against the criteria
(15 in scope); 12 served as validation items. The final merged search
retrieved 12 of 12. One miss of the main search (an abstract naming only
the “ADNI dataset”) led to the supplementary dataset-name search; one miss
of a PubMed pilot string led to adding MeSH terms.

## Other search strategies

Supplementary dataset-name search (above). No citation chasing, hand
searching, or contact with authors.

## Procedures to contact authors

Authors are not contacted. Only reported information counts; “not reported”
is a valid value.

## Results of contacting authors

Not applicable.

## Search expiration and repeat

The searches are rerun with the same strings before submission; new records
are added to the end of each stratum’s random order (shuffled with the same
procedure) and screened the same way if a stratum has not yet reached its
target.

## Search strategy justification

Four concept blocks (condition × imaging × deep-learning method × task) in
titles, abstracts and keywords. Dataset names are left out of the main
search so that dataset use is a finding rather than a filter; the
supplementary search recovers papers that name only the dataset.

## Miscellaneous search strategy details

Search log (protocol §5.0): Scopus 5,840 records; Web of Science 2,761
shown, 2,764 exported in four batches; IEEE Xplore 3,151 shown, of which
only the **top 1,500 by IEEE relevance rank** were exported (deviation;
IEEE export limits). Of these 1,500, 271 (18%) were not also retrieved by
Scopus or Web of Science, and no validation paper depended on IEEE. The
IEEE string is also shorter than the others. Both are reported as
limitations. Supplementary: Scopus 221, Web of Science 72, IEEE 42. Total
10,439 records; 3,543 duplicates removed (DOI match, or normalised title
match with publication years within ±1); 6,896 unique; 6,894 dated 2018 or
later.

## Screening stages

1. Title/abstract screening of records in a fixed random order.
2. Full-text assessment of every title/abstract inclusion, in the same
   order, with a single exclusion reason (design, method, task, input,
   population, publication type, duplicate, not retrievable).

## Screened fields / masking

Title, abstract, year and venue are shown; authors are not shown on the
screening pages. No masking at full text.

## Used exclusion criteria

As under “Inclusion and exclusion criteria”, applied as six ordered
questions; the first failing question gives the single exclusion reason.

## Screener instructions

`screening_guide.md` (attached): the six questions, a table of borderline
rulings, reason codes, and a log of rulings added during screening. Liberal
inclusion at title/abstract: when unsure, include and flag as uncertain.

## Screening reliability

Calibration before screening: the reviewer and an independent second rater
labelled the same 100 random records (different order, no access to each
other’s labels, no discussion until both were complete). Agreement on
include/exclude 100/100, Cohen’s κ = 1.00; exclusion reasons agreed on 43
of 44 shared exclusions (one reason-code ordering case, added as a ruling).
Main screening is by a single reviewer. Uncertain full-text decisions are
re-assessed at least 7 days later; the number of uncertain decisions and of
changes on re-assessment is reported.

## Screening reconciliation procedure

Calibration disagreements were discussed against the criteria and any
clarification added to the guide before screening. During screening, new
borderline cases are ruled on once, logged with date and record ID, and
applied consistently thereafter.

## Sampling and sample size

Sampling frame: the 6,894 deduplicated records minus the 100 calibration
records = 6,794 records, stratified by period: 661 (2018–2020) and 6,133
(2021–2026, including online-first 2027). Within each stratum the records
were shuffled once (seed 20261103) and the order committed before screening
(`search/screening_order.csv`, SHA-256
`8b950116348bbe8eb0d0fb9908ca1b1784e230a0a0a0b4969c66f1480a70d2a5`).
The reviewer works down each list in order without skipping; a stratum
stops at **50 studies eligible at full text** (all eligible studies if
fewer exist). Total sample: 100 studies. Precision: about ±10 percentage
points for pooled proportions and ±14 per stratum. The number of eligible
studies per stratum is estimated as stratum size × the proportion of
screened records found eligible (95% Wilson interval).

## Screening procedure justification

The research questions concern proportions and associations, which a
random sample estimates without bias; a census of ~6,900 records with a
~56% title/abstract inclusion rate would not change the conclusions.
Active-learning prioritisation was rejected because relevance ranking makes
the screened set non-random.

## Data management and sharing

Shared in the project repository on publication: search strings with dates
and counts, deduplicated record identifiers (abstracts withheld for
licence reasons), the screening order and all screening decisions, the
sampling seed, the extraction sheet, and analysis code.

## Miscellaneous screening details

Screening pages are offline HTML files built from the committed order;
decisions are saved as CSV and committed.

## Entities to extract

Items E1–E17 (protocol §7.2): bibliographic data; datasets; input type;
task; sample size (subjects, scans, images); architecture and pretraining;
evaluation design; split unit; split verifiability; other leakage risks;
early-stage reporting; metric reporting; baselines; external validation;
headline result; availability of code/model/splits; leakage-risk
judgement. Items map onto the analysis and evaluation items of TRIPOD+AI;
the mapping is reported as a supplement.

## Extraction stages

The extraction form is piloted on 10 in-scope known-item papers and revised
once; then all 100 sampled studies are extracted.

## Extractor instructions

Item definitions and allowed values in protocol §7.2. Leakage risk (E17) is
derived mechanically: high if the split unit is image/slice or any E10 item
is present; low if the split is by subject, verifiable beyond “stated
only”, and no E10 item is present; unclear otherwise.

## Extractor masking

None.

## Extraction reliability

A random 20% of studies are re-extracted by the same reviewer at least 14
days later without consulting the first extraction; per-item intra-rater
agreement is reported. If κ for the split-unit item (E8) is below 0.7, E8
is re-extracted for all studies.

## Extraction reconciliation procedure

Discrepancies between the first and second extraction are resolved by
re-reading the paper; the resolved value is used and the number of changes
reported.

## Extraction procedure justification

Single-reviewer extraction with delayed re-extraction is the feasible
design for a one-person team; it is reported as a limitation.

## Data management and sharing (extraction)

The extraction sheet is shared in the repository on publication.

## Miscellaneous extraction details

None.

## Planned data transformations

E17 is derived from E8–E10 by the fixed rule above. Headline accuracy (E15)
is taken for the CN-vs-AD task where reported. Dataset family is grouped
as ADNI / OASIS / Kaggle / other.

## Missing data

“Not reported” is an answer, not missing data. For RQ5, studies without a
CN-vs-AD accuracy are excluded from that analysis only.

## Data validation

Delayed 20% re-extraction (above); E17 borderline cases listed in a
supplement.

## Quality assessment

No separate risk-of-bias tool: leakage risk (E17) is itself an outcome of
the review.

## Synthesis plan

- RQ1–RQ4: proportions with 95% Wilson intervals, overall and per period.
  Pooled 2018–2026 estimates weight each stratum by its estimated number
  of eligible studies.
- RQ5: CN-vs-AD headline accuracy across E17 categories; primary analysis
  the median difference (high vs low risk) with a bootstrap CI; secondary,
  linear regression of accuracy on E17 adjusted for dataset family and
  input type (2D/3D).
- RQ6: risk differences with 95% CIs between periods; Kaggle-based vs
  other studies compared descriptively and with the same intervals.
- No meta-analysis of accuracy.
- Sensitivity analyses: excluding conference papers; excluding
  Kaggle-based studies; treating “unclear” as “high” in E17.

## Criteria for conclusions / inference

Estimates are reported with 95% intervals. Between-period differences
whose interval excludes zero are described as changes; others as
inconclusive. RQ5 associations are descriptive, not causal.

## Synthesis of results justification

Tasks, datasets and splits are too heterogeneous for a meaningful pooled
accuracy, and the review’s claim is that many reported accuracies are not
comparable estimates; the synthesis therefore focuses on proportions of
evaluation practices.

## Miscellaneous synthesis details

Changes after registration are recorded, dated and justified in the
protocol’s amendment log and reported as deviations.
