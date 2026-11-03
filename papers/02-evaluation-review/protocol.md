# Protocol: evaluation practice in deep-learning classification of Alzheimer’s disease from structural MRI, 2018–2026

**Type.** Systematic methodological review (meta-research). Reported
according to PRISMA 2020, with PRISMA-S for the search.

**Status.** Draft v0.8, 2026-11-03. Not yet registered. To be registered on
OSF before any screening; every later change goes in the amendment log at the
end of this file, dated, with its reason.

**Team.**

| Role | Person |
|---|---|
| Sole reviewer: search, screening, full-text assessment, extraction, analysis | A. Tang |

Screening and extraction are done by a single reviewer. Single-reviewer
screening misses more eligible studies than dual screening, so the
protocol adds the safeguards in §6–7 (test–retest calibration, liberal
inclusion, delayed re-assessment of uncertain decisions, delayed
re-extraction of a random 20%) and reports the design as a limitation.

---

## 1. Rationale

Deep-learning papers on Alzheimer’s disease (AD) classification from
structural MRI routinely report accuracies above 95%. Two mechanisms
inflate such numbers. First, data leakage: when a subject’s slices, scans,
or visits appear in both training and test sets, the model can recognise the
person instead of the disease (Yagis et al. 2021; Wen et al. 2020). Second,
confounding: in common benchmarks, age alone separates much of the
cognitively normal group from the patients.

Wen et al. (2020) audited this literature up to about 2019 and found that
a large share of papers were at risk of leakage. Since then the field has
changed in three ways this review targets:

1. **Easy datasets.** Pre-sliced JPEG releases on Kaggle (an OASIS-1
   derivative with 86,437 slices from 347 people, and a separate
   “Alzheimer’s Dataset (4 class of Images)”) make it simple to split by
   image instead of by person.
2. **New architectures.** Vision transformers, hybrid CNN–transformers,
   spiking networks, and foundation-model encoders.
3. **Volume.** PubMed alone indexes about 1,575 matching primary records for
   2018–2026, rising from 45 in 2018 to 369 in 2025 (scoping search,
   2026-11-03).

The 2018–2020 window overlaps Wen et al.’s period, so the review can
measure whether evaluation practice changed after the leakage warnings.

A companion study (Paper 1 of this project) measures the size of the
inflation on one dataset by training the same models under a leaked and a
subject-grouped protocol. This review measures how common the conditions
for that inflation are in the literature.

## 2. Research questions

- **RQ1. Split unit.** What share of studies split data by subject, and
  what share split by image/slice, by scan, or do not say?
- **RQ2. Verifiability.** Among studies that claim a subject-level split,
  what share give enough detail (method, counts, or code) to check it?
- **RQ3. Early-stage reporting.** What share report performance for very
  mild dementia / MCI separately from overall accuracy? What share report
  per-class metrics, uncertainty (CI or variance), and a non-imaging
  baseline (e.g. age)?
- **RQ4. External validation.** What share test on an independent dataset
  or site?
- **RQ5. Association.** Is a leakage-prone or unclear split associated with
  higher reported accuracy, after accounting for dataset and task?
- **RQ6. Change over time.** Did RQ1–RQ4 change between 2018–2020 (Wen et
  al.’s window) and 2021–2026? Are studies on the Kaggle datasets
  different from studies on ADNI/OASIS source data?

## 3. Eligibility criteria

**Include** a record if all of the following hold:

| Criterion | Rule |
|---|---|
| Design | Primary study that trains and evaluates a model |
| Method | A deep neural network (CNN, transformer, hybrid, spiking, recurrent, autoencoder-based classifier, or deep features with a learned classifier) |
| Task | Classification of AD, dementia stage, or MCI (including MCI-conversion prediction) against at least one other class |
| Input | Structural MRI (T1-weighted, or images derived from it), alone or as one input of a multimodal model with an MRI-based result reported |
| Population | Human subjects |
| Publication | Peer-reviewed journal article or full conference paper, in English |
| Date | Published 2018-01-01 to the search date |

**Exclude:** reviews, surveys, editorials, and protocols; segmentation,
registration, or age-regression studies without a diagnostic
classification; PET-only, fMRI-only, EEG, speech, or tabular-only studies;
classical machine learning without a deep network; animal or phantom
studies; preprints not yet peer-reviewed; abstracts without a full paper;
retracted papers.

Excluded reviews and surveys are kept in a separate list for the related
work section.

## 4. Information sources

| Source | Interface |
|---|---|
| PubMed / MEDLINE | pubmed.ncbi.nlm.nih.gov |
| Scopus | scopus.com |
| Web of Science Core Collection | webofscience.com |
| IEEE Xplore | ieeexplore.ieee.org |

One search date for all sources, recorded at run time. The search is rerun
before submission, and new records go through the same screening.

**Supplementary search (dataset names).** Some abstracts name the dataset
(ADNI, OASIS, AIBL, Kaggle) but never the modality, so the imaging block
misses them. A supplementary search per source requires a dataset name and
excludes records that match the imaging block, so it returns only records
the main search missed: condition AND (ADNI OR OASIS OR AIBL OR kaggle) AND
method NOT imaging. PubMed: 43 additional records (2026-11-03). It replaces
the earlier Kaggle-only supplementary search.

## 5. Search strategy

Four concept blocks joined with AND: condition × imaging × method × task.
Free-text terms in titles and abstracts (and author keywords where the
database supports it). No dataset names in the main search, so that dataset
use is a finding, not a filter.

**PubMed** (pilot version v1, 1,748 records on 2026-11-03). Free text plus
MeSH, because some abstracts never name the modality (e.g. “classify
medical images”) while MEDLINE indexing does:

```
(alzheimer*[tiab] OR dementia[tiab] OR "mild cognitive impairment"[tiab] OR MCI[tiab]
     OR "Alzheimer Disease"[mh])
AND (MRI[tiab] OR "magnetic resonance"[tiab] OR neuroimag*[tiab] OR sMRI[tiab]
     OR "Magnetic Resonance Imaging"[mh] OR "Neuroimaging"[mh])
AND ("deep learning"[tiab] OR "convolutional neural network*"[tiab] OR CNN[tiab]
     OR "vision transformer*"[tiab] OR transformer*[tiab] OR "spiking neural"[tiab]
     OR "neural network*"[tiab] OR "transfer learning"[tiab]
     OR "Deep Learning"[mh] OR "Neural Networks, Computer"[mh])
AND (classif*[tiab] OR diagnos*[tiab] OR detect*[tiab] OR staging[tiab] OR predict*[tiab])
AND ("2018/01/01"[dp] : "2026/12/31"[dp])
NOT (review[pt] OR "systematic review"[pt] OR editorial[pt] OR comment[pt])
```

**Scopus** (`TITLE-ABS-KEY` already includes indexed keywords such as
EMTREE/MeSH terms). Scopus rejects wildcards inside quoted phrases; quoted
phrases already match plurals, so they carry no `*`:

```
TITLE-ABS-KEY((alzheimer* OR dementia OR "mild cognitive impairment" OR mci)
  AND (mri OR "magnetic resonance" OR neuroimag* OR smri)
  AND ("deep learning" OR "convolutional neural network" OR cnn
       OR "vision transformer" OR transformer* OR "spiking neural"
       OR "neural network" OR "transfer learning")
  AND (classif* OR diagnos* OR detect* OR staging OR predict*))
AND PUBYEAR > 2017 AND (DOCTYPE(ar) OR DOCTYPE(cp)) AND LANGUAGE(english)
```

**Web of Science:** the same blocks in `TS=(...)`, document types Article
and Proceedings Paper, 2018–2026.

**IEEE Xplore:** the same blocks in the command search (“All Metadata”),
2018–2026, journals and conferences.

Final strings are tuned in the pilot (§6.1) and frozen at registration.

### 5.0 Search log

| Source | Search | Date | Shown by database | Exported | Unique in export |
|---|---|---|---:|---:|---:|
| Scopus | main | 2026-11-03 | 5,840 | 5,840 | 5,838 |
| Web of Science | main | 2026-11-03 | 2,761 (after year filter) | 2,764 (4 batches; cross-batch duplicates) | 2,760 |
| IEEE Xplore | main | 2026-11-03 | 3,151 | 1,500 (top 1,500 by IEEE relevance rank; deviation, see below) | 1,500 |
| Scopus | supplementary | 2026-11-03 | 221 | 221 | |
| Web of Science | supplementary | 2026-11-03 | 72 | 72 | |
| IEEE Xplore | supplementary | 2026-11-03 | 42 | 42 | |
| **All six exports** | merged, `search/merge.py` | | | **10,439** | **6,896** (3,543 duplicates removed) |

Of the 6,896 unique records, 217 came only from the supplementary search;
2 are dated before 2018 and are excluded before screening, leaving
**6,894 records for title/abstract screening**
(`search/prisma_counts.json`). PubMed was used for scoping and string
validation only; its records are expected to be covered by Scopus and Web
of Science (all 7 PubMed-indexed validation papers were retrieved there).

**Known-item recall after merging: 12 of 12 validation papers**
(`search/known_item_recall.csv`); local ID 15 was found only by the
supplementary search.

**Deviation: IEEE Xplore partial export (decided 2026-11-03).** IEEE
returned 3,151 records; only the top 1,500 by IEEE’s relevance ranking were
exported (IEEE exports at most 100 records per page) and screened. Reported
in the PRISMA flow diagram as “identified 3,151; exported and screened
1,500 (relevance-ranked)”. Rationale and expected impact: Scopus and Web of
Science index most IEEE journals and many IEEE conferences; only 271 of the
1,500 exported IEEE records (18%) were not also retrieved by Scopus or Web
of Science, and the lower-ranked half is expected to contribute fewer. No
validation paper depended on IEEE (every validation paper found by IEEE was
also found by Scopus or Web of Science). A sensitivity statement in the
limitations section reports this.

Records with a 2027 publication year (Scopus 41, Web of Science 15) are
online-first articles already available on the search date; they are
eligible.

### 5.1 Search validation (known items)

The project’s existing literature collection (`drive-folder/Alzheimer's ML
lit review articles/`, about 24 unique papers, assembled before this
protocol) is first classified against §3. The
in-scope papers are split at random into:

- **Seed set** (3 papers): used as ASReview prior knowledge (§6.2);
- **Validation set** (the rest): never shown to ASReview as labels.

The search must retrieve every validation paper that is indexed in the
searched databases. Any miss is investigated and the strings revised before
registration. Validation recall is reported.

**Classification of the collection (2026-11-03):** `known_items.csv`. Of
24 unique papers, 15 are in scope; 9 are excluded (4 reviews, kept for
related work; 2 tabular-only Kaggle clinical datasets; 1 radiomics with
classical ML; 1 fMRI-only; 1 preprint). Seed set, drawn at random (seed
20261103): local IDs 4, 5, 24. Validation set: the other 12.

**Main-search check, Scopus + Web of Science + IEEE (2026-11-03):** 11 of
12 validation papers retrieved. The miss (local ID 15, *Multimedia Tools
and Applications* 2021) names only the “ADNI dataset” in its abstract and
keywords, never MRI; this motivated the dataset-name supplementary search
(§4).

**PubMed check (2026-11-03):** 7 of the 12 validation papers are indexed in
PubMed (the other 5 are IEEE, Elsevier engineering, or Springer journals,
which is why Scopus, Web of Science, and IEEE Xplore are searched). The
free-text-only string (v0) retrieved 6 of 7. The miss (local ID 18, ERAN,
*PLoS ONE* 2025) never says “MRI” in its abstract. Adding MeSH terms (v1)
retrieved 7 of 7 for +7% records (1,629 → 1,748). Broadening to
`image*[tiab]` gave no further gain for +28%, so it was rejected.

## 6. Study selection

### 6.1 Pilot and calibration (before registration)

1. Run the searches; export RIS with abstracts from each source.
2. Deduplicate by DOI, then by normalised title + year + first author;
   check borderline pairs by hand. Record counts per source and after
   deduplication.
3. **Screening guide.** Decisions follow `screening_guide.md` (the §3
   criteria as six ordered questions, borderline rulings, reason codes).
   Rulings added during screening are logged there with dates.
4. **Test–retest calibration.** The reviewer labels 100 random records
   against §3 (round 1), then labels the same 100 again in a different order
   at least 7 days later without consulting round 1 (round 2). Intra-rater
   Cohen’s κ is computed. If κ < 0.6, the disagreements are reviewed, the
   criteria wording is clarified, and a further 50 records go through both
   rounds. The final κ and the clarified wording are reported.

### 6.2 Title and abstract screening (ASReview LAB)

- **Tool:** ASReview LAB (van de Schoot et al. 2021), version recorded at
  installation, default active-learning model unless the pilot simulation
  (below) shows a clear reason to change it. Model choice is frozen at
  registration.
- **Prior knowledge:** the 3 seed papers (§5.1), plus 3 clearly irrelevant
  records chosen at random from the pilot exclusions.
- **One project:** the reviewer screens in a single ASReview project on
  the project server (`asreview_lab.sh`). The project file is exported and
  archived.
- **Liberal inclusion:** a record is included for full text whenever
  eligibility cannot be ruled out from the title and abstract.
- **Stopping rule** (fixed in advance, following the logic of the SAFE
  procedure; Boetje & van de Schoot 2024):
  1. screen at least 10% of records; **and**
  2. continue until 200 consecutive records are labelled irrelevant; **then**
  3. switch to a different model and continue until 50 further
     consecutive irrelevant records; **then**
  4. screen a random sample of 200 unscreened records. If any of them is
     relevant, return to step 2.
- **Simulation check (optional, before registration):** run ASReview
  simulation mode on the pilot labels to estimate how many records the rule
  needs.
- **Reported:** records screened vs left unscreened at the stopping point,
  and validation-set recall at the stopping point.

### 6.3 Sampling for full text

A random sample of **100 eligible studies** is drawn from the
title/abstract inclusions, stratified by publication period: **50 from
2018–2020** (the window audited by Wen et al. 2020) and **50 from
2021–2026**. Records are drawn in random order within each stratum (seed
fixed and reported) and full-text screened until each target of 50
*eligible* studies is reached. Full texts excluded in this process are
counted with reasons. If a stratum has fewer than 50 eligible studies, all
of them are included.

Precision at this size: about ±10 percentage points for a pooled
proportion, about ±14 per stratum; a between-period difference of roughly
20 points or more is detectable. Smaller changes are reported as
inconclusive, not as “no change”.

### 6.4 Full-text screening

The reviewer assesses each drawn full text against §3, with a single
exclusion reason from a fixed list (wrong design, method, task, input,
population, publication type, duplicate, not retrievable). Decisions the
reviewer marks as uncertain are re-assessed at least 7 days later; the
number of uncertain decisions and of changes on re-assessment is reported.

## 7. Data extraction

### 7.1 Procedure

The form (§7.2) is piloted on 10 papers from the known-item set and
revised once. The reviewer extracts all included studies. A random 20% are
re-extracted at least 14 days later without consulting the first
extraction; per-item intra-rater agreement is reported. If agreement on the
split-unit item (E8) is below κ 0.7, E8 is re-extracted for all studies.

Authors are not contacted; only what is reported counts. “Not reported” is
a valid value, not missing data.

### 7.2 Extraction items

| # | Item | Values |
|---|---|---|
| E1 | Bibliographic | year, venue, venue type (journal/conference), DOI |
| E2 | Dataset(s) | ADNI, OASIS-1/2/3, AIBL, NACC, UK Biobank, Kaggle OASIS JPEG release, Kaggle “Alzheimer’s Dataset (4 class)”, other, unclear |
| E3 | Input | 2D slice, 2.5D/multi-slice, 3D volume, patch, ROI, unclear |
| E4 | Task | classes (e.g. CN/AD, CN/MCI/AD, CDR stages, sMCI/pMCI) |
| E5 | Sample size | subjects reported (y/n, n); scans; images |
| E6 | Architecture | family; pretrained (y/n, source) |
| E7 | Evaluation design | hold-out, k-fold, repeated k-fold, leave-one-subject-out, other, unclear |
| E8 | **Split unit** | subject, scan/session, image/slice, unclear/not stated |
| E9 | Split verifiability | stated only / stated with method or counts / code available / not verifiable |
| E10 | Other leakage risks | multiple visits per subject not grouped; augmentation or oversampling before splitting; normalisation or feature selection on all data; model selection on the test set (no separate validation) |
| E11 | Early-stage reporting | very mild / MCI performance reported separately (y/n) |
| E12 | Metric reporting | overall accuracy; balanced accuracy; per-class metrics; AUC; confusion matrix; CI or variance |
| E13 | Baselines | non-imaging (age, demographics, volumes); classical ML; none |
| E14 | External validation | independent dataset or site (y/n, which) |
| E15 | Headline result | primary task, metric, value as reported |
| E16 | Availability | code, trained model, data-split files |
| E17 | Leakage-risk judgement | low / high / unclear (rule below) |

**Leakage-risk rule (E17).** High: E8 is image/slice, or any E10 item is
present. Low: E8 is subject *and* E9 is better than “stated only” *and* no
E10 item is present. Unclear: everything else. The rule is applied
mechanically from E8–E10; borderline cases are listed in a supplement.

E1–E16 map onto the analysis and evaluation items of TRIPOD+AI (Collins et
al. 2024). The mapping is reported in a supplementary table.

## 8. Synthesis

- **RQ1–RQ4:** proportions with 95% Wilson intervals, overall and per
  period stratum. Because the full-text sample is stratified by period,
  pooled 2018–2026 estimates are weighted by each stratum’s share of
  title/abstract inclusions.
- **RQ5:** reported headline accuracy (E15) for the most common task (CN
  vs AD) compared across E17 categories. Primary analysis: median
  difference with a bootstrap CI. Secondary: linear regression of accuracy
  on E17, adjusted for dataset family (ADNI / OASIS / Kaggle / other) and
  input type (2D / 3D).
- **RQ6:** the RQ1–RQ4 proportions in 2018–2020 vs 2021–2026, as risk
  differences with 95% CIs. Within-period year trends are descriptive only.
  Kaggle-based studies are compared with the rest.
- **No meta-analysis of accuracy.** Tasks, datasets, and splits are too
  heterogeneous, and the review’s claim is that many reported accuracies are
  not comparable estimates in the first place.
- **Sensitivity analyses:** excluding conference papers; excluding
  Kaggle-based studies; treating “unclear” as “high” in E17.

## 9. Reporting and sharing

PRISMA 2020 checklist and flow diagram, PRISMA-S for the search, and a
statement on automation (ASReview version, model, prior knowledge,
stopping rule, records screened vs not screened).

Shared in this repository on publication: search strings with dates and
counts, the deduplicated record file (identifiers only where licences
require), the ASReview project export, the sampling seed and draw
order, the extraction sheet, and analysis code.

## 10. Timeline (target)

| Step | Duration |
|---|---|
| Pilot: search tuning, known-item check, calibration, ASReview simulation | 2 weeks |
| OSF registration | — |
| Final searches and deduplication | 1 week |
| Calibration rounds 1 and 2 (≥ 7 days apart) | 1–2 weeks |
| Title/abstract screening (single reviewer) | 5–8 weeks |
| Full-text sampling and screening | 3–4 weeks |
| Extraction (100 studies) and 20% re-extraction after ≥ 14 days | 3–4 weeks |
| Analysis and writing | 4 weeks |

About 4–5 months in total, running alongside Paper 1. No GPU dependency.

## 11. References

- Boetje J., van de Schoot R. (2024). The SAFE procedure: a practical
  stopping heuristic for active learning-based screening in systematic
  reviews and meta-analyses. *Systematic Reviews* 13, 81. *(Verify
  citation details before registration.)*
- Collins G. S. et al. (2024). TRIPOD+AI statement: updated guidance for
  reporting clinical prediction models that use regression or machine
  learning methods. *BMJ* 385, e078378.
- Page M. J. et al. (2021). The PRISMA 2020 statement: an updated guideline
  for reporting systematic reviews. *BMJ* 372, n71.
- Rethlefsen M. L. et al. (2021). PRISMA-S: an extension to the PRISMA
  statement for reporting literature searches in systematic reviews.
  *Systematic Reviews* 10, 39.
- van de Schoot R. et al. (2021). An open source machine learning framework
  for efficient and transparent systematic reviews. *Nature Machine
  Intelligence* 3, 125–133.
- Wen J. et al. (2020). Convolutional neural networks for classification of
  Alzheimer’s disease: overview and reproducible evaluation. *Medical Image
  Analysis* 63, 101694.
- Yagis E. et al. (2021). Effect of data leakage in brain MRI
  classification using 2D convolutional neural networks. *Scientific
  Reports* 11, 22544.

## Amendment log

| Date | Version | Change | Reason |
|---|---|---|---|
| 2026-11-03 | 0.1 | First draft | — |
| 2026-11-03 | 0.2 | Known-item classification; PubMed string v1 adds MeSH terms | v0 missed a validation paper whose abstract does not name MRI |
| 2026-11-03 | 0.3 | Scopus string: wildcards removed from quoted phrases | Scopus returned an error for `"…network*"`-style phrases |
| 2026-11-03 | 0.4 | Dataset-name supplementary search replaces the Kaggle-only search; search log added | Main search missed a validation paper that names only “ADNI dataset” |
| 2026-11-03 | 0.5 | IEEE Xplore: top 1,500 of 3,151 by relevance rank exported and screened | Export limited to 100 records per page; team decision; low expected impact (18% IEEE-unique) |
| 2026-11-03 | 0.8 | Single reviewer (A. Tang) for all stages; test–retest calibration, delayed re-assessment and re-extraction replace dual screening and double extraction | Team decision |
| 2026-11-03 | 0.7 | Search completed and merged; PubMed used for scoping/validation only | Coverage by Scopus + Web of Science; 12/12 known-item recall |
| 2026-11-03 | 0.6 | Full-text sample: 100 studies, 50 per period (2018–2020, 2021–2026), replacing 3 × 100 | Team decision on workload; keeps the before/after-Wen comparison |
