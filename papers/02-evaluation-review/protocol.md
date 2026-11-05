# Protocol: evaluation practice in deep-learning classification of Alzheimer’s disease from structural MRI, 2018–2026

**Type.** Systematic methodological review (meta-research). Reported
according to PRISMA 2020, with PRISMA-S for the search.

**Status.** v1.7. Version 1.2 was frozen 2026-11-03 before screening by the git tag
`prereg-paper2` (pushed to GitHub). The review is not registered on OSF or
PROSPERO; the tagged commit is the public record of the plan (PRISMA 2020
item 24). Every later change goes in the amendment log at the end of this
file, dated, with its reason.

**Team.**

| Role | Person |
|---|---|
| Sole reviewer: search, screening, full-text assessment, extraction, analysis | A. Tang |
| Calibration rater (§6.1 round 2 only; no other role) | Elikem |

Screening and extraction are done by a single reviewer. Single-reviewer
screening misses more eligible studies than dual screening, so the
protocol adds the safeguards in §6–7 (inter-rater calibration against an
independent second rater, liberal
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
| Publication | Peer-reviewed journal article or full conference paper (more than 2 pages), in English |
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

**Web of Science** (Topic field, i.e. the `TS=` tag), then filters:
publication years 2018–2026, document types Article and Proceedings Paper,
English:

```
(alzheimer* OR dementia OR "mild cognitive impairment" OR MCI)
AND (MRI OR "magnetic resonance" OR neuroimag* OR sMRI)
AND ("deep learning" OR "convolutional neural network*" OR CNN
     OR "vision transformer*" OR transformer* OR "spiking neural"
     OR "neural network*" OR "transfer learning")
AND (classif* OR diagnos* OR detect* OR staging OR predict*)
```

**IEEE Xplore** (search box with “All Metadata” selected), then filters:
years 2018–2026, Journals and Conferences. IEEE limits the number of terms
and wildcards per query, so this string is shorter: no `MCI`/`sMRI`
abbreviations, no wildcards except `alzheimer*`, and no task block (nearly
every record that matches the other three blocks matches it, and screening
removes the rest):

```
(alzheimer* OR dementia OR "mild cognitive impairment")
AND (MRI OR "magnetic resonance" OR neuroimaging)
AND ("deep learning" OR "neural network" OR CNN OR transformer OR "transfer learning")
```

**Supplementary dataset-name search (§4)**, same filters per database:

```
Scopus:
TITLE-ABS-KEY((alzheimer* OR dementia OR "mild cognitive impairment" OR mci)
  AND (adni OR oasis OR aibl OR kaggle)
  AND ("deep learning" OR "convolutional neural network" OR cnn
       OR "vision transformer" OR transformer* OR "spiking neural"
       OR "neural network" OR "transfer learning"))
AND NOT TITLE-ABS-KEY(mri OR "magnetic resonance" OR neuroimag* OR smri)
AND PUBYEAR > 2017 AND (DOCTYPE(ar) OR DOCTYPE(cp)) AND LANGUAGE(english)

Web of Science (Topic):
(alzheimer* OR dementia OR "mild cognitive impairment" OR MCI)
AND (ADNI OR OASIS OR AIBL OR kaggle)
AND ("deep learning" OR "convolutional neural network*" OR CNN
     OR "vision transformer*" OR transformer* OR "spiking neural"
     OR "neural network*" OR "transfer learning")
NOT (MRI OR "magnetic resonance" OR neuroimag* OR sMRI)

IEEE Xplore (All Metadata):
(alzheimer* OR dementia OR "mild cognitive impairment")
AND (ADNI OR OASIS OR AIBL OR kaggle)
AND ("deep learning" OR "neural network" OR CNN OR transformer OR "transfer learning")
NOT (MRI OR "magnetic resonance" OR neuroimaging)
```

These are the strings as executed on 2026-11-03; they are frozen.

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

- **Seed set** (3 papers) and **validation set** (the rest). The split was
  made for active-learning screening; under random-sample screening
  (v0.9, §6.2) all 15 serve as known items for the search check.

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
2. Deduplicate (`search/merge.py`): two records are the same study if
   their DOIs match, or if their normalised titles (≥ 30 characters) match
   and their publication years differ by at most 1; matches are merged
   transitively. Record counts per source and after deduplication.
3. **Screening guide.** Decisions follow `screening_guide.md` (the §3
   criteria as six ordered questions, borderline rulings, reason codes).
   Rulings added during screening are logged there with dates.
4. **Inter-rater calibration.** The reviewer labels 100 random records
   against §3 (round 1). A second rater (Elikem, calibration only) labels the
   same 100 records independently, in a different order, using only
   `screening_guide.md` and the labelling page (round 2): no access to the
   round 1 labels and no discussion of records until both rounds are
   submitted. Cohen’s κ between the two raters is computed on
   include/exclude, with raw agreement and agreement on exclusion reasons
   reported alongside. Disagreements are then discussed and resolved
   against §3; any clarification is added to the guide (dated) before
   screening starts. If κ < 0.6, a further 50 records go through both
   raters after the clarification. The second rater takes no part in
   screening, full-text assessment, or extraction. The final κ and the
   clarified wording are reported.

   **Result (2026-11-03).** Round 1 by A. Tang, round 2 by Elikem,
   independently, same day. Include/exclude agreement 100/100, Cohen’s
   κ = 1.00 (both 56% included). Exclusion reasons agreed on 43 of 44
   shared exclusions; the one difference (a reason-code ordering case)
   is added as a ruling to `screening_guide.md`. No criteria changes were
   needed. Labels: `search/labels/calibration_round{1,2}.csv`; script:
   `search/calibration_kappa.py`.

### 6.2 Random-sample screening (title/abstract, then full text)

The analysis needs a random sample of eligible studies, not a census, so
records are screened in random order and screening stops once the sample
is complete. This replaces screening every record.

- **Sampling frame:** the 6,894 deduplicated records in the date range,
  minus the 100 calibration records already seen by the reviewer:
  **6,794 records** — 661 published 2018–2020 and 6,133 published
  2021–2026 (online-first records dated 2027 belong to the second stratum).
- **Order:** within each stratum the records are shuffled once with a fixed
  seed (`search/make_sample.py`, seed 20261103) and the order is committed
  (`search/screening_order.csv`) before screening starts.
- **Procedure:** the reviewer works down each stratum’s list in order.
  Each record gets a title/abstract decision (§3, `screening_guide.md`;
  liberal inclusion, uncertain flag). Each title/abstract inclusion goes to
  full-text assessment (§6.4). No record may be skipped; a record whose
  full text cannot be obtained counts as “not retrievable”.
- **Stopping:** a stratum stops when **50 studies are eligible at full
  text**. Every record up to that point counts as screened.
- **Expected effort** (from calibration round 1: 56% included at
  title/abstract; assuming ≈75% pass full text): about 150 records in
  2018–2020 and 120 in 2021–2026.
- **Estimated number of eligible studies** (reported, not a census): per
  stratum, the stratum size × the proportion of screened records found
  eligible, with a 95% Wilson interval; summed over strata.
- **No active-learning tool** is used. Relevance ranking would make the
  screened records a non-random sample.

### 6.3 Sample size and precision

**100 eligible studies: 50 from 2018–2020** (the window audited by Wen et
al. 2020) **and 50 from 2021–2026.** If a stratum has fewer than 50
eligible studies, all of them are included.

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

**LLM-assisted proposals (from v1.4).** For each retrieved full text, an
LLM (Claude, Anthropic) reads the PDF and proposes a decision, a single
reason, an uncertain flag, and the supporting evidence (the passage the
decision rests on). The reviewer verifies every proposal against the paper
and confirms or overrides it; only the reviewer’s decision counts. The log
(`search/labels/fulltext_<period>.csv`) records the proposal, the evidence,
and whether the reviewer overrode it. The number of overrides is reported,
and the LLM’s role is stated in the methods.

## 7. Data extraction

### 7.1 Procedure

The form (§7.2) is piloted on 10 papers from the known-item set and
revised once. The reviewer extracts all included studies. A random 20% are
re-extracted at least 14 days later without consulting the first
extraction; per-item intra-rater agreement is reported. If agreement on the
split-unit item (E8) is below κ 0.7, E8 is re-extracted for all studies.

**LLM-assisted proposals (from v1.7).** As for full-text assessment
(§6, v1.4), an LLM (Claude, Anthropic) reads each PDF and proposes values for
E2–E16, with the page or section and a quote for E8, E9, E10 and E15, and an
uncertain flag where the text supports more than one answer. E17 is derived
from E8–E10 by the rule below, not proposed. The reviewer verifies every
proposed value against the paper and confirms or corrects it; only the
reviewer’s values count. The proposals are kept unchanged
(`search/labels/extraction*_proposed.csv`), so the number of corrected
values per item is reported. The pilot and the guide revision proceed as
above on the verified pilot. Re-extraction is done by the reviewer
**without** proposals, so intra-rater agreement compares the reviewer’s
independent extraction with the verified sheet.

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
  pooled 2018–2026 estimates weight each stratum by its estimated number
  of eligible studies (§6.2).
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
statement that screening used a random sample of records in a fixed,
pre-committed order, with records screened vs not screened per stratum.

Shared in this repository on publication: search strings with dates and
counts, the deduplicated record file (identifiers only where licences
require), the screening order and decisions, the sampling seed and draw
order, the extraction sheet, and analysis code.

## 10. Timeline (target)

| Step | Duration |
|---|---|
| Pilot: search tuning, known-item check | 2 weeks |
| OSF registration | — |
| Final searches and deduplication | 1 week |
| Calibration rounds 1 (reviewer) and 2 (second rater) | 1 week |
| Random-sample screening, title/abstract and full text (≈270 records, ≈130 full texts) | 3–4 weeks |
| Extraction (100 studies) and 20% re-extraction after ≥ 14 days | 3–4 weeks |
| Analysis and writing | 4 weeks |

About 4–5 months in total, running alongside Paper 1. No GPU dependency.

## 11. References

- Collins G. S. et al. (2024). TRIPOD+AI statement: updated guidance for
  reporting clinical prediction models that use regression or machine
  learning methods. *BMJ* 385, e078378.
- Page M. J. et al. (2021). The PRISMA 2020 statement: an updated guideline
  for reporting systematic reviews. *BMJ* 372, n71.
- Rethlefsen M. L. et al. (2021). PRISMA-S: an extension to the PRISMA
  statement for reporting literature searches in systematic reviews.
  *Systematic Reviews* 10, 39.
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
| 2026-11-03 | 0.6 | Full-text sample: 100 studies, 50 per period (2018–2020, 2021–2026), replacing 3 × 100 | Team decision on workload; keeps the before/after-Wen comparison |
| 2026-11-03 | 0.7 | Search completed and merged; PubMed used for scoping/validation only | Coverage by Scopus + Web of Science; 12/12 known-item recall |
| 2026-11-03 | 0.8 | Single reviewer (A. Tang) for all stages; test–retest calibration, delayed re-assessment and re-extraction replace dual screening and double extraction | Team decision |
| 2026-11-03 | 0.9 | Random-sample screening in a fixed order until 50 eligible per stratum replaces full ASReview screening; calibration records excluded from the frame | Calibration showed 56% title/abstract inclusion, so active learning would require screening most of 6,894 records; the analysis needs only a random sample of eligible studies |
| 2026-11-03 | 1.0 | Calibration round 2 done by an independent second rater (Elikem) instead of a ≥ 7-day test–retest by the reviewer; κ is inter-rater; the second rater has no other role | Inter-rater agreement tests whether the criteria are applied reproducibly by someone else, and it can be run without the 7-day wait; screening remains single-reviewer |
| 2026-11-03 | 1.1 | Executed Web of Science, IEEE Xplore and supplementary strings written out in full (IEEE string is shorter than the other databases'); deduplication rule described as implemented | Registration must show the exact strings; the earlier text said “the same blocks” for IEEE, which was inaccurate |
| 2026-11-03 | 1.2 | Protocol frozen by git tag `prereg-paper2` before screening; OSF registration deferred | Allows screening to start now; the tag is a public, timestamped record of the plan |
| 2026-11-03 | 1.3 | No OSF registration; the `prereg-paper2` tag is the record of the protocol | Team decision |
| 2026-11-03 | 1.4 | Full-text assessment: an LLM proposes each decision with quoted evidence; the reviewer verifies every one; overrides reported | Single-reviewer workload; verification keeps the decision with the reviewer and the override count makes the LLM’s accuracy visible |
| 2026-11-04 | 1.5 | Publication criterion: papers of 2 pages or fewer are not full conference papers (exclude: `publication`) | Ruling during 2021–2026 full-text assessment (record at position 23); applied to both periods, where it changes no other decision |
| 2026-11-04 | 1.6 | Extraction guide (`extraction_guide.md`) and sheet (`search/make_extraction.py`) written before the pilot. Value lists made operational: E2 adds `OASIS-unspec`; E3 adds `features` (MRI-derived numbers); E11 adds `na` (no early-stage class in any task); E13 adds `other-deep` (author-trained deep comparators). E17 rule unchanged | Both sampling strata complete (50 + 50); definitions fixed before any extraction so that re-extraction agreement measures consistency, not changed rules |
| 2026-11-05 | 1.7 | Extraction: an LLM proposes E2–E16 with quoted evidence; the reviewer verifies every value; proposals kept and corrections counted per item; re-extraction done without proposals | Single-reviewer workload (about 110 papers × 15–25 min); same safeguards as v1.4, and re-extraction stays an independent human check |
