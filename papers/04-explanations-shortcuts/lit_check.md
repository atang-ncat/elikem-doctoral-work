# Paper 4 literature check (2026-12-09)

Question: can explanation methods tell a valid dementia-MRI classifier from
one whose performance comes from a known shortcut (participant leakage, age)?

Notes for the paper. Carry facts and citations only; quotes here are for
checking, not for reuse.

## Gap statement

No study has tested, against a measured null of retraining noise and a
planted-artefact positive control, whether explanation maps can tell a
dementia-MRI classifier that scores by participant leakage from one trained
on subject-grouped splits. The one brain-MRI precedent (Rumala 2023) is a
visual comparison of Grad-CAM examples, and our Paper 1 pilot did not
reproduce its pattern. Separately, the usual plausibility check (attribution
in the hippocampus or other atlas regions) has not been tested for whether it
can separate disease from normal ageing.

## Evidence, by source

Read status: **full** = full text read (PDF or HTML); **abstract** = abstract
or metadata only.

| Source | Read | What it tests | Leakage as shortcut? | Age as confound of maps? |
|---|---|---|---|---|
| Adebayo, Muelly, Abelson, Kim. ICLR 2022, arXiv 2212.04629 | full | Planted artefacts (text/hospital tag, stripe, background blur) in knee radiographs, bone-age radiographs, dog breeds; feature attribution, concept activation, training-point ranking. Detectable when the artefact is known and visible; blur not; attribution gives false alarms on clean models. | no | no |
| Cardozo et al. EDS, AIMLAI@CIKM 2022, arXiv 2211.07650 | full | Train 100 spurious and 100 clean models on dSprites/3dshapes with planted artefacts (e.g. a stripe); a classifier on explanations measures how much they reveal. Explainers carry the information even when humans miss it. | no | no |
| Achara et al. OSCAR, arXiv 2512.18888 (2025) | full | Shortcut = sex (CelebA, CheXpert, ADNI 3D MRI AD vs CN), induced by subsampling; Grad-CAM, LRP; subject-wise splits. | no | no (age only for stratifying splits) |
| Cajas et al. ShortKit-ML, medRxiv doi 10.64898/2026.04.29.26352053 | abstract | Probe on frozen chest X-ray embeddings for sex, age, race given the label; a planted marker found in all seeds. No attribution maps. | no | age as attribute in embeddings, not maps |
| Daghigh, Ayat. Evidence Before Accuracy, arXiv 2609.34520 | full | ADNI MRI+PET fusion, subject-level split; occlusion, Layer-CAM, Grad-CAM, Grad-CAM++; ROI enrichment vs control regions, ROI ablation, permutation nulls; shortcut *inputs* (silhouette, exterior, blank). Grad-CAM/Grad-CAM++ fall on cortical rim and image border. | no (leakage avoided by design) | no ("age" absent from text) |
| Lepcha et al. Biomarker Fidelity Score, bioRxiv doi 10.64898/2026.08.15.744687 | abstract | Overlap of 3D maps with 13 atlas AD regions; 5 methods × 3 architectures, ADNI-3 and OASIS-3. Integrated Gradients highest, GradCAM++ lowest. | no | not in abstract |
| Dyrba et al. 2021, Alz Res Ther, arXiv 2012.10294 | full | 3D CNN relevance maps; hippocampal relevance correlates with hippocampal volume. Age, sex, TIV, field strength regressed out of voxel values before training. | no | handled at the input, not tested on maps |
| Eitel, Ritter 2019, arXiv 1909.08856 | full | Ten identically configured CNNs (ADNI, patient-wise split); four attribution methods; consistency across retrains (L2, top-10 region overlap). | no | no |
| Young et al. 2025, Diagnostics 15:2348 | full (body, via fetch agent) | Scoping review of 44 AD deep-learning studies; leakage risk tiers; interpretability in 18.2% (8/44 for Grad-CAM; overlap between methods unclear); clinical validation of maps rare (Grad-CAM 1/8). | reviewed, not tested on maps | confounders in general only |
| Martin et al. 2023, Alzheimer's & Dementia, PMC10955773 | full | Systematic review, 92 studies. Of 58 imaging studies, 41 judged maps qualitatively against known neuroanatomy; 7 used statistical tests; 3 used simulated data. Recommends subject-level splits. | recommendation only | no |
| Adeyemi. ADD-Net+, arXiv 2611.35032 | full | Kaggle 4-class slice dataset (6,400 slices); fixes resampling leakage but the split is still **image level** ("cannot be fully excluded" that one person spans splits); Grad-CAM qualitative. | no | no |
| Rumala 2023, arXiv 2309.00350 (FAIMI@MICCAI) | full | ADNI 3D DenseNet; subject-wise vs record-wise vs late split; Grad-CAM examples: leaky models' maps more scattered and partly outside the brain. Visual only, no metric, few examples. | **closest; qualitative** | no |
| Lakyiere. Colposcopy Grad-CAM audit, NeurIPS 2026 WiML poster | abstract | Image- vs patient-level split (AUC 0.91–0.93 vs 0.50–0.55); off-tissue Grad-CAM share differed in opposite directions for two architectures. Not MRI. | **yes, negative result, abstract only** | no |
| Zhao et al. 2019, MLMI, arXiv 1907.12727 | full (via search agent) | Confounder-aware saliency; synthetic ground truth; HIV vs control MRI with age as confounder: removing age weakens ventricle saliency. | no | **closest; not dementia** |
| Sun, Koch, Baumgartner, MICCAI 2023, arXiv 2307.12344 | abstract | Injected confounders in chest X-ray; scores whether explanation methods catch them. | no | no |
| Tinauer et al. 2025, arXiv 2501.15831 | abstract | LRP + clustering finds a skull-stripping (brain contour) shortcut in ADNI. | no | no |
| Yagis et al. 2021, Sci Rep (PMC8604922) | snippet | Slice-level splits inflate OASIS/ADNI accuracy; no explanations. | no maps | no |

Paper 2 supports the motivation: of its 100 extracted studies, 15 were rated
low leakage risk, 53 high, 32 unclear (column `E17_leakage_risk` in
`papers/02-evaluation-review/search/labels/extraction.csv`). That extraction
recorded nothing about how explanations were evaluated.

## What changed from the starting framing

1. **Gap 1 is narrower than stated.** Rumala 2023 already looked at Grad-CAM
   under leaky vs subject-wise splits in brain MRI and reported a difference
   (by eye). The WiML colposcopy poster measured off-tissue share and found
   no consistent difference. So the claim is not "nobody looked", but
   "nobody tested it quantitatively, against retraining noise, with a
   matched control and a positive control". Our pilot (leaked and grouped
   SmoothGrad maps looked alike) conflicts with Rumala's reading, which is a
   useful finding to test properly.
2. **Gap 2 holds, with two qualifications.** Zhao et al. 2019 showed age can
   drive saliency (HIV, not dementia). Dyrba et al. 2021 remove age from the
   input voxels, so some dementia work handles age before training; nobody
   tests whether the plausibility check itself can separate disease from
   ageing. A model trained to predict age alone, with no disease
   information, is the direct test.
3. **EDS gives the main metric.** Its design (a classifier on explanations
   that tries to tell shortcut models from clean ones) fits leakage directly,
   and avoids needing a location for the shortcut.
4. **Evidence Before Accuracy** covers part of gap 3 (ROI enrichment plus
   ablation, rim concentration of Grad-CAM) on clean models. Gap 3 should be
   framed as plausibility vs faithfulness *on shortcut models*, not in
   general.
5. **DOIs.** The bioRxiv/medRxiv DOIs given with prefix 10.1101 do not
   resolve; the correct prefix is 10.64898. Both servers refused automated
   full-text fetches (HTTP 403), so ShortKit-ML and Biomarker Fidelity Score
   are known from their abstracts only; read the PDFs by hand before citing
   details.

## Still to read by hand

- ShortKit-ML and Biomarker Fidelity Score full texts (403 to automated fetch).
- Lakyiere 2026 WiML poster (abstract only; check whether a paper exists).
- Sun et al. 2023 full text (closest general method for scoring explainers).
- Chefer et al. 2021 and AttnLRP (Achtibat et al. 2024) for the ViT method.
