# Review of the original manuscript

Source: `drive-folder/Deep Learning for Alzheimer's Disease Classification from MRI Imaging.docx`
(≈3,800 words, 16 figures, 6 tables). Reviewed 2026-11-03.

**Summary.** The literature sections are good and reusable. The experimental
sections cannot be kept. The draft already argues Paper 1’s thesis
(per-class metrics matter, slice-level leakage inflates accuracy, early
stage is unsolved), but its own experiment commits the leakage it
criticises.

## Factual problems (must not survive in any form)

1. **§3: “All model evaluations used subject-level data splitting to prevent
   leakage.”** False. Reproducing `TestAT/main.py`’s split shows all 347
   test subjects were also in training (`docs/RESEARCH_PLAN.md`, “The 99.4%
   run, reproduced”). The same paragraph criticises Vinukonda & Jagadesh for
   a random split, which is what the notebooks did.
2. **Every number** in the abstract, §4, Table 1, and conclusions (ViT
   97–100%, EfficientNet 91–100%, etc.) comes from the leaked split.
3. **“OASIS … a longitudinal collection.”** OASIS-1 is cross-sectional (one
   visit per person; `MR2` is a same-week reliability rescan). No subject
   counts, ages, or the 147 unrated Non-Demented subjects are reported.
4. **“Identical preprocessing”** is claimed, but figure captions describe
   per-model preprocessing; the SNN used lower resolution; the legacy notes
   say DenseNet/EfficientNet XAI ran on a CPU subset.
5. **The abstract promises energy-consumption results; none are reported.**
   §4.4 says the SNN used more compute than all other models, without
   measurements.
6. **SNN inconsistency:** text says 0% on Very Mild; Figure 15’s caption
   says complete failure on Moderate.
7. **§6.3** explains the ViT “advantage” by self-attention capturing
   distributed atrophy. Post-hoc on leaked numbers; remove.
8. “Per-class accuracy” is undefined (recall? one-vs-rest accuracy?).

## Claims to verify before reuse

- “Same model … lose 16 percentage points” (Sharma & Acharya 2025,
  99.89% → 84%, OASIS → Kaggle). Check whether their “Kaggle” test set is
  itself derived from OASIS or ADNI; if OASIS-derived, the claim weakens.
- “MCI detection plateaus at AUC 0.62–0.72 regardless of architecture”:
  needs sources.
- Nielsen et al. 2024 AUCs (texture 0.84, cortical thickness 0.80, ResNet-18
  features 0.57, combined classical 0.88): check against the preprint.
- Liu et al. 2022 MCI conversion figures (23% vs 8.8%).
- References lack volumes/pages; the author list and affiliations are
  incomplete; Yagis 2021 and Wen 2020 are missing.

## Reuse map

| Manuscript section | Destination | Condition |
|---|---|---|
| Intro ¶2–3 (benchmark ≠ clinical accuracy; MCI ceiling; unvalidated saliency) | Paper 1 intro | Keep the thesis; verify statistics; add Yagis 2021, Wen 2020 |
| §2.1 hippocampal biomarkers (volume → texture) | Paper 1 background, condensed | Good |
| §2.2 DL vs classical features | Paper 1 background | Motivates the age + nWBV + eTIV baseline and the optional radiomics baseline |
| §2.3 external validation | Paper 1 background + limitations | Good |
| §6.1 errors are clinically structured (VMD ↔ ND/MD) | Paper 1 discussion | Now testable on honest folds; the baseline already shows it (age ≥ 60: 22 VMD → ND, 20 → MD) |
| §6.1 Liu et al. MCI-conversion box | Paper 1 discussion (brief) or Paper 2 | Cannot be tested on OASIS-1 (no follow-up) |
| §6.2 per-class metrics are mandatory | Paper 1 discussion | Replace the SNN example with leaked-vs-grouped results |
| §6.4 contradictions table, §6.5 rigour scores, §7 five gaps, field synthesis | **Paper 2** | Seed material; contradiction #11 (data splitting) is Paper 2’s central question |
| Abstract, §3 dataset, §4 per-model results, §5 results, §6.3, §8 conclusions | — | Rewrite from new results |

Estimated reuse in Paper 1: ≈30% of text (intro, background, parts of the
discussion). Dataset, methods, results, and conclusions are new.

## Figures

The 16 figures (sample slices per model, training curves, confusion
matrices, SNN raster) are from the leaked runs and are not reused. Sample
slices may be regenerated from `data/processed/` with the new preprocessing.
