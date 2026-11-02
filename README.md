# OASIS Alzheimer’s MRI staging

Doctoral research repository for a four-class OASIS-1 MRI staging study.
The work is limited to this Alzheimer’s project. Papers are written in LaTeX.
Experiments are reimplemented from the original notebooks; those notebooks are
not the publication record.

## Papers

1. **Leakage, age, and Very Mild** — leaked slice split vs subject-grouped
   CV, plus age / nWBV baselines. Not a five-model bake-off.
2. **After Wen 2020** — Kaggle OASIS papers, transformers, and whether
   early-stage and external validation improved after the leakage warnings.
3. **Frozen probes** — CLIP, a medical VLM, DINOv2, and a zero-shot floor,
   on the same folds as Paper 1. Plan for a negative result.

The plan, data limits, and what is out of scope are in
[`docs/RESEARCH_PLAN.md`](docs/RESEARCH_PLAN.md).

## Layout

```
docs/RESEARCH_PLAN.md     research plan
papers/01-architecture-comparison/
papers/02-evaluation-review/
papers/03-vision-language/
src/                      shared loaders and evaluation
data/                     pointers only; images are not in git
legacy/                   notes on the original Drive dump
```

The Google Drive copy lives locally in `drive-folder/` and is gitignored.
Images, checkpoints, and duplicate PDFs stay there until they are inventoried
into `data/`.

## First engineering step

Write subject-grouped **fold assignment files** (not a single train/val/test
split) from OASIS filenames, then fit the age / nWBV / eTIV baselines.
No imaging training until those files are committed.
