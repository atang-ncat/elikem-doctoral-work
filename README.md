# OASIS Alzheimer’s MRI staging

Doctoral research repository for a four-class OASIS-1 MRI staging study.
The work is limited to this Alzheimer’s project. Papers are written in LaTeX.
Experiments are reimplemented from the original notebooks; those notebooks are
not the publication record.

## Papers

1. **Architecture comparison** — ResNet18, DenseNet121, EfficientNet-B0, a
   spiking network, and ViT-B/16, scored one prediction per subject.
2. **Evaluation review** — how Alzheimer’s MRI papers split data, report
   early-stage performance, and test outside the training set. Not a generic
   census of deep learning for Alzheimer’s.
3. **Vision-language models** — CLIP, a medical vision-language encoder, and
   a zero-shot prompt on the same subjects and classes as Paper 1.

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

Build a subject-level split from OASIS filenames (`OAS1_####_MR1_mpr-*_slice.jpg`)
before any model is retrained. Slice-level `random_split` is how the current
notebooks leak.
