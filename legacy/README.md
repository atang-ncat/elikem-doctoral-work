# Original Drive dump

Kept locally in `../drive-folder/` and gitignored.

| Path | Role |
|---|---|
| `First Az Models/` | Five-architecture notebooks behind the Word draft |
| `Model 2/`, `Model 2 completed/` | LoRA and Optuna variants |
| `Dementia XAI/` | GRAD-CAM notebooks; DenseNet/EfficientNet used a CPU subset |
| `TestAT/` | ResNet18 script and a slice-split 99.4% run |
| `Papers comparison/` | Synthesis, contradictions, methods audit, research gaps |
| `Deep Learning for Alzheimer's … MRI Imaging.docx` | Draft manuscript; reviewed in [`manuscript_review.md`](manuscript_review.md) |
| `Alzheimer's ML lit review articles/` | PDFs; `Targeted publications/` are IEEE search printouts |

All of these use `random_split` on slices. Reimplement in `src/` instead of
editing the notebooks into papers.
