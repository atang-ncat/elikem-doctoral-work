# Paper 3: compute cost (from run records; nothing estimated)

## Feature extraction (one GPU, every slice once, frozen weights)

| encoder | seconds |
|---|---|
| biomedclip | 44.1 |
| clip | 50.5 |
| dinov2 | 71.0 |
| resnet18 | 10.2 |
| vit_b_16 | 51.4 |
| total | 227.2 |

## LLaVA-Med (one shard per GPU)

| question | GPUs | wall (h, slowest shard) | GPU-hours |
|---|---|---|---|
| dementia | 3 | 2.80 | 7.85 |
| age control (A1) | 4 | 1.34 | 4.57 |

Dementia: the final pass scored every slice (from chunk 0); an earlier, interrupted attempt is not counted.

## Stage wall-clock time (between log stamps)

| log | stage | start | hours | resumed |
|---|---|---|---|---|
| pipeline.log | 1/4 LLaVA-Med zero-shot on GPUs 0, 1, 3 | 2026-11-05 13:39 | 2.82 |  |
| pipeline.log | 2/4 slice probe S | 2026-11-05 16:28 | 2.52 |  |
| pipeline.log | 3/4 leaked slice probe L | 2026-11-05 18:59 | 3.11 | yes |
| pipeline.log | 4/4 evaluation and mechanism | 2026-11-05 22:06 | 0.03 |  |
| posthoc.log | 1/4 A2 scan-level split R | 2026-11-06 11:17 | 3.95 |  |
| posthoc.log | 2/4 A3 raw-pixel probes P and PB | 2026-11-06 15:14 | 0.02 |  |
| posthoc.log | 3/4 A1 LLaVA-Med age control (4 GPUs) | 2026-11-06 15:15 | 1.36 |  |

Not logged: P and P+B probes, CLIP and BiomedCLIP zero-shot (no timing records).
