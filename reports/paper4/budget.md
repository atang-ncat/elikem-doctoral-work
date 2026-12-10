# Paper 4 training budget (src/paper4_budget.py)

Job wall time from reports/models/runtime.csv (Paper 1, one run per GPU); weights size from runs/attribution/. With one job at a time, GPU-hours equal wall-clock hours.

## By condition (4 architectures)

| tier | condition | runs | GPU-h | disk GB |
|---|---|---|---|---|
| core | grouped age60 r0 | 20 | 1.1 | 2.2 |
| core | leaked age60 r0 | 20 | 2.8 | 2.2 |
| core | leaked_matched age60 r0 | 20 | 0.7 | 2.2 |
| core | grouped full r0 | 20 | 2.2 | 2.2 |
| core | age-only model (ND, full) r0 | 20 | 2.2 | 2.2 |
| core | planted artefact, full (0.90/0.05), grouped age60 r0 | 20 | 1.1 | 2.2 |
| core | planted artefact, partial (0.70/0.30), grouped age60 r0 | 20 | 1.1 | 2.2 |
| core | grouped age60 r1-r4 (retrain stability) | 80 | 3.8 | 8.7 |
| core | grouped age60 r0 f0, 4 new seeds | 16 | 0.7 | 1.7 |
| secondary | leaked full r0 | 20 | 6.8 | 2.2 |
| secondary | leaked_matched full r0 | 20 | 2.2 | 2.2 |

## By tier

| tier | runs | GPU-h | of which ViT-B/16 | disk GB |
|---|---|---|---|---|
| core | 236 | 15.7 | 8.7 | 25.5 |
| secondary | 40 | 9.0 | 5.1 | 4.3 |

Paper 1 main runs for comparison: 400 runs, 62.6 GPU-h.

Weights per run (MB): densenet121 28, efficientnet_b0 16, resnet18 45, vit_b_16 343
