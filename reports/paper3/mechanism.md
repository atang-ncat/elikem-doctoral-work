# Paper 3: mechanism and error overlap

## M1: age from the subject embedding (Non-Demented subjects, out-of-fold ridge)

| encoder | cohort | n | age SD | R² (mean ± SD over repeats) | MAE (years) |
|---|---|---|---|---|---|
| resnet18 | full | 266 | 24.2 | 0.796 ± 0.015 | 8.5 |
| resnet18 | age60 | 85 | 8.9 | 0.354 ± 0.076 | 5.9 |
| vit_b_16 | full | 266 | 24.2 | 0.880 ± 0.002 | 6.7 |
| vit_b_16 | age60 | 85 | 8.9 | 0.416 ± 0.068 | 5.6 |
| clip | full | 266 | 24.2 | 0.815 ± 0.009 | 8.4 |
| clip | age60 | 85 | 8.9 | 0.288 ± 0.024 | 6.2 |
| biomedclip | full | 266 | 24.2 | 0.814 ± 0.009 | 8.4 |
| biomedclip | age60 | 85 | 8.9 | 0.326 ± 0.082 | 5.9 |
| dinov2 | full | 266 | 24.2 | 0.868 ± 0.003 | 7.1 |
| dinov2 | age60 | 85 | 8.9 | 0.418 ± 0.072 | 5.5 |

## M2: identity retrieval (top-1 nearest neighbour is the same person)

Queries: first-session first-run slices (n = 21106); gallery: all other slices at the same index. Chance ≈ 0.0029. `pixels_56` is a raw-image reference.

| encoder | top-1 same person |
|---|---|
| resnet18 | 0.975 |
| vit_b_16 | 0.968 |
| clip | 0.884 |
| biomedclip | 0.955 |
| dinov2 | 0.973 |
| pixels_56 | 0.980 |

## Q4: Very Mild misses, age60 cohort (n = 58 Very Mild subjects)

Share of Very Mild subjects missed (miss rate ≥ 0.5 over repeats):

| model | missed |
|---|---|
| baseline | 0.72 |
| ft_densenet121 | 0.60 |
| ft_efficientnet_b0 | 0.60 |
| ft_resnet18 | 0.59 |
| ft_vit_b_16 | 0.62 |
| P_resnet18 | 0.57 |
| P_vit_b_16 | 0.52 |
| P_clip | 0.50 |
| P_biomedclip | 0.59 |
| P_dinov2 | 0.52 |

Missed by every model (baseline, 4 fine-tuned, 5 probes): 6 of 58.
Cohen's κ between missed indicators: all pairs median 0.32 (range 0.03 to 0.65); probe vs fine-tuned median 0.28.

Always-missed vs caught at least once (descriptive):

| Very Mild subjects | n | Age | MMSE | nWBV |
|---|---|---|---|---|
| caught by at least one | 52 | 76.4 ± 7.0 | 25.1 ± 3.7 | 0.724 ± 0.034 |
| missed by every model | 6 | 72.3 ± 5.9 | 28.3 ± 1.6 | 0.757 ± 0.034 |


## Q4: Very Mild misses, full cohort (n = 58 Very Mild subjects)

Share of Very Mild subjects missed (miss rate ≥ 0.5 over repeats):

| model | missed |
|---|---|
| baseline | 0.50 |
| ft_densenet121 | 0.55 |
| ft_efficientnet_b0 | 0.50 |
| ft_resnet18 | 0.60 |
| ft_vit_b_16 | 0.40 |
| P_resnet18 | 0.45 |
| P_vit_b_16 | 0.43 |
| P_clip | 0.43 |
| P_biomedclip | 0.41 |
| P_dinov2 | 0.38 |

Missed by every model (baseline, 4 fine-tuned, 5 probes): 2 of 58.
Cohen's κ between missed indicators: all pairs median 0.24 (range -0.10 to 0.61); probe vs fine-tuned median 0.19.

Always-missed vs caught at least once (descriptive):

| Very Mild subjects | n | Age | MMSE | nWBV |
|---|---|---|---|---|
| caught by at least one | 56 | 76.1 ± 7.0 | 25.3 ± 3.7 | 0.726 ± 0.034 |
| missed by every model | 2 | 71.5 ± 7.8 | 29.0 ± 1.4 | 0.779 ± 0.010 |

