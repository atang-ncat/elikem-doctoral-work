# Paper 3 — Foundation-model features vs task-trained CNNs

Same subjects, classes, and folds as Paper 1.

Conditions: frozen CLIP + linear head, frozen BiomedCLIP + linear head,
frozen DINOv2 + linear head, and a zero-shot prompt (floor). One prediction
per subject. Compare which Very Mild subjects are missed, not only how many.

Linear probes are the main experiment; a near-chance zero-shot result is
expected. If all results are null, this becomes a dissertation chapter.

Do not start until Paper 1’s fold files exist.

Design and draft pre-registration: [`design.md`](design.md) (encoders,
conditions, outcomes, hypotheses H1–H5, compute). Freeze as tag
`prereg-paper3` before any probe is fitted.
