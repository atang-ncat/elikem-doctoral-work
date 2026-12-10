#!/bin/bash
# Paper 4 planted artefact, second pilot (approved 2026-12-10): checkpoint chosen on
# clean inner validation; two strengths: p90 (0.90 / 0.05) and p70 (0.70 / 0.30).
# One job at a time on GPU 0; stops at the first failure.
cd /scratch2/atang/projects/elikem-project
export OMP_NUM_THREADS=2
L=runs/paper4/pilot_train
step() { echo "$(date -Is) START $NAME"; "$@" > $L/$NAME.log 2>&1 || { echo "$(date -Is) FAIL $NAME"; exit 1; }; echo "$(date -Is) DONE $NAME"; }
for v in "p90 0.90 0.05" "p70 0.70 0.30"; do
  set -- $v
  for m in resnet18 efficientnet_b0 densenet121 vit_b_16; do
    NAME=artefact_v2_$1_$m step python src/paper4_train.py --condition artefact --model $m --repeat 0 --fold 0 \
      --gpu 0 --select clean --p-case $2 --p-control $3 --out runs/paper4/artefact_v2/$1/age60/$m/r0_f0
  done
done
echo "$(date -Is) ALL DONE"
