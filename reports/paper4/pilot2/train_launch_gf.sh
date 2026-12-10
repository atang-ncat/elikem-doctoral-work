#!/bin/bash
# Paper 4 pilot: GF (grouped, full cohort, r0 f0, Paper 1 seed) with weights saved, comparator for H2a.
# Approved 2026-12-10. One job at a time on GPU 0; stops at the first failure.
cd /scratch2/atang/projects/elikem-project
export OMP_NUM_THREADS=2
L=runs/paper4/pilot_train
step() { echo "$(date -Is) START $NAME"; "$@" > $L/$NAME.log 2>&1 || { echo "$(date -Is) FAIL $NAME"; exit 1; }; echo "$(date -Is) DONE $NAME"; }
for m in resnet18 efficientnet_b0 densenet121 vit_b_16; do
  lr=$(python -c "import json;print(json.load(open('reports/lr_choice.json'))['full']['$m'])")
  NAME=gf_$m step python src/train.py --model $m --protocol grouped --cohort full --repeat 0 --fold 0 --gpu 0 \
    --lr $lr --save-weights --out runs/paper4/gf/grouped/full/$m/r0_f0
done
echo "$(date -Is) ALL DONE"
