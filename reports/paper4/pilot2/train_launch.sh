#!/bin/bash
# Paper 4 pilot trainings, approved 2026-12-10: one job at a time on GPU 0.
# P (planted artefact) and A (age regressor), repeat 0 fold 0; grouped age60 r0 f0
# retrains with two new seeds (retraining null for the [pilot] margins).
# Stops at the first failure.
cd /scratch2/atang/projects/elikem-project
export OMP_NUM_THREADS=2
L=runs/paper4/pilot_train
step() { echo "$(date -Is) START $NAME"; "$@" > $L/$NAME.log 2>&1 || { echo "$(date -Is) FAIL $NAME"; exit 1; }; echo "$(date -Is) DONE $NAME"; }
for m in resnet18 efficientnet_b0 densenet121 vit_b_16; do
  NAME=artefact_$m step python src/paper4_train.py --condition artefact --model $m --repeat 0 --fold 0 --gpu 0
done
for m in resnet18 efficientnet_b0 densenet121 vit_b_16; do
  NAME=age_$m step python src/paper4_train.py --condition age --model $m --repeat 0 --fold 0 --gpu 0
done
for s in 20261210 20261211; do
  for m in resnet18 efficientnet_b0 densenet121 vit_b_16; do
    lr=$(python -c "import json;print(json.load(open('reports/lr_choice.json'))['age60']['$m'])")
    NAME=retrain_s${s}_$m step python src/train.py --model $m --protocol grouped --cohort age60 \
      --repeat 0 --fold 0 --gpu 0 --lr $lr --seed $s --save-weights --out runs/paper4/retrain/grouped/age60/$m/s${s}_r0_f0
  done
done
echo "$(date -Is) ALL DONE"
