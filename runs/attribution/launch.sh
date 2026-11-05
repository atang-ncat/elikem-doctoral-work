#!/bin/bash
# Exploratory attribution analysis: repeat 0, fold 0, age >= 60, frozen LRs.
cd /scratch2/atang/projects/elikem-project
run() { python src/train.py --model $1 --protocol $2 --cohort age60 --repeat 0 --fold 0 --gpu $3 --lr $4 \
          --save-weights --out runs/attribution/$2/$1 > runs/attribution/$2_$1.log 2>&1; }
( run resnet18 grouped 0 0.0003; run resnet18 leaked 0 0.0003 ) &
( run densenet121 grouped 1 0.0003; run densenet121 leaked 1 0.0003 ) &
( run efficientnet_b0 grouped 2 0.0003; run efficientnet_b0 leaked 2 0.0003 ) &
( run vit_b_16 grouped 3 0.0001; run vit_b_16 leaked 3 0.0001 ) &
wait
echo ALL DONE
