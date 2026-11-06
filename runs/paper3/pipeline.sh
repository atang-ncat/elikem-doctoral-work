#!/usr/bin/env bash
# Paper 3 remaining runs, one stage at a time (the machine crashed twice when
# all GPUs and all CPU cores were busy together). Every stage is resumable:
# LLaVA-Med skips finished 2,000-slice chunks, probes skip finished
# encoder-cohorts. Rerun this script after a crash.
#
# Usage: nohup setsid bash runs/paper3/pipeline.sh > runs/paper3/pipeline.log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/../../src"
LOG=../runs/paper3
stamp() { echo "[$(date '+%F %T')] $*"; }

stamp "1/4 LLaVA-Med zero-shot on GPUs 0, 1, 3"
GPUS=(0 1 3)
pids=()
for i in "${!GPUS[@]}"; do
  python zeroshot_llavamed.py score --shard "$i" --nshards "${#GPUS[@]}" --device "cuda:${GPUS[$i]}" --batch 8 \
    >> "$LOG/llavamed_shard$i.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
python zeroshot_llavamed.py merge

export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
stamp "2/4 slice probe S"
python probes.py --cond S --jobs 12
stamp "3/4 leaked slice probe L"
python probes.py --cond L --jobs 12

stamp "4/4 evaluation and mechanism"
python paper3_eval.py > /dev/null 2>&1
CUDA_VISIBLE_DEVICES=0 python mechanism.py > /dev/null 2>&1
stamp "done"
