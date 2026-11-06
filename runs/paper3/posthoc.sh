#!/usr/bin/env bash
# Post hoc additions A1-A3 (design.md §9.1, recorded 2026-11-06 before this ran).
# One job at a time (the machine crashed when CPU probes and 4-GPU LLaVA-Med ran together).
set -euo pipefail
cd "$(dirname "$0")/../../src"
stamp() { echo "[$(date '+%F %T')] $*"; }
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HOME=/scratch2/atang/hf_cache
stamp "1/4 A2 scan-level split R"
python probes.py --cond R --jobs 12
stamp "2/4 A3 raw-pixel probes P and PB"
python probes.py --cond P --encoders pixels_56 --jobs 12
python probes.py --cond PB --encoders pixels_56 --jobs 12
stamp "3/4 A1 LLaVA-Med age control (4 GPUs)"
for i in 0 1 2 3; do
  python zeroshot_llavamed.py age --shard $i --nshards 4 --device cuda:$i > ../runs/paper3/llavamed_age_shard$i.log 2>&1 &
done
wait
python zeroshot_llavamed.py agemerge
stamp "4/4 done"
