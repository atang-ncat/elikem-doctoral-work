#!/usr/bin/env bash
# Stages 3-4 of pipeline.sh after the L crash (2026-11-05): probes.py now pools
# a subject's slice logits over the folds of a repeat (Paper 1), so L no longer
# trips the duplicate-subject assert. LLaVA-Med and S are finished.
set -euo pipefail
cd "$(dirname "$0")/../../src"
stamp() { echo "[$(date '+%F %T')] $*"; }
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
stamp "3/4 leaked slice probe L"
python probes.py --cond L --jobs 12
stamp "4/4 evaluation and mechanism"
python paper3_eval.py > ../runs/paper3/eval.log 2>&1
CUDA_VISIBLE_DEVICES=0 python mechanism.py > ../runs/paper3/mechanism.log 2>&1
stamp "done"
