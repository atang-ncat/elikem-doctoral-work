#!/usr/bin/env bash
# Start ASReview LAB 3.0.8 for the second screener on the project server.
# Listens on localhost only. From your laptop, open a tunnel:
#   ssh -N -L 5000:127.0.0.1:5000 <user>@UR0060308S424016
# then browse to http://127.0.0.1:5000
#
# Projects live outside the repo (they contain the screener's labels and must
# stay blind to the other screener). Export them into this folder at the end.
set -euo pipefail
VENV=/scratch2/atang/venvs/asreview-3.0.8
export ASREVIEW_PATH=${ASREVIEW_PATH:-/scratch2/atang/asreview-projects}
mkdir -p "$ASREVIEW_PATH"
cd "$ASREVIEW_PATH"   # ASReview writes caches to the working directory
exec "$VENV/bin/asreview" lab --host 127.0.0.1 --port "${PORT:-5000}" --no-browser "$@"
