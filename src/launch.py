"""Queue train.py jobs across GPUs. Finished jobs (metrics.json exists) are
skipped, so the launcher can be stopped and restarted at any time.

Stages
  grid   repeat 0, grouped protocol, every LR in the grid, both cohorts.
         LR is then chosen per model x cohort from the *inner validation*
         score only (best_val_macro_f1), never from the test folds:
         python src/aggregate.py --grid  ->  reports/lr_choice.json
  main   every model x protocol x cohort x repeat x fold, at the chosen LR.
  matched  post hoc control requested in review (2026-12): the leaked outer
         split trained with the grouped recipe (protocol leaked_matched):
         subject-balanced sampling, images per epoch capped at the matching
         grouped run's (training subjects x per_subject), subject-level inner
         validation. Default: resnet18 and vit_b_16, age60, 5 x 5 folds,
         at the chosen LR.

Usage:
  python src/launch.py --stage grid [--models ...] [--gpus 0 1 2 3] [--per-gpu 2]
  python src/launch.py --stage main
  python src/launch.py --stage main --dry-run     # list jobs only
  python src/launch.py --stage matched --models resnet18 vit_b_16 --cohorts age60 \
      --gpus 0 --per-gpu 1
Set ELIKEM_RUNS / ELIKEM_REPORTS to redirect output (tests).
"""

import argparse
import itertools
import json
import queue
import subprocess
import sys
import threading
import os
import time
from pathlib import Path

from subjects import ROOT

# Overridable for tests, so test output never lands in the real runs/ tree.
RUNS = Path(os.environ.get("ELIKEM_RUNS", ROOT / "runs"))
REPORTS = Path(os.environ.get("ELIKEM_REPORTS", ROOT / "reports"))

MODELS = ["vit_b_16", "efficientnet_b0", "densenet121", "resnet18"]  # slowest first
LR_GRID = [1e-4, 3e-4, 1e-3]
COHORTS = ["age60", "full"]
PROTOCOLS = ["grouped", "leaked"]


def lr_tag(lr):
    return f"lr{lr:g}"


def jobs_for(args):
    jobs = []
    if args.stage == "grid":
        for m, c, lr, f in itertools.product(args.models, args.cohorts, LR_GRID, range(5)):
            out = RUNS / "grid" / c / m / lr_tag(lr) / f"r0_f{f}"
            jobs.append((out, ["--model", m, "--protocol", "grouped", "--cohort", c,
                               "--repeat", "0", "--fold", str(f), "--lr", str(lr)]))
    elif args.stage == "matched":
        choice = json.loads((REPORTS / "lr_choice.json").read_text())
        for m, c, r, f in itertools.product(args.models, args.cohorts, range(args.repeats), range(5)):
            g = json.loads((RUNS / "grouped" / c / m / f"r{r}_f{f}" / "config.json").read_text())
            cap = g["n_train_subjects"] * g["per_subject"]
            out = RUNS / "leaked_matched" / c / m / f"r{r}_f{f}"
            jobs.append((out, ["--model", m, "--protocol", "leaked_matched", "--cohort", c,
                               "--repeat", str(r), "--fold", str(f), "--lr", str(choice[c][m]),
                               "--leaked-epoch-images", str(cap)]))
    else:
        choice_path = REPORTS / "lr_choice.json"
        if not choice_path.exists():
            sys.exit("reports/lr_choice.json missing: run the grid stage and "
                     "`python src/aggregate.py --grid` first")
        choice = json.loads(choice_path.read_text())
        for m, p, c, r, f in itertools.product(args.models, args.protocols, args.cohorts,
                                               range(args.repeats), range(5)):
            lr = choice[c][m]
            out = RUNS / p / c / m / f"r{r}_f{f}"
            jobs.append((out, ["--model", m, "--protocol", p, "--cohort", c,
                               "--repeat", str(r), "--fold", str(f), "--lr", str(lr)]))
    return [(o, a) for o, a in jobs if not (o / "metrics.json").exists()]


def worker(gpu, q, lock, state):
    while True:
        try:
            out, a = q.get_nowait()
        except queue.Empty:
            return
        out.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(ROOT / "src" / "train.py"), *a, *state["extra"],
               "--gpu", str(gpu), "--out", str(out)]
        t0 = time.time()
        with (out / "stdout.log").open("w") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
        with lock:
            state["done"] += 1
            if rc != 0:
                state["failed"].append(str(out))
            print(f"[{state['done']}/{state['total']}] gpu{gpu} rc={rc} "
                  f"{time.time() - t0:6.0f}s {out.relative_to(RUNS)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["grid", "main", "matched"], required=True)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--cohorts", nargs="+", default=COHORTS)
    ap.add_argument("--protocols", nargs="+", default=PROTOCOLS)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--per-gpu", type=int, default=2, help="concurrent jobs per GPU")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="extra train.py arguments (tests only, e.g. --extra --epochs 2)")
    args = ap.parse_args()

    jobs = jobs_for(args)
    print(f"{len(jobs)} jobs to run")
    if args.dry_run:
        for o, _ in jobs:
            print(o.relative_to(RUNS))
        return
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    lock = threading.Lock()
    state = {"done": 0, "total": len(jobs), "failed": [], "extra": args.extra}
    threads = [threading.Thread(target=worker, args=(g, q, lock, state))
               for g in args.gpus for _ in range(args.per_gpu)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"finished: {state['done'] - len(state['failed'])} ok, {len(state['failed'])} failed")
    for f in state["failed"]:
        print("  FAILED", f)
    sys.exit(1 if state["failed"] else 0)


if __name__ == "__main__":
    main()
