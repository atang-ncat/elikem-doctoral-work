"""Paper 4 main trainings (analysis_plan.md, section 2; tag prereg-paper4).

236 runs, one at a time on one GPU, weights always saved, under
runs/paper4/main/<code>/<model>/<run>/:

  G    grouped, age >= 60, repeat 0, folds 0-4          train.py
  L    leaked, age >= 60, repeat 0, folds 0-4           train.py
  M    leaked_matched, age >= 60, repeat 0, folds 0-4   train.py, images per epoch
       capped at the matching Paper 1 grouped run's (as src/launch.py --stage matched)
  P    planted artefact 0.90 / 0.05, --select marked    paper4_train.py
  Pp   planted artefact 0.70 / 0.30, --select clean     paper4_train.py
  GF   grouped, full cohort, repeat 0, folds 0-4        train.py
  A    age regressor, full cohort ND, repeat 0          paper4_train.py
  G'   grouped, age >= 60: repeats 1-4, folds 0-4 (Gr), and repeat 0 fold 0 with
       seeds 20261212-20261215 (Gs)                     train.py

Order: fold 0 of every condition and architecture, then folds 1-4, then the
four new seeds, then repeats 1-4. A run is done when metrics.json and
model.pt exist; done runs are skipped, so the queue can be stopped and
restarted. A failed run is logged and the queue goes on.

Usage: python src/paper4_launch.py [--gpu 0] [--dry-run]
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "runs" / "paper4" / "main"
MODELS = ["resnet18", "efficientnet_b0", "densenet121", "vit_b_16"]
NEW_SEEDS = [20261212, 20261213, 20261214, 20261215]


def jobs():
    lr = json.loads((ROOT / "reports" / "lr_choice.json").read_text())
    py = sys.executable

    def train(code, m, cohort, protocol, r, f, extra=(), run=None):
        out = MAIN / code / m / (run or f"r{r}_f{f}")
        cmd = [py, "src/train.py", "--model", m, "--protocol", protocol, "--cohort", cohort,
               "--repeat", str(r), "--fold", str(f), "--lr", str(lr[cohort][m]), "--save-weights",
               "--out", str(out), *extra]
        return out, cmd

    def p4(code, m, f, extra):
        out = MAIN / code / m / f"r0_f{f}"
        cond = "age" if code == "A" else "artefact"
        return out, [py, "src/paper4_train.py", "--condition", cond, "--model", m, "--repeat", "0",
                     "--fold", str(f), "--out", str(out.relative_to(ROOT)), *extra]

    def r0(f):
        out = []
        for m in MODELS:
            cap = json.loads((ROOT / "runs" / "grouped" / "age60" / m / f"r0_f{f}" / "config.json").read_text())
            cap = cap["n_train_subjects"] * cap["per_subject"]
            out += [train("G", m, "age60", "grouped", 0, f),
                    train("L", m, "age60", "leaked", 0, f),
                    train("M", m, "age60", "leaked_matched", 0, f, ["--leaked-epoch-images", str(cap)]),
                    p4("P", m, f, ["--p-case", "0.90", "--p-control", "0.05", "--select", "marked"]),
                    p4("Pp", m, f, ["--p-case", "0.70", "--p-control", "0.30", "--select", "clean"]),
                    train("GF", m, "full", "grouped", 0, f),
                    p4("A", m, f, [])]
        return out

    js = r0(0)
    for f in range(1, 5):
        js += r0(f)
    for s in NEW_SEEDS:
        js += [train("Gs", m, "age60", "grouped", 0, 0, ["--seed", str(s)], run=f"s{s}_r0_f0") for m in MODELS]
    for r in range(1, 5):
        for f in range(5):
            js += [train("Gr", m, "age60", "grouped", r, f) for m in MODELS]
    return js


def done(out):
    return (out / "metrics.json").exists() and (out / "model.pt").exists()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    js = jobs()
    todo = [(o, c) for o, c in js if not done(o)]
    print(f"{len(js)} jobs, {len(js) - len(todo)} done, {len(todo)} to run", flush=True)
    if args.dry_run:
        for o, c in todo[:10]:
            print(o.relative_to(ROOT), " ".join(c[1:]))
        return
    MAIN.mkdir(parents=True, exist_ok=True)
    fails = 0
    for i, (out, cmd) in enumerate(todo, 1):
        out.mkdir(parents=True, exist_ok=True)
        name = str(out.relative_to(MAIN))
        print(f"{datetime.now().isoformat(timespec='seconds')} START {i}/{len(todo)} {name}", flush=True)
        t0 = time.time()
        with (out / "stdout.log").open("w") as log:
            rc = subprocess.call(cmd + ["--gpu", str(args.gpu)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        ok = rc == 0 and done(out)
        fails += not ok
        print(f"{datetime.now().isoformat(timespec='seconds')} {'DONE' if ok else 'FAIL rc=' + str(rc)} "
              f"{name} {time.time() - t0:.0f}s", flush=True)
    print(f"{datetime.now().isoformat(timespec='seconds')} ALL DONE, {fails} failed", flush=True)


if __name__ == "__main__":
    main()
