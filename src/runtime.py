"""Compute cost of the Paper 1 training runs, for the computing-environment
subsection of the paper. Reads only what the runs already wrote:

  runs/{protocol}/{cohort}/{model}/r*_f*/metrics.json   train_seconds, epochs_run
  runs/main_launch*.log, runs/grid_launch.log           wall-clock seconds per job
                                                        (start-up, training and
                                                        test-set scoring)

Usage: python src/runtime.py -> reports/models/runtime.csv and runtime.md
"""

import json
import re

import pandas as pd

from aggregate import REPORTS, RUNS

MODELS = ["resnet18", "densenet121", "efficientnet_b0", "vit_b_16"]
NAMES = {"resnet18": "ResNet18", "densenet121": "DenseNet121",
         "efficientnet_b0": "EfficientNet-B0", "vit_b_16": "ViT-B/16"}
JOB = re.compile(r"rc=(\d+)\s+(\d+)s\s+(\S+)")


def launch_jobs(names):
    rows = []
    for name in names:
        for line in open(RUNS / name):
            m = JOB.search(line)
            if m:
                rows.append({"log": name, "rc": int(m[1]), "seconds": int(m[2]), "job": m[3]})
    return pd.DataFrame(rows)


def main():
    rows = []
    for f in sorted(RUNS.glob("*/*/*/r*_f*/metrics.json")):
        protocol, cohort, model = f.parts[-5:-2]
        if protocol not in ("grouped", "leaked"):
            continue
        m = json.loads(f.read_text())
        rows.append({"protocol": protocol, "cohort": cohort, "model": model,
                     "run": f.parent.name, "train_seconds": m["train_seconds"],
                     "epochs_run": m["epochs_run"]})
    runs = pd.DataFrame(rows)
    main_jobs = launch_jobs(["main_launch.before_crash.log", "main_launch.log"])
    grid_jobs = launch_jobs(["grid_launch.log"])
    main_jobs = main_jobs[main_jobs.rc == 0].drop_duplicates("job", keep="last")
    wall = main_jobs.assign(
        protocol=main_jobs.job.str.split("/").str[0],
        cohort=main_jobs.job.str.split("/").str[1],
        model=main_jobs.job.str.split("/").str[2],
        run=main_jobs.job.str.split("/").str[3])[["protocol", "cohort", "model", "run", "seconds"]]
    runs = runs.merge(wall, on=["protocol", "cohort", "model", "run"], how="left")
    out = REPORTS / "models"
    runs.to_csv(out / "runtime.csv", index=False)

    lines = ["# Paper 1 compute cost (src/runtime.py)", "",
             f"Main runs with metrics.json: {len(runs)}; with a launch-log wall time: "
             f"{runs.seconds.notna().sum()}.",
             f"Main runs, total job wall-clock: {runs.seconds.sum() / 3600:.1f} GPU-hours "
             f"(one run per GPU).",
             f"Learning-rate grid: {len(grid_jobs)} runs, {grid_jobs.seconds.sum() / 3600:.1f} GPU-hours.",
             f"Main + grid: {(runs.seconds.sum() + grid_jobs.seconds.sum()) / 3600:.1f} GPU-hours.",
             "", "## Per run, median (min-max), by model and protocol", "",
             "| model | protocol | train min | job wall min | epochs |", "|---|---|---|---|---|"]
    for model in MODELS:
        for protocol in ["grouped", "leaked"]:
            d = runs[(runs.model == model) & (runs.protocol == protocol)]
            t, w, e = d.train_seconds / 60, d.seconds / 60, d.epochs_run
            lines.append(f"| {NAMES[model]} | {protocol} | {t.median():.1f} ({t.min():.1f}-{t.max():.1f}) "
                         f"| {w.median():.1f} ({w.min():.1f}-{w.max():.1f}) "
                         f"| {e.median():.0f} ({e.min()}-{e.max()}) |")
    (out / "runtime.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
