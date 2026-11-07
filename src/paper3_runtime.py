"""Compute cost of the Paper 3 runs, read from the run records (no estimates).

Sources:
  data/features/<encoder>.json             "seconds" of feature extraction (one GPU)
  runs/paper3/pipeline.log, posthoc.log    stage start stamps "[YYYY-mm-dd HH:MM:SS] k/n ..."
  runs/paper3/llavamed_shard<i>.log        "shard i done in Ns" (dementia question)
  runs/paper3/llavamed_age_shard<i>.log    "age shard i done in Ns" (post hoc A1)

Stages without a record (P and P+B probes, CLIP and BiomedCLIP zero-shot) are
listed as not logged. The LLaVA-Med dementia shard times are those of the
final pass, which scored every slice; an earlier, interrupted attempt is not counted.

Writes reports/paper3/runtime.csv and runtime.md.
Usage: python src/paper3_runtime.py
"""
import json
import re
from datetime import datetime

import pandas as pd

from subjects import ROOT

RUNS = ROOT / "runs" / "paper3"
REP = ROOT / "reports" / "paper3"
FEAT = ROOT / "data" / "features"
STAMP = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] (.*)$")


def stages(log):
    """Wall time between consecutive stage stamps; a repeated stamp (resume) keeps the first start."""
    marks = []
    for line in (RUNS / log).read_text().splitlines():
        m = STAMP.match(line)
        if m:
            t, name = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"), m.group(2)
            if marks and marks[-1][1] == name:
                marks[-1] = (marks[-1][0], name, True)
                continue
            marks.append((t, name, False))
    out = []
    for (t0, name, resumed), (t1, _, _) in zip(marks, marks[1:]):
        out.append({"source": log, "stage": name, "start": t0, "hours": (t1 - t0).total_seconds() / 3600,
                    "resumed": resumed})
    return out


def shard_seconds(pattern, rx):
    vals = []
    for f in sorted(RUNS.glob(pattern)):
        m = re.search(rx, f.read_text())
        if m:
            vals.append(float(m.group(1)))
    return vals


def main():
    rows = []
    for f in sorted(FEAT.glob("*.json")):
        d = json.loads(f.read_text())
        if d.get("seconds") is not None:
            rows.append({"kind": "features", "item": d["encoder"], "seconds": d["seconds"], "gpus": 1})
    dem = shard_seconds("llavamed_shard[0-9].log", r"shard \d+ done in (\d+)s")
    age = shard_seconds("llavamed_age_shard[0-9].log", r"age shard \d+ done in (\d+)s")
    rows.append({"kind": "llavamed", "item": "dementia", "seconds": max(dem), "gpus": len(dem),
                 "gpu_seconds": sum(dem)})
    rows.append({"kind": "llavamed", "item": "age control (A1)", "seconds": max(age), "gpus": len(age),
                 "gpu_seconds": sum(age)})
    st = pd.DataFrame(stages("pipeline.log") + stages("posthoc.log"))
    df = pd.DataFrame(rows)
    REP.mkdir(parents=True, exist_ok=True)
    df.to_csv(REP / "runtime.csv", index=False, float_format="%.1f", lineterminator="\n")
    st.to_csv(REP / "runtime_stages.csv", index=False, float_format="%.3f", lineterminator="\n")

    feat = df[df.kind == "features"]
    lines = ["# Paper 3: compute cost (from run records; nothing estimated)", "",
             "## Feature extraction (one GPU, every slice once, frozen weights)", "",
             "| encoder | seconds |", "|---|---|"]
    lines += [f"| {r.item} | {r.seconds:.1f} |" for r in feat.itertuples()]
    lines += [f"| total | {feat.seconds.sum():.1f} |", "",
              "## LLaVA-Med (one shard per GPU)", "",
              "| question | GPUs | wall (h, slowest shard) | GPU-hours |", "|---|---|---|---|"]
    lines += [f"| {r.item} | {r.gpus} | {r.seconds / 3600:.2f} | {r.gpu_seconds / 3600:.2f} |"
              for r in df[df.kind == "llavamed"].itertuples()]
    lines += ["", "Dementia: the final pass scored every slice (from chunk 0); an earlier, interrupted "
                  "attempt is not counted.", "",
              "## Stage wall-clock time (between log stamps)", "",
              "| log | stage | start | hours | resumed |", "|---|---|---|---|---|"]
    lines += [f"| {r.source} | {r.stage} | {r.start:%Y-%m-%d %H:%M} | {r.hours:.2f} | {'yes' if r.resumed else ''} |"
              for r in st.itertuples()]
    lines += ["", "Not logged: P and P+B probes, CLIP and BiomedCLIP zero-shot (no timing records)."]
    (REP / "runtime.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
