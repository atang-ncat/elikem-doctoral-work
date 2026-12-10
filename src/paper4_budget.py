"""Paper 4 feasibility: GPU-hours and disk for retraining with weights saved.

Estimates come from Paper 1's measured job wall times
(reports/models/runtime.csv, 400 main runs) and the sizes of the saved
weights in runs/attribution/. Conditions Paper 1 did not run are costed with
a stated proxy (the column `basis`). Nothing is trained here.

Usage: python src/paper4_budget.py
Writes reports/paper4/budget.csv and reports/paper4/budget.md
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "paper4"
MODELS = ["densenet121", "efficientnet_b0", "resnet18", "vit_b_16"]
EXTRA_SEEDS = 4  # retrains of repeat 0, fold 0 with new seeds (stability)


def main():
    rt = pd.read_csv(ROOT / "reports" / "models" / "runtime.csv")
    rt["repeat"] = rt["run"].str.extract(r"r(\d)").astype(int)
    hours = lambda d: d["seconds"].sum() / 3600
    med = rt.groupby(["protocol", "cohort", "model"])["seconds"].median() / 3600

    # measured matched-control runs (Paper 1 ran them for two models, age60)
    matched = {}
    for m in MODELS:
        fs = list((ROOT / "runs" / "leaked_matched" / "age60" / m).glob("r0_f*/metrics.json"))
        if fs:
            matched[m] = sum(json.loads(f.read_text())["train_seconds"] for f in fs) / 3600

    size_mb = {m: sum(f.stat().st_size for f in (ROOT / "runs" / "attribution" / "grouped" / m).glob("model.pt")) / 1e6
               for m in MODELS}

    rows = []

    def add(tier, condition, model, runs, gpu_h, basis):
        rows.append({"tier": tier, "condition": condition, "model": model, "runs": runs,
                     "gpu_hours": gpu_h, "disk_gb": runs * size_mb[model] / 1e3, "basis": basis})

    for m in MODELS:
        r0 = lambda p, c: rt[(rt.protocol == p) & (rt.cohort == c) & (rt.model == m) & (rt.repeat == 0)]
        add("core", "grouped age60 r0", m, 5, hours(r0("grouped", "age60")), "measured (Paper 1)")
        add("core", "leaked age60 r0", m, 5, hours(r0("leaked", "age60")), "measured (Paper 1)")
        if m in matched:
            add("core", "leaked_matched age60 r0", m, 5, matched[m], "measured (Paper 1 matched runs)")
        else:
            add("core", "leaked_matched age60 r0", m, 5, hours(r0("grouped", "age60")),
                "proxy: grouped age60 (same number of updates)")
        add("core", "grouped full r0", m, 5, hours(r0("grouped", "full")), "measured (Paper 1)")
        add("core", "age-only model (ND, full) r0", m, 5, hours(r0("grouped", "full")),
            "proxy: grouped full (upper bound; fewer subjects)")
        add("core", "planted artefact, full (0.90/0.05), grouped age60 r0", m, 5, hours(r0("grouped", "age60")),
            "proxy: grouped age60")
        add("core", "planted artefact, partial (0.70/0.30), grouped age60 r0", m, 5,
            hours(r0("grouped", "age60")), "proxy: grouped age60")
        rep = rt[(rt.protocol == "grouped") & (rt.cohort == "age60") & (rt.model == m) & (rt.repeat > 0)]
        add("core", "grouped age60 r1-r4 (retrain stability)", m, len(rep), hours(rep), "measured (Paper 1)")
        add("core", f"grouped age60 r0 f0, {EXTRA_SEEDS} new seeds", m, EXTRA_SEEDS,
            EXTRA_SEEDS * med[("grouped", "age60", m)], "proxy: median grouped age60 run")
        add("secondary", "leaked full r0", m, 5, hours(r0("leaked", "full")), "measured (Paper 1)")
        add("secondary", "leaked_matched full r0", m, 5, hours(r0("grouped", "full")),
            "proxy: grouped full (same number of updates)")

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "budget.csv", index=False, float_format="%.3f")

    by_cond = df.groupby(["tier", "condition"], sort=False)[["runs", "gpu_hours", "disk_gb"]].sum()
    by_tier = df.groupby("tier", sort=False)[["runs", "gpu_hours", "disk_gb"]].sum()
    vit = df[df.model == "vit_b_16"].groupby("tier", sort=False)["gpu_hours"].sum()
    with (OUT / "budget.md").open("w") as f:
        f.write("# Paper 4 training budget (src/paper4_budget.py)\n\n")
        f.write("Job wall time from reports/models/runtime.csv (Paper 1, one run per GPU); "
                "weights size from runs/attribution/. With one job at a time, GPU-hours "
                "equal wall-clock hours.\n\n")
        f.write("## By condition (4 architectures)\n\n| tier | condition | runs | GPU-h | disk GB |\n|---|---|---|---|---|\n")
        for (t, c), r in by_cond.iterrows():
            f.write(f"| {t} | {c} | {int(r.runs)} | {r.gpu_hours:.1f} | {r.disk_gb:.1f} |\n")
        f.write("\n## By tier\n\n| tier | runs | GPU-h | of which ViT-B/16 | disk GB |\n|---|---|---|---|---|\n")
        for t, r in by_tier.iterrows():
            f.write(f"| {t} | {int(r.runs)} | {r.gpu_hours:.1f} | {vit[t]:.1f} | {r.disk_gb:.1f} |\n")
        f.write(f"\nPaper 1 main runs for comparison: {len(rt)} runs, {hours(rt):.1f} GPU-h.\n")
        f.write("\nWeights per run (MB): " + ", ".join(f"{m} {size_mb[m]:.0f}" for m in MODELS) + "\n")
    print((OUT / "budget.md").read_text())


if __name__ == "__main__":
    main()
