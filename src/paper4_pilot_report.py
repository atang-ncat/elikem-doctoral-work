"""Paper 4 pilot summary from src/paper4_explain.py outputs (pilot only; used to
set parameters before the tag prereg-paper4, not as results).

Usage: python src/paper4_pilot_report.py
Writes reports/paper4/pilot/summary.md
"""

import numpy as np
import pandas as pd

from subjects import ROOT

P = ROOT / "reports" / "paper4" / "pilot"
NAMES = {"resnet18": "ResNet18", "densenet121": "DenseNet121", "efficientnet_b0": "EfficientNet-B0",
         "vit_b_16": "ViT-B/16"}
N_BOOT, SEED = 2000, 20261209
# Core-study images per audit unit, for the cost projection (analysis_plan.md, sections 2-3):
# model-explanations per audit image and architecture: G, L, M, P clean, P marked, G marked,
# 4 G' repeats, GF, A, random weights = 13; fold-0 images get 4 more (G' seeds).
EXPL_PER_IMAGE, EXTRA_FOLD0 = 13, 4


def table(df, cols):
    t = df[cols].copy()
    out = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in t.iterrows():
        out += "| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |\n"
    return out


def boot(d):
    rng = np.random.default_rng(SEED)
    b = [rng.choice(d, len(d)).mean() for _ in range(N_BOOT)]
    return d.mean(), *np.percentile(b, [2.5, 97.5])


def main():
    m = pd.read_csv(P / "measures.csv")
    st = pd.read_csv(P / "stability.csv")
    fa = pd.read_csv(P / "faithfulness.csv")
    bg = pd.read_csv(P / "background_ablation.csv")
    ti = pd.read_csv(P / "timing.csv")
    ck = pd.read_csv(P / "checks.csv")
    img = pd.read_csv(P / "images.csv")
    L = [f"# Paper 4 pilot (src/paper4_pilot_report.py)", "",
         f"PILOT. 8 models of runs/attribution/ (repeat 0, fold 0, age >= 60, grouped and leaked) and the "
         f"same architectures at random weights. Audit set: {len(img)} images, {img['subject'].nunique()} "
         f"subjects. Numbers here set parameters only.", ""]

    # ---- checks
    L += ["## Implementation checks", "", table(ck.assign(model=ck["model"].map(NAMES)), ["model", "kind", "check", "value"]),
          "LRP conservation = summed input relevance / target logit (1 = conserved). Rollout check: "
          "largest logit difference between the model and the re-implemented attention.", ""]

    # ---- timing and projection
    t = ti[~ti["method"].str.startswith("faithfulness")]
    tt = t[t["kind"] != "random"].groupby(["model", "method"])["ms_per_image"].mean().unstack()
    L += ["## Time per image (ms, trained models, one RTX 6000 Ada)", "",
          "| model | " + " | ".join(tt.columns) + " | all methods |", "|---|" + "---|" * (len(tt.columns) + 1)]
    for mod, r in tt.iterrows():
        L.append(f"| {NAMES[mod]} | " + " | ".join("" if np.isnan(v) else f"{v:.1f}" for v in r)
                 + f" | {np.nansum(r.values):.1f} |")
    f_ms = ti[ti["method"].str.startswith("faithfulness")].groupby("model")["ms_per_image"].mean()
    per_fold = len(img)
    n_audit = 5 * per_fold
    proj = []
    for mod in tt.index:
        expl = n_audit * EXPL_PER_IMAGE + per_fold * EXTRA_FOLD0
        sec = expl * np.nansum(tt.loc[mod].values) / 1000
        sec_f = 0.25 * n_audit * 6 * f_ms[mod] / 1000  # faithfulness on a quarter, 6 trained conditions
        proj.append((mod, expl, sec / 3600, sec_f / 3600))
    L += ["", f"Faithfulness (deletion + insertion, all methods and the random order), ms per image: "
          + ", ".join(f"{NAMES[k]} {v:.0f}" for k, v in f_ms.items()) + ".", "",
          f"Projection for the core study: about {per_fold} audit images per fold (this fold), 5 folds; "
          f"{EXPL_PER_IMAGE} model-explanations per image and architecture, plus {EXTRA_FOLD0} on fold 0; "
          "faithfulness on a quarter of the images for 6 trained conditions. The full-cohort set (GF, A) adds "
          "images not counted here.", "",
          "| model | explanations | GPU-h maps | GPU-h faithfulness |", "|---|---|---|---|"]
    for mod, e, h, hf in proj:
        L.append(f"| {NAMES[mod]} | {e} | {h:.2f} | {hf:.2f} |")
    L.append(f"| total | | {sum(p[2] for p in proj):.2f} | {sum(p[3] for p in proj):.2f} |")
    L.append("")

    # ---- sanity: trained vs random
    s = st[st["pair"].isin(["grouped-random", "leaked-random"])]
    s = s.groupby(["model", "method", "pair"])["spearman"].median().unstack()
    L += ["## Sanity check: maps of trained vs random-weight networks", "",
          "Median per-image Spearman correlation (maps pooled to 56 x 56). High = the map reflects the "
          "architecture more than what was learned.", "",
          "| model | method | grouped vs random | leaked vs random |", "|---|---|---|---|"]
    for (mod, meth), r in s.iterrows():
        L.append(f"| {NAMES[mod]} | {meth} | {r['grouped-random']:.2f} | {r['leaked-random']:.2f} |")
    L.append("")

    # ---- location
    m["hipp_vent_enrich"] = m[["hippocampus_enrich", "lateral_ventricles_enrich"]].mean(axis=1)
    loc = m.groupby(["model", "method", "kind"])[["background_share", "rim_share", "brain_share",
                                                  "hipp_vent_enrich", "occipital_enrich"]].mean().reset_index()
    area = m.groupby("model")[["rim_area", "brain_area"]].mean()
    L += ["## Location (means over images)", "",
          "Area reference (what a uniform map gives): rim "
          + ", ".join(f"{NAMES[k]} {v:.3f}" for k, v in area["rim_area"].items())
          + "; brain " + f"{area['brain_area'].mean():.3f} of the head. Enrichment 1 = the region's share of "
          "brain area.", "",
          table(loc.assign(model=loc["model"].map(NAMES)),
                ["model", "method", "kind", "background_share", "rim_share", "brain_share",
                 "hipp_vent_enrich", "occipital_enrich"])]

    # ---- leaked minus grouped, readable measures (H1b scale)
    rows = []
    tr = m[m["kind"] != "random"]
    for (mod, meth), d in tr.groupby(["model", "method"]):
        per = d.groupby(["subject", "kind"])[["rim_share", "brain_share", "background_share"]].mean().unstack()
        for col in ["rim_share", "brain_share", "background_share"]:
            diff, lo, hi = boot((per[(col, "leaked")] - per[(col, "grouped")]).to_numpy())
            rows.append({"model": NAMES[mod], "method": meth, "measure": col, "leaked - grouped": diff,
                         "ci_lo": lo, "ci_hi": hi})
    L += ["## Leaked minus grouped, readable measures (one model each; no retraining null yet)", "",
          "Paired bootstrap over subjects. These show the size of differences between one leaked and one "
          "grouped model; they cannot separate leakage from retraining noise, which needs G' models.", "",
          table(pd.DataFrame(rows), ["model", "method", "measure", "leaked - grouped", "ci_lo", "ci_hi"])]

    # ---- stability grouped vs leaked
    sg = st[st["pair"] == "grouped-leaked"].groupby(["model", "method"])[["spearman", "top10_iou"]].median().reset_index()
    L += ["## Agreement between the grouped and leaked maps of the same image (median)", "",
          table(sg.assign(model=sg["model"].map(NAMES)), ["model", "method", "spearman", "top10_iou"])]

    # ---- faithfulness
    ff = fa.groupby(["model", "method", "kind"])[["deletion_faithfulness", "insertion_faithfulness"]].mean().reset_index()
    L += ["## Faithfulness (subset; > 0 = better than a random pixel order)", "",
          table(ff.assign(model=ff["model"].map(NAMES)),
                ["model", "method", "kind", "deletion_faithfulness", "insertion_faithfulness"])]

    # ---- background ablation
    bg["drop"] = bg["p_target"] - bg["p_target_ablated"]
    bb = bg.groupby(["model", "kind"]).agg(p_drop=("drop", "mean"), flip_rate=("flip", "mean")).reset_index()
    L += ["## Background ablation (scalp, skull, eyes set to the background value)", "",
          table(bb.assign(model=bb["model"].map(NAMES)), ["model", "kind", "p_drop", "flip_rate"])]

    (P / "summary.md").write_text("\n".join(L) + "\n")
    print((P / "summary.md").read_text())


if __name__ == "__main__":
    main()
