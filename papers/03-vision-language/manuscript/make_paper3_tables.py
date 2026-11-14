"""Paper 3 manuscript numbers, tables and figure data, generated from reports/paper3/.

Writes, next to this file:
  numbers_paper3.tex   \\newcommand macros for every number quoted in the text
  tab_*.tex            table bodies (rows only; the table environment is in main.tex)
  data/*.dat           pgfplots data for the figures

Inputs (all produced by src/paper3_eval.py, src/mechanism.py, src/paper3_posthoc.py):
  reports/paper3/vs_baseline.csv, vs_finetuned.csv, m1.csv, m2.csv,
  q4_missrate_*.csv, q4_kappa_*.csv, posthoc_*.csv
plus the per-fold slice accuracies in runs/paper3/{S,L,R}/<cohort>/<enc>/info.json
and the LLaVA-Med letter mass in runs/paper3/{ZL,ZA/llavamed}/parts/*.npz.

Do not edit the generated files by hand; rerun:  python make_paper3_tables.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REP = ROOT / "reports" / "paper3"
RUNS = ROOT / "runs" / "paper3"
DATA = HERE / "data"

ENC5 = ["resnet18", "vit_b_16", "clip", "biomedclip", "dinov2"]
ENC = {"resnet18": "Resnet", "vit_b_16": "Vit", "clip": "Clip", "biomedclip": "Biomed",
       "dinov2": "Dino", "pixels_56": "Pixels", "llavamed": "Llava"}
ENC_TEX = {"resnet18": "ResNet18", "vit_b_16": "ViT-B/16", "clip": "CLIP", "biomedclip": "BiomedCLIP",
           "dinov2": "DINOv2", "pixels_56": "Raw pixels", "llavamed": "LLaVA-Med"}
FT = ["densenet121", "efficientnet_b0", "resnet18", "vit_b_16"]
FT_M = {"densenet121": "Dense", "efficientnet_b0": "Eff", "resnet18": "Resnet", "vit_b_16": "Vit"}
FT_TEX = {"densenet121": "DenseNet121", "efficientnet_b0": "EfficientNet-B0", "resnet18": "ResNet18",
          "vit_b_16": "ViT-B/16"}
COH = {"age60": "Old", "full": "Full"}
COND = {"P": "P", "PB": "PB", "S": "S", "L": "L", "R": "R", "Z": "Z", "ZL": "Z"}
MET = {("binary", "auc"): "Auc", ("binary", "balanced_acc"): "BinBa",
       ("3class", "balanced_acc"): "Ba", ("3class", "recall_VMD"): "Vmd"}

macros = {}


def num(v, d=3):
    """Number for text: unicode minus avoided, LaTeX minus in math."""
    s = f"{v:.{d}f}"
    return s.replace("-", "$-$")


def snum(v, d=3):
    s = f"{v:+.{d}f}"
    return s.replace("-", "$-$")


def ci(lo, hi, d=3, signed=False):
    f = snum if signed else num
    return f"[{f(lo, d)}, {f(hi, d)}]"


def rng(vals, d=3, signed=False):
    lo, hi = min(vals), max(vals)
    f = snum if signed else num
    if f"{lo:.{d}f}" == f"{hi:.{d}f}":
        return f(lo, d)
    return f"{f(lo, d)} to {f(hi, d)}" if signed or lo < 0 else f"{num(lo, d)}--{num(hi, d)}"


def shown(v, d=3):
    """The value as printed in a table (format rounding, not pandas' half-to-even)."""
    return float(f"{v:.{d}f}")


def m(name, text):
    assert name.isalpha(), name
    assert name not in macros, f"duplicate macro {name}"
    macros[name] = text


# ------------------------------------------------------------------ main conditions
vb = pd.read_csv(REP / "vs_baseline.csv")
vf = pd.read_csv(REP / "vs_finetuned.csv")

for r in vb.itertuples():
    key = (r.task, r.metric)
    if key not in MET or r.encoder not in ENC:
        continue
    base = f"v{COH[r.cohort]}{COND[r.cond]}{ENC[r.encoder]}{MET[key]}"
    m(base, num(r.value))
    m(base + "CI", ci(r.ci_lo, r.ci_hi))
    m(base + "D", snum(r.diff))
    m(base + "DCI", ci(r.diff_lo, r.diff_hi, signed=True))

# baseline values (the 'other' column, identical across rows)
for (coh, task, met), g in vb.groupby(["cohort", "task", "metric"]):
    if (task, met) in MET:
        assert g["other"].nunique() == 1
        m(f"v{COH[coh]}Base{MET[(task, met)]}", num(g["other"].iloc[0]))

# ranges over the five encoders
for (coh, cond, task, met), g in vb[vb.encoder.isin(ENC5)].groupby(["cohort", "cond", "task", "metric"]):
    if (task, met) not in MET or cond not in ("P", "PB", "S", "L", "R"):
        continue
    base = f"r{COH[coh]}{cond}{MET[(task, met)]}"
    m(base, rng(g["value"]))
    m(base + "D", rng(g["diff"], signed=True))
    m(base + "Lo", rng(g["diff_lo"], signed=True))   # range of lower CI bounds
    m(base + "Hi", rng(g["diff_hi"], signed=True))

# fine-tuned values and Q2 differences
for r in vf.itertuples():
    key = (r.task, r.metric)
    if key not in MET:
        continue
    base = f"q{COH[r.cohort]}{ENC[r.encoder]}{FT_M[r.finetuned]}{MET[key]}"
    m(base, snum(r.diff))
    m(base + "CI", ci(r.diff_lo, r.diff_hi, signed=True))
for (coh, ft, task, met), g in vf.groupby(["cohort", "finetuned", "task", "metric"]):
    if (task, met) in MET:
        assert g["other"].nunique() == 1
        m(f"f{COH[coh]}{FT_M[ft]}{MET[(task, met)]}", num(g["other"].iloc[0]))
for (coh, task, met), g in vf.groupby(["cohort", "task", "metric"]):
    if (task, met) in MET:
        ftv = g.drop_duplicates("finetuned")["other"]
        m(f"f{COH[coh]}{MET[(task, met)]}", rng(ftv))
        g5 = g[g.encoder.isin(ENC5)]
        m(f"q{COH[coh]}{MET[(task, met)]}", rng(g5["diff"], signed=True))
        # how many probe x fine-tuned pairs have an interval above / below zero
        m(f"q{COH[coh]}{MET[(task, met)]}Above", str(int((g5["diff_lo"] > 0).sum())))
        m(f"q{COH[coh]}{MET[(task, met)]}Below", str(int((g5["diff_hi"] < 0).sum())))
        for enc, ge in g5.groupby("encoder"):
            m(f"q{COH[coh]}{ENC[enc]}{MET[(task, met)]}", rng(ge["diff"], signed=True))
            m(f"q{COH[coh]}{ENC[enc]}{MET[(task, met)]}Above", str(int((ge["diff_lo"] > 0).sum())))

# hypothesis checks, computed (not typed)
old = vb[vb.cohort == "age60"]
p_auc = old[(old.cond == "P") & old.encoder.isin(ENC5) & (old.metric == "auc")]
pb_auc = old[(old.cond == "PB") & old.encoder.isin(ENC5) & (old.metric == "auc")]
p_vmd = old[(old.cond == "P") & old.encoder.isin(ENC5) & (old.metric == "recall_VMD")]
m("hTwoAbove", str(int((p_auc.diff_lo > 0).sum())))
m("hTwoBelow", str(int((p_auc.diff_hi < 0).sum())))
m("hThreeAbove", str(int((pb_auc.diff_lo > 0).sum())))
m("hThreeBelow", str(int((pb_auc.diff_hi < 0).sum())))
m("hFourOver", str(int((p_vmd.value >= 0.5).sum())))
m("hFourMax", num(p_vmd.value.max()))

# ------------------------------------------------------------------ post hoc A5 (macro AUC), A2
a5 = pd.read_csv(REP / "posthoc_a5_a2.csv")
for r in a5[a5.kind == "value"].itertuples():
    name = "Base" if r.model == "baseline" else "Ft" + FT_M[r.model.split()[1]]
    m(f"a{COH[r.cohort]}{name}Mauc", num(r.value))
    m(f"a{COH[r.cohort]}{name}MaucCI", ci(r.lo, r.hi))
for r in a5[a5.kind == "vs_baseline"].itertuples():
    cond, enc = r.model.split()
    base = f"a{COH[r.cohort]}{cond}{ENC[enc]}Mauc"
    m(base, num(r.value))
    m(base + "CI", ci(r.lo, r.hi))
    m(base + "D", snum(r.diff))
    m(base + "DCI", ci(r.diff_lo, r.diff_hi, signed=True))
for coh in COH:
    s = a5[(a5.cohort == coh) & (a5.kind == "vs_baseline")]
    for cond in ["P", "PB"]:
        g = s[s.model.isin([f"{cond} {e}" for e in ENC5])]
        m(f"a{COH[coh]}{cond}Mauc", rng(g["value"]))
        m(f"a{COH[coh]}{cond}MaucD", rng(g["diff"], signed=True))
        m(f"a{COH[coh]}{cond}MaucAbove", str(int((g.diff_lo > 0).sum())))
    ftv = a5[(a5.cohort == coh) & (a5.kind == "value") & a5.model.str.startswith("ft")]
    m(f"a{COH[coh]}FtMauc", rng(ftv["value"]))
    q = a5[(a5.cohort == coh) & (a5.kind == "vs_finetuned") & a5.model.isin([f"P {e}" for e in ENC5])]
    m(f"a{COH[coh]}QMauc", rng(q["diff"], signed=True))
    m(f"a{COH[coh]}QMaucAbove", str(int((q.diff_lo > 0).sum())))
    m(f"a{COH[coh]}QMaucBelow", str(int((q.diff_hi < 0).sum())))
    for enc in ENC5 + ["pixels_56"]:
        qe = q[q.model == f"P {enc}"] if enc != "pixels_56" else \
            a5[(a5.cohort == coh) & (a5.kind == "vs_finetuned") & (a5.model == "P pixels_56")]
        m(f"a{COH[coh]}Q{ENC[enc]}Mauc", rng(qe["diff"], signed=True))
        m(f"a{COH[coh]}Q{ENC[enc]}MaucAbove", str(int((qe.diff_lo > 0).sum())))

a2 = a5[a5.kind == "a2"].copy()
a2[["second", "metric"]] = a2["other"].str.split("|", expand=True)
for r in a2.itertuples():
    first, enc = r.model.split()
    second = r.second.split()[0]
    met = "Auc" if r.metric == "binary auc" else "Ba"
    base = f"x{COH[r.cohort]}{first}{second}{ENC[enc]}{met}"
    m(base, snum(r.diff))
    m(base + "CI", ci(r.diff_lo, r.diff_hi, signed=True))
for (coh, met), g in a2.groupby(["cohort", "metric"]):
    mm = "Auc" if met == "binary auc" else "Ba"
    for pair in ["R S", "L R"]:
        a, b = pair.split()
        gg = g[g.model.str.startswith(a + " ") & g.second.str.startswith(b + " ")]
        m(f"x{COH[coh]}{a}{b}{mm}", rng(gg["diff"], signed=True))
        m(f"x{COH[coh]}{a}{b}{mm}Above", str(int((gg.diff_lo > 0).sum())))
    # share of the S-to-L gap already reached by R
    rs = g[g.model.str.startswith("R ") & g.second.str.startswith("S ")]
    rs = rs.set_index(rs.model.str.split().str[1])
    lr = g[g.model.str.startswith("L ") & g.second.str.startswith("R ")]
    lr = lr.set_index(lr.model.str.split().str[1])
    share = rs["diff"] / (rs["diff"] + lr["diff"].reindex(rs.index))
    m(f"x{COH[coh]}Share{mm}", f"{100 * share.min():.0f}--{100 * share.max():.0f}")
    # whole leakage effect L - S per encoder, from the rounded values shown in the ladder table
    sv = rs["other_value"].map(shown)
    lv = lr["value"].reindex(rs.index).map(shown)
    m(f"x{COH[coh]}LS{mm}", rng(lv - sv, signed=True))

# spread of the P probe AUC across the five encoders (Discussion), from the rounded values shown
for coh in COH:
    g = vb[(vb.cohort == coh) & (vb.cond == "P") & vb.encoder.isin(ENC5) &
           (vb.task == "binary") & (vb.metric == "auc")]
    vals = g["value"].map(shown)
    m(f"r{COH[coh]}PAucSpread", f"{vals.max() - vals.min():.2f}")


# slice accuracy per condition (mean over folds), from the run records
def slice_acc(cond, coh, enc):
    f = RUNS / cond / coh / enc / "info.json"
    return float(np.mean([x["slice_acc"] for x in json.loads(f.read_text())["folds"]]))


sacc = {(c, coh, e): slice_acc(c, coh, e) for c in ["S", "R", "L"] for coh in COH for e in ENC5}
for (c, coh, e), v in sacc.items():
    m(f"s{COH[coh]}{c}{ENC[e]}", num(v))
for c in ["S", "R", "L"]:
    for coh in COH:
        m(f"s{COH[coh]}{c}", rng([sacc[(c, coh, e)] for e in ENC5]))
    m(f"s{c}", rng([sacc[(c, coh, e)] for coh in COH for e in ENC5]))
m("hFiveOver", str(sum(sacc[("L", coh, e)] > 0.95 for coh in COH for e in ENC5)))

# ------------------------------------------------------------------ post hoc A1, letter mass
a1 = pd.read_csv(REP / "posthoc_a1_age_control.csv")
for r in a1.itertuples():
    grp = "All" if r.subjects == "all" else "Nd"
    base = f"c{ENC[r.model]}{grp}"
    m(base, num(r.auc))
    m(base + "CI", ci(r.lo, r.hi))
for grp, g in a1.groupby("subjects"):
    m(f"cN{'All' if grp == 'all' else 'Nd'}Older", str(g.n_older.iloc[0]))
m("cNYoung", str(a1.n_young.iloc[0]))
za = json.loads((RUNS / "ZA" / "llavamed" / "info.json").read_text())
m("cLlavaShareOlder", f"{100 * za['slice_pred_share_older']:.0f}")
share_older = a1[a1.subjects == "all"].n_older.iloc[0] / (a1[a1.subjects == "all"].n_older.iloc[0] + a1.n_young.iloc[0])
m("cShareOlderSubjects", f"{100 * share_older:.0f}")


def letter_mass(d):
    parts = sorted(d.glob("chunk*.npz"))
    v = np.concatenate([np.load(p)["mass"] for p in parts]).mean(1)
    return {"n": len(v), "q25": np.quantile(v, .25), "med": np.median(v), "q75": np.quantile(v, .75),
            "max": v.max(), "below": (v < 0.5).mean()}


lm = {"Dem": letter_mass(RUNS / "ZL" / "parts"), "Age": letter_mass(RUNS / "ZA" / "llavamed" / "parts")}
for k, d in lm.items():
    m(f"lm{k}N", f"{d['n']:,}")
    for f, nm in [("q25", "Low"), ("med", "Med"), ("q75", "High"), ("max", "Max")]:
        m(f"lm{k}{nm}", num(d[f]))
    m(f"lm{k}Below", f"{100 * d['below']:.0f}")

# ------------------------------------------------------------------ A4 (M3), M1, M2
a4 = pd.read_csv(REP / "posthoc_a4_m3.csv")
TGT = {"nWBV": "Nwbv", "nWBV | age": "Resid", "eTIV": "Etiv"}
for r in a4.itertuples():
    m(f"v{ENC[r.encoder]}{COH[r.cohort]}{TGT[r.target]}", num(r.r2, 2))
for (coh, tgt), g in a4[a4.encoder.isin(ENC5)].groupby(["cohort", "target"]):
    m(f"v{COH[coh]}{TGT[tgt]}", rng(g["r2"], 2))
m1 = pd.read_csv(REP / "m1.csv")
for r in m1.itertuples():
    m(f"g{ENC[r.encoder]}{COH[r.cohort]}", num(r.r2, 2))
    m(f"g{ENC[r.encoder]}{COH[r.cohort]}Mae", f"{r.mae:.1f}")
for coh, g in m1.groupby("cohort"):
    m(f"g{COH[coh]}", rng(g["r2"], 2))
    m(f"g{COH[coh]}Mae", f"{g.mae.min():.1f}--{g.mae.max():.1f}")
    m(f"g{COH[coh]}AgeSd", f"{g.age_sd.iloc[0]:.1f}")
    m(f"g{COH[coh]}N", str(g.n.iloc[0]))
m2 = pd.read_csv(REP / "m2.csv")
for r in m2.itertuples():
    m(f"id{ENC[r.encoder]}", num(r.top1_same_person))
m("idEnc", rng(m2[m2.encoder.isin(ENC5)].top1_same_person))
m("idQueries", f"{m2.n_queries.iloc[0]:,}")
m("idChance", num(m2.chance.iloc[0], 4))
m("hFiveIdOver", str(int((m2[m2.encoder.isin(ENC5)].top1_same_person > 0.9).sum())))

# ------------------------------------------------------------------ A6 per-class recall
a6 = pd.read_csv(REP / "posthoc_a6_perclass.csv")
for coh in COH:
    s = a6[a6.cohort == coh].set_index("model")
    ft = s.loc[[f"ft {f}" for f in FT]]
    p5 = s.loc[[f"P {e}" for e in ENC5]]
    for col, nm in [("recall_ND", "Nd"), ("recall_VMD", "Vmd"), ("recall_MD", "Md"),
                    ("precision_VMD", "PrecVmd"), ("pred_share_VMD", "ShareVmd")]:
        m(f"k{COH[coh]}Ft{nm}", rng(ft[col]))
        m(f"k{COH[coh]}P{nm}", rng(p5[col]))
        m(f"k{COH[coh]}Base{nm}", num(s.loc["baseline", col]))

# ------------------------------------------------------------------ Q4
for coh in COH:
    mr = pd.read_csv(REP / f"q4_missrate_{coh}.csv", index_col="subject")
    missed = mr >= 0.5
    m(f"w{COH[coh]}N", str(len(mr)))
    m(f"w{COH[coh]}AllMissed", str(int(missed.all(axis=1).sum())))
    m(f"w{COH[coh]}BaseMissed", f"{100 * missed['baseline'].mean():.0f}")
    m(f"w{COH[coh]}FtMissed", f"{100 * missed[[f'ft_{f}' for f in FT]].mean().min():.0f}--"
                              f"{100 * missed[[f'ft_{f}' for f in FT]].mean().max():.0f}")
    m(f"w{COH[coh]}PMissed", f"{100 * missed[[f'P_{e}' for e in ENC5]].mean().min():.0f}--"
                             f"{100 * missed[[f'P_{e}' for e in ENC5]].mean().max():.0f}")
    k = pd.read_csv(REP / f"q4_kappa_{coh}.csv", index_col=0)
    iu = np.triu_indices(len(k), 1)
    allk = k.to_numpy()[iu]
    pf = k.loc[[f"P_{e}" for e in ENC5], [f"ft_{f}" for f in FT]].to_numpy().ravel()
    m(f"w{COH[coh]}KappaMed", num(np.median(allk), 2))
    m(f"w{COH[coh]}KappaRange", f"{num(allk.min(), 2)} to {num(allk.max(), 2)}")
    m(f"w{COH[coh]}KappaPF", num(np.median(pf), 2))

import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "src"))
from subjects import load_subjects  # noqa: E402
subj = load_subjects().set_index("subject")
for coh in COH:
    mr = pd.read_csv(REP / f"q4_missrate_{coh}.csv", index_col="subject")
    allm = (mr >= 0.5).all(axis=1)
    for grp, sel in [("Missed", allm), ("Caught", ~allm)]:
        d = subj.loc[mr.index[sel]]
        m(f"w{COH[coh]}{grp}Age", f"{d.Age.mean():.1f}")
        m(f"w{COH[coh]}{grp}Mmse", f"{d.MMSE.mean():.1f}")
        m(f"w{COH[coh]}{grp}Nwbv", num(d.nWBV.mean()))

# ------------------------------------------------------------------ compute cost (src/paper3_runtime.py)
rt = pd.read_csv(REP / "runtime.csv")
stg = pd.read_csv(REP / "runtime_stages.csv")
fe = rt[rt.kind == "features"]
m("rtFeatTotal", f"{fe.seconds.sum():.0f}")
m("rtFeatRange", f"{fe.seconds.min():.0f}--{fe.seconds.max():.0f}")
for item, nm in [("dementia", "Dem"), ("age control (A1)", "Age")]:
    r = rt[(rt.kind == "llavamed") & (rt.item == item)].iloc[0]
    m(f"rt{nm}Gpus", str(int(r.gpus)))
    m(f"rt{nm}Wall", f"{r.seconds / 3600:.1f}")
    m(f"rt{nm}Gpuh", f"{r.gpu_seconds / 3600:.1f}")
m("rtGpuhTotal", f"{(rt.gpu_seconds.fillna(rt.seconds).sum()) / 3600:.1f}")
for key, nm in [("slice probe S", "S"), ("leaked slice probe L", "L"), ("A2 scan-level split R", "R")]:
    m(f"rtStage{nm}", f"{stg[stg.stage.str.contains(key, regex=False)].hours.iloc[0]:.1f}")
for key, nm in [("evaluation and mechanism", "Eval"), ("raw-pixel probes", "Pix")]:
    m(f"rtStage{nm}Min", f"{60 * stg[stg.stage.str.contains(key, regex=False)].hours.iloc[0]:.0f}")

# ================================================================== tables
def cell(v, lo, hi, d=3):
    return f"{num(v, d)} {{\\scriptsize {ci(lo, hi, d)}}}"


def dcell(v, lo, hi, d=3):
    s = f"{snum(v, d)} {{\\scriptsize {ci(lo, hi, d, signed=True)}}}"
    return f"\\textbf{{{snum(v, d)}}} {{\\scriptsize {ci(lo, hi, d, signed=True)}}}" if lo > 0 or hi < 0 else s


def write(name, lines):
    (HERE / f"{name}.tex").write_text("% generated by make_paper3_tables.py; do not edit\n" + "\n".join(lines) + "\n")


def main_table(coh):
    """Binary AUC, its difference from the baseline, 3-class BA, macro AUC (post hoc), VMD recall."""
    s = vb[vb.cohort == coh]
    a = a5[a5.cohort == coh]
    get = lambda cond, enc, task, met: s[(s.cond == cond) & (s.encoder == enc) & (s.task == task) & (s.metric == met)].iloc[0]
    rows = []
    bl = s.drop_duplicates(["task", "metric"]).set_index(["task", "metric"])["other"]
    bm = a[(a.kind == "value") & (a.model == "baseline")].iloc[0]
    rows.append(f"\\multicolumn{{2}}{{l}}{{Age + nWBV + eTIV (baseline)}} & {num(bl[('binary', 'auc')])} & & "
                f"{num(bl[('3class', 'balanced_acc')])} & {num(bm.value)} & {num(bl[('3class', 'recall_VMD')])} \\\\")
    for f in FT:
        fv = vf[(vf.cohort == coh) & (vf.finetuned == f)].drop_duplicates(["task", "metric"]).set_index(["task", "metric"])["other"]
        fm = a[(a.kind == "value") & (a.model == f"ft {f}")].iloc[0]
        lab = "Fine-tuned (companion study)" if f == FT[0] else ""
        rows.append(f"{lab} & {FT_TEX[f]} & {num(fv[('binary', 'auc')])} & & {num(fv[('3class', 'balanced_acc')])} & "
                    f"{num(fm.value)} & {num(fv[('3class', 'recall_VMD')])} \\\\")
    for cond, lab, encs in [("P", "Probe P", ENC5 + ["pixels_56"]), ("PB", "Probe + baseline (P+B)", ENC5 + ["pixels_56"]),
                            ("S", "Slice probe S", ENC5), ("Z", "Zero-shot", ["clip", "biomedclip"]),
                            ("ZL", "", ["llavamed"])]:
        if cond != "ZL":
            rows.append("\\midrule")
        for i, e in enumerate(encs):
            au = get(cond, e, "binary", "auc")
            ba = get(cond, e, "3class", "balanced_acc")
            vm = get(cond, e, "3class", "recall_VMD")
            mrow = a[(a.kind == "vs_baseline") & (a.model == f"{cond} {e}")]
            mc = num(mrow.iloc[0].value) if len(mrow) else "--"
            enc_tex = ENC_TEX[e] + ("$^{\\dagger}$" if e == "pixels_56" else "")
            rows.append(f"{lab if i == 0 else ''} & {enc_tex} & {cell(au.value, au.ci_lo, au.ci_hi)} & "
                        f"{dcell(au['diff'], au.diff_lo, au.diff_hi)} & {num(ba.value)} & {mc} & {num(vm.value)} \\\\")
    write(f"tab_main_{coh}", rows)


for coh in COH:
    main_table(coh)


def q2_table(coh):
    """P probe minus each fine-tuned model: 3-class balanced accuracy and macro AUC (post hoc)."""
    rows = []
    for e in ENC5:
        cells_ba, cells_m = [], []
        for f in FT:
            r = vf[(vf.cohort == coh) & (vf.encoder == e) & (vf.finetuned == f) & (vf.task == "3class") &
                   (vf.metric == "balanced_acc")].iloc[0]
            cells_ba.append(dcell(r["diff"], r.diff_lo, r.diff_hi))
            q = a5[(a5.cohort == coh) & (a5.kind == "vs_finetuned") & (a5.model == f"P {e}") &
                   (a5.other == f"ft {f}")].iloc[0]
            cells_m.append(dcell(q["diff"], q.diff_lo, q.diff_hi))
        rows.append(f"{ENC_TEX[e]} & " + " & ".join(cells_ba) + " \\\\")
        rows.append(f" & " + " & ".join(cells_m) + " \\\\[2pt]")
    write(f"tab_q2_{coh}", rows)


for coh in COH:
    q2_table(coh)


def perclass_table(coh):
    s = a6[a6.cohort == coh].set_index("model")
    rows = []
    order = [("baseline", "Baseline")] + [(f"ft {f}", f"Fine-tuned {FT_TEX[f]}") for f in FT] + \
            [(f"P {e}", f"P {ENC_TEX[e]}") for e in ENC5]
    for i, (k, lab) in enumerate(order):
        r = s.loc[k]
        if i in (1, 5):
            rows.append("\\midrule")
        rows.append(f"{lab} & {num(r.bal_acc)} & {num(r.recall_ND)} & {num(r.recall_VMD)} & {num(r.recall_MD)} & "
                    f"{num(r.precision_VMD)} & {num(r.pred_share_VMD)} \\\\")
    write(f"tab_perclass_{coh}", rows)


for coh in COH:
    perclass_table(coh)

# mechanism table: one row per encoder
rows = []
for e in ENC5 + ["pixels_56"]:
    g = lambda coh: m1[(m1.encoder == e) & (m1.cohort == coh)]
    r4 = lambda coh, t: a4[(a4.encoder == e) & (a4.cohort == coh) & (a4.target == t)]
    idv = m2[m2.encoder == e].top1_same_person.iloc[0]

    def r2(df):
        if not len(df):
            return "--"
        v = df.r2.iloc[0]
        return num(v, 2) if v > -1 else "fails"
    rows.append(f"{ENC_TEX[e]} & {num(idv)} & {r2(g('full'))} & {r2(g('age60'))} & "
                f"{r2(r4('full', 'nWBV'))} & {r2(r4('full', 'nWBV | age'))} & {r2(r4('full', 'eTIV'))} & "
                f"{r2(r4('age60', 'nWBV'))} & {r2(r4('age60', 'nWBV | age'))} & {r2(r4('age60', 'eTIV'))} \\\\")
write("tab_mechanism", rows)

# leakage ladder table
rows = []
for coh in COH:
    rows.append(f"\\midrule\\multicolumn{{8}}{{l}}{{\\emph{{{'Age $\\geq$ 60 cohort' if coh == 'age60' else 'Full cohort'}}}}} \\\\")
    for e in ENC5:
        au = {c: vb[(vb.cohort == coh) & (vb.cond == c) & (vb.encoder == e) & (vb.task == "binary") & (vb.metric == "auc")].iloc[0].value
              for c in ["S", "R", "L"]}
        rs = a2[(a2.cohort == coh) & (a2.model == f"R {e}") & (a2.metric == "binary auc")].iloc[0]
        lr = a2[(a2.cohort == coh) & (a2.model == f"L {e}") & (a2.metric == "binary auc")].iloc[0]
        rows.append(f"{ENC_TEX[e]} & {num(sacc[('S', coh, e)])} & {num(sacc[('R', coh, e)])} & {num(sacc[('L', coh, e)])} & "
                    f"{num(au['S'])} & {num(au['R'])} & {num(au['L'])} & "
                    f"{dcell(rs['diff'], rs.diff_lo, rs.diff_hi)} \\\\")
rows[0] = rows[0].replace("\\midrule", "")
write("tab_ladder", rows)

# zero-shot table
rows = []
for e in ["clip", "biomedclip", "llavamed"]:
    cond = "ZL" if e == "llavamed" else "Z"
    r = lambda coh, task, met: vb[(vb.cohort == coh) & (vb.cond == cond) & (vb.encoder == e) & (vb.task == task) & (vb.metric == met)].iloc[0]
    ca = a1[(a1.model == e) & (a1.subjects == "all")].iloc[0]
    cn = a1[(a1.model == e) & (a1.subjects == "Non-Demented")].iloc[0]
    ao, af = r("age60", "binary", "auc"), r("full", "binary", "auc")
    rows.append(f"{ENC_TEX[e]} & {cell(ao.value, ao.ci_lo, ao.ci_hi)} & {num(r('age60', '3class', 'balanced_acc').value)} & "
                f"{cell(af.value, af.ci_lo, af.ci_hi)} & {cell(ca.auc, ca.lo, ca.hi)} & {cell(cn.auc, cn.lo, cn.hi)} \\\\")
write("tab_zeroshot", rows)

# ================================================================== figure data
DATA.mkdir(exist_ok=True)
# Figure: binary AUC with CI, age >= 60: P / P+B / S per encoder, fine-tuned models (no CI on file)
s = vb[(vb.cohort == "age60") & (vb.task == "binary") & (vb.metric == "auc")]
bl = s.iloc[0]["other"]
rows, y = [], 0.0
labels = []
for cond in ["S", "PB", "P"]:
    for e in reversed(ENC5 + (["pixels_56"] if cond != "S" else [])):
        r = s[(s.cond == cond) & (s.encoder == e)].iloc[0]
        rows.append((cond, y, r.value, r.value - r.ci_lo, r.ci_hi - r.value))
        labels.append((y, f"{cond.replace('PB', 'P+B')} {ENC_TEX[e]}"))
        y += 1
    y += 0.6
ftv = vf[(vf.cohort == "age60") & (vf.task == "binary") & (vf.metric == "auc")].drop_duplicates("finetuned")
for f in reversed(FT):
    rows.append(("FT", y, ftv[ftv.finetuned == f].other.iloc[0], 0.0, 0.0))
    labels.append((y, f"Fine-tuned {FT_TEX[f]}"))
    y += 1
for grp in ["S", "PB", "P", "FT"]:
    lines = ["y value em ep"] + [f"{r[1]:.1f} {r[2]:.4f} {r[3]:.4f} {r[4]:.4f}" for r in rows if r[0] == grp]
    (DATA / f"fig_auc_old_{grp}.dat").write_text("\n".join(lines) + "\n")
m("figBaseAucOld", f"{bl:.4f}")
m("figAucYmax", f"{y - 0.4:.1f}")
m("figAucTicks", ",".join(f"{t:.1f}" for t, _ in labels))
m("figAucLabels", ",".join("{" + l + "}" for _, l in labels))

# Figure: leakage ladder, binary AUC per split, both cohorts
for coh in COH:
    lines = ["x enc S R L"]
    for i, e in enumerate(ENC5):
        v = {c: vb[(vb.cohort == coh) & (vb.cond == c) & (vb.encoder == e) & (vb.task == "binary") & (vb.metric == "auc")].iloc[0].value
             for c in ["S", "R", "L"]}
        lines.append(f"{i} {ENC_TEX[e].replace(' ', '~')} {v['S']:.4f} {v['R']:.4f} {v['L']:.4f}")
    (DATA / f"fig_ladder_{coh}.dat").write_text("\n".join(lines) + "\n")

# ================================================================== write macros
out = ["% generated by make_paper3_tables.py from reports/paper3/; do not edit"]
out += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
(HERE / "numbers_paper3.tex").write_text("\n".join(out) + "\n")
print(f"{len(macros)} macros; tables and figure data written to {HERE}")
