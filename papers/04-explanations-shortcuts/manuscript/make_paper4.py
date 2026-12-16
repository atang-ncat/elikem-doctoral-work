"""Paper 4 manuscript numbers, tables and figures, generated from reports/paper4/.

Writes next to this file: numbers_paper4.tex (macros for every number quoted in the
text), tab_*.tex (table rows) and figures/*.pdf. Do not edit those by hand; rerun
    python make_paper4.py
Inputs: reports/paper4/analysis/*.csv, reports/paper4/extraction/crosstab.csv,
extraction/maps_extraction.csv, reports/paper4/main/*/f*/images.csv and (example
figure only) runs/paper4/main_maps and the cached slices.
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
AN = ROOT / "reports" / "paper4" / "analysis"
FIG = HERE / "figures"
MODELS = ["resnet18", "densenet121", "efficientnet_b0", "vit_b_16"]
MN = dict(zip(MODELS, ["ResNet18", "DenseNet121", "EfficientNet-B0", "ViT-B/16"]))
MM = dict(zip(MODELS, ["Res", "Dense", "Eff", "Vit"]))
METH = ["gradcam", "ig", "smoothgrad", "lrp", "rollout", "occlusion"]
KN = dict(zip(METH, ["Grad-CAM", "Integrated Gradients", "SmoothGrad", "LRP", "Rollout", "Occlusion"]))
KM = dict(zip(METH, ["Cam", "Ig", "Sg", "Lrp", "Roll", "Occ"]))
INK, INK2, GRID = "#191919", "#52514E", "#E4E3DF"
C_NULL, C_L, C_M, C_P = "#8A8883", "#eb6834", "#2a78d6", "#4a3aa7"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "mathtext.fontset": "custom", "mathtext.it": "sans", "mathtext.rm": "sans", "font.size": 8, "pdf.fonttype": 42, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.size": 0})
macros = {}


def mac(k, v):
    assert k.isalpha() and k not in macros, k
    macros[k] = str(v)


def num(v, d=2):
    s = f"{v:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$")


def ci(lo, hi, d=2):
    return f"[{num(lo, d)}, {num(hi, d)}]"


def pv(p):
    return "$<$0.001" if p < .001 else f"{p:.3f}"


def rd(name):
    d = pd.read_csv(AN / f"{name}.csv")
    if "method" in d:
        d["method"] = d["method"].str.split(" ").str[0]
    return d


def cells(models=MODELS):
    have = set(map(tuple, rd("h1a")[["model", "method"]].to_numpy()))
    return [(m, k) for m in models for k in METH if (m, k) in have]


def kname(m, k):
    return KN[k] + (r"$^{b}$" if (m, k) == ("vit_b_16", "gradcam") else "") + \
        (r"$^{a}$" if (m, k) in FLAG else "")


def kplain(m, k):
    return KN[k] + ("$^b$" if (m, k) == ("vit_b_16", "gradcam") else "") + ("$^a$" if (m, k) in FLAG else "")


def rows(name, lines):
    (HERE / f"tab_{name}.tex").write_text("\n".join(lines) + "\n")


def grouped(fn, models=MODELS, ncol=None):
    """One line per cell, architecture named on its first line, a rule between blocks."""
    out = []
    for i, m in enumerate(models):
        if i:
            out.append(r"\midrule")
        for j, (_, k) in enumerate(cells([m])):
            out.append((MN[m] if j == 0 else "") + " & " + kname(m, k) + " & " + fn(m, k) + r" \\")
    return out


sn = rd("sanity").set_index(["model", "method"])
FLAG = set(sn.index[sn["flagged"] == True])  # noqa: E712
CE = cells()
N = len(CE)
mac("nCells", N)

# ------------------------------------------------------------- data, runs, performance
im = pd.concat([pd.read_csv(ROOT / f"reports/paper4/main/resnet18/f{f}/images.csv").assign(fold=f) for f in range(5)])
mac("nAuditImg", f"{int(im['audit'].sum()):,}"), mac("nAuditSub", im[im["audit"]]["subject"].nunique())
mac("nFullImg", f"{len(im):,}"), mac("nFullSub", im["subject"].nunique())
mac("nOccImg", int(im["subset"].sum()))
mac("nOccSub", im[im["subset"]]["subject"].nunique())
cfg = [json.loads(Path(p).read_text()) for p in glob.glob(str(ROOT / "runs/paper4/main/*/*/*/config.json"))]
mac("nRuns", len(cfg))
cfgL = [c for c in cfg if c.get("protocol") in ("leaked", "leaked_matched")]
for k, c in [("leaked", "L"), ("leaked_matched", "M")]:
    s = pd.DataFrame([x for x in cfgL if x["protocol"] == k])
    mac(f"shareTrain{c}", f"{100 * (s['test_subjects_also_in_train'] / s['n_test_subjects']).mean():.0f}")
    if c == "M":
        mac("epochImgM", f"{s['leaked_epoch_images'].mean():,.0f}")
    else:
        mac("epochImgL", f"{s['n_train_images'].mean():,.0f}")
rc = rd("retrain_check")
mac("nRetrain", len(rc)), mac("nExact", int(rc["exact"].sum()))
bad = rc[~rc["exact"]]
assert set(bad["model"]) == {"efficientnet_b0"}
mac("maxRetrainDiff", num((bad["bacc_p4"] - bad["bacc_p1"]).abs().max()))
pf = rd("performance")
pm = pf.groupby(["model", "code"])[["bacc", "mae_years"]].agg(["mean", "std"])
rl = rd("reliance").groupby(["model", "kind", "marked"])["nd_called_case"].mean()
L = []
for m in MODELS:
    c = lambda k: f"{num(pm.loc[(m, k), ('bacc', 'mean')])} ({num(pm.loc[(m, k), ('bacc', 'std')])})"
    L.append(" & ".join([MN[m]] + [c(k) for k in ["G", "L", "M", "P", "Pp", "GF"]] +
                        [f"{pm.loc[(m, 'A'), ('mae_years', 'mean')]:.1f}"]) + r" \\")
rows("performance", L)
for k in ["G", "L", "M", "GF"]:
    v = [pm.loc[(m, k), ("bacc", "mean")] for m in MODELS]
    mac(f"bacc{k}Lo", num(min(v))), mac(f"bacc{k}Hi", num(max(v)))
v = [pm.loc[(m, "A"), ("mae_years", "mean")] for m in MODELS]
mac("maeLo", f"{min(v):.1f}"), mac("maeHi", f"{max(v):.1f}")
L = []
h0 = rd("h0")
for m in MODELS:
    L.append(" & ".join([MN[m]] + [f"{100 * rl[(m, k, b)]:.0f}" for k in ["G", "Pp", "P"] for b in [False, True]]) + r" \\")
rows("reliance", L)
for k in ["G", "Pp", "P"]:
    for b, t in [(False, "Clean"), (True, "Mark")]:
        v = [100 * rl[(m, k, b)] for m in MODELS]
        mac(f"rel{k}{t}Lo", f"{min(v):.0f}"), mac(f"rel{k}{t}Hi", f"{max(v):.0f}")

# ------------------------------------------------------------- H0
for h in ["H0a", "H0b"]:
    d = h0[h0["hyp"] == h]
    mac(h.replace("0", "zero") + "n", int(d["holds"].sum())), mac(h.replace("0", "zero") + "N", len(d))
c0 = {t: h0[h0["hyp"] == f"H0c ({t})"].set_index(["model", "method"]) for t in ["full", "partial"]}
mac("HzerocFull", int(c0["full"]["holds"].sum())), mac("HzerocPart", int(c0["partial"]["holds"].sum()))


def f0(m, k):
    o = []
    for t in ["full", "partial"]:
        r = c0[t].loc[(m, k)]
        o += [f"{num(r['diff'])} {ci(r.ci95_lo, r.ci95_hi)}", pv(r.p_holm), "yes" if r.holds else r"\textbf{no}"]
    return " & ".join(o)


rows("h0c", grouped(f0))
mac("lrpMarkRes", f"{c0['full'].loc[('resnet18', 'lrp'), 'diff']:.0f}")
cam = [c0["full"].loc[(m, "gradcam"), "diff"] for m in MODELS[:3]]
occ = [c0["full"].loc[(m, "occlusion"), "diff"] for m in MODELS]
mac("camMarkLo", f"{min(cam):.1f}"), mac("camMarkHi", f"{max(cam):.1f}")
mac("occMarkLo", f"{min(occ):.0f}"), mac("occMarkHi", f"{max(occ):.0f}")
igs = [sn.loc[(m, "ig"), "median_spearman"] for m in MODELS]
mac("sanIgLo", num(min(igs))), mac("sanIgHi", num(max(igs)))
mac("sanLrpRes", num(sn.loc[("resnet18", "lrp"), "median_spearman"]))

# ------------------------------------------------------------- H1
h1a = rd("h1a").set_index(["model", "method"])
ph = rd("posthoc_matched").set_index(["model", "method"])
det = rd("detection").set_index(["model", "method", "contrast"])
db = rd("detection_boot").set_index(["model", "method", "quantity"])
ref = [c for c in CE if h1a.loc[c, "refutes_H1"]]
mac("HonaRef", len(ref)), mac("HonaEq", int(h1a["equivalent"].sum()))
mac("HonaRest", N - len(ref) - int(h1a["equivalent"].sum()))
mac("refArch", len({m for m, _ in ref}))
mac("HonaRefPerm", sum(h1a.loc[c, "perm_p_L"] < .05 for c in ref))
mac("HonaRefUnflag", sum(c not in FLAG for c in ref))
mac("HonaRefPermUnflag", sum(c not in FLAG and h1a.loc[c, "perm_p_L"] < .05 for c in ref))
mac("permLN", sum(det.loc[(*c, "L"), "perm_p"] < .05 for c in CE))
mac("permMN", sum(det.loc[(*c, "M"), "perm_p"] < .05 for c in CE))
keep = [c for c in ref if ph.loc[c, "M_exceeds_margin"]]
mac("refKeep", len(keep)), mac("refKeepPerm", sum(ph.loc[c, "perm_p_M"] < .05 for c in keep))
sig = [ph.loc[c, "D_M"] for c in CE if ph.loc[c, "perm_p_M"] < .05]
mac("sigMLo", num(min(sig))), mac("sigMHi", num(max(sig)))
allM = [c for c in CE if ph.loc[c, "M_exceeds_margin"]]
mac("matchedExceed", len(allM)), mac("matchedExceedPerm", sum(ph.loc[c, "perm_p_M"] < .05 for c in allM))
print("refuting:", ref, "\nkept when matched:", keep, "\nall matched:", allM,
      "\nwith p<.05:", [c for c in allM if ph.loc[c, "perm_p_M"] < .05])
for m, k in CE:
    t = MM[m] + KM[k]
    mac(f"dL{t}", num(ph.loc[(m, k), "D_L"])), mac(f"dM{t}", num(ph.loc[(m, k), "D_M"]))
    mac(f"dN{t}", num(ph.loc[(m, k), "D_null"]))
    mac(f"diff{t}", num(h1a.loc[(m, k), "estimate"])), mac(f"pL{t}", pv(h1a.loc[(m, k), "perm_p_L"]))
    mac(f"pM{t}", pv(ph.loc[(m, k), "perm_p_M"]))
mac("nullLo", num(ph["D_null"].min())), mac("nullHi", num(ph["D_null"].max()))
mac("pmMax", num(max(det.loc[(*c, "Pm"), "auroc"] for c in CE)))
grs = [det.loc[(*c, f"Gr{r}"), "auroc"] for c in CE for r in range(1, 5)]
mac("grLo", num(min(grs))), mac("grHi", num(max(grs)))


nw = rd("posthoc_models").set_index(["model", "method"])
mac("netLRef", sum(nw.loc[c, "L_exceeds_margin"] for c in ref)), mac("netLAll", int(nw["L_exceeds_margin"].sum()))
mac("netLZero", sum(nw.loc[c, "L_exceeds_zero"] for c in ref))
mac("netLRefUnflag", sum(nw.loc[c, "L_exceeds_margin"] and c not in FLAG for c in ref))
mac("netMAll", int(nw["M_exceeds_margin"].sum())), mac("netMZero", int(nw["M_exceeds_zero"].sum()))
print("network-level, L:", [c for c in CE if nw.loc[c, "L_exceeds_margin"]], "\n  M:", [c for c in CE if nw.loc[c, "M_exceeds_margin"]])
mac("rollFoldLo", num(nw.loc[("vit_b_16", "rollout"), "L_fold_min"])), mac("rollFoldHi", num(nw.loc[("vit_b_16", "rollout"), "L_fold_max"]))


def fn(m, k):
    x, o = nw.loc[(m, k)], []
    for c in "LM":
        e = f"{num(x[c + '_null'])} {ci(x[c + '_lo'], x[c + '_hi'])}"
        o += [r"\textbf{%s}" % e if x[c + "_exceeds_margin"] else e,
              f"{num(x[c + '_fold_min'])} to {num(x[c + '_fold_max'])}", f"{x[c + '_folds_above']:.0f}"]
    return " & ".join(o)


rows("networks", grouped(fn))


def f1(m, k):
    a, p = h1a.loc[(m, k)], ph.loc[(m, k)]
    v = "refutes" if a.refutes_H1 else ("equivalent" if a.equivalent else "neither")
    e = f"{num(a.estimate)} {ci(a.ci90_lo, a.ci90_hi)}"
    return " & ".join([num(p.D_null), num(p.D_L), pv(p.perm_p_L), r"\textbf{%s}" % e if a.refutes_H1 else e, v,
                       num(p.D_M), pv(p.perm_p_M), f"{num(p.M_null)} {ci(p.M_null_lo, p.M_null_hi)}"])


rows("h1a", grouped(f1))
b1 = rd("h1b")
mac("HonbEq", int(b1["equivalent"].sum())), mac("HonbN", len(b1))
mac("HonbOccFail", int(((~b1["equivalent"]) & (b1["method"] == "occlusion")).sum()))
mac("HonbOtherFail", int(((~b1["equivalent"]) & (b1["method"] != "occlusion")).sum()))
no = b1[b1["method"] != "occlusion"]["diff"].abs().max()
mac("HonbMaxOther", num(no, 3)), mac("HonbMaxOcc", num(b1[b1["method"] == "occlusion"]["diff"].abs().max()))
sg = b1[b1["method"].isin(["gradcam", "ig", "smoothgrad", "occlusion"])].groupby(["method", "measure"])["diff"]
cons = [k for k, g in sg if (g > 0).all() or (g < 0).all()]
mac("signCons", len(cons)), mac("signN", sg.ngroups)
print("consistent signs:", cons)
c1 = rd("h1c")
c1 = c1[(c1["quantity"] == "D(Pm,G) - D(L,G)") & c1["passes_H0c_full"]]
mac("HoncN", len(c1)), mac("HoncYes", int((c1["p_holm"] < .05).sum()))
print("H1c fails:", c1[c1["p_holm"] >= .05][["model", "method"]].to_numpy().tolist())
ba = rd("background_ablation").set_index(["model", "kind"])
rows("ablation", [" & ".join([MN[m]] + [num(ba.loc[(m, k), "drop"]) for k in ["G", "L", "M", "GF"]] +
                             [f"{100 * ba.loc[(m, k), 'flip']:.0f}" for k in ["G", "L", "M", "GF"]]) + r" \\" for m in MODELS])
for k in ["G", "L", "M"]:
    v = [ba.loc[(m, k), "drop"] for m in MODELS]
    mac(f"abl{k}Lo", num(min(v))), mac(f"abl{k}Hi", num(max(v)))
assert all(ba.loc[(m, "L"), "drop"] > ba.loc[(m, "G"), "drop"] for m in MODELS)
mac("ablMgtG", sum(ba.loc[(m, "M"), "drop"] > ba.loc[(m, "G"), "drop"] for m in MODELS))

# ------------------------------------------------------------- H2
h2, h2m = rd("h2"), rd("h2_matched")
for h, t in [("H2a", "Htwoa"), ("H2b", "Htwob"), ("H2c", "Htwoc")]:
    d = h2[h2["hyp"] == h]
    mac(t, int((d["holds"] == True).sum())), mac(t + "N", len(d))  # noqa: E712
    if h != "H2c":
        mac(t + "M", int((h2m[h2m["hyp"] == h]["holds"] == True).sum()))  # noqa: E712
a = h2[h2["hyp"] == "H2a"]
fl = a[a["holds"] != True]  # noqa: E712
mac("HtwoaCamFail", int((fl["method"] == "gradcam").sum())), mac("HtwoaOtherFail", int((fl["method"] != "gradcam").sum()))
uf = a[[(m, k) not in FLAG for m, k in zip(a["model"], a["method"])]]
mac("HtwoaUnflag", int((uf["holds"] == True).sum())), mac("HtwoaUnflagN", len(uf))  # noqa: E712
print("H2a fails:", fl[["model", "method", "measure"]].to_numpy().tolist())
mac("HtwoaGreater", int((a["ci95_lo"] > 0).sum()))
ms_ = pd.concat([pd.read_csv(f).assign(model=Path(f).parents[1].name) for f in
                 glob.glob(str(ROOT / "reports/paper4/main/*/f*/measures.csv.gz"))])
ab = ms_[ms_["kind"].isin(["A", "GF"])].groupby(["model", "method", "kind", "subject"])[
    ["hippocampus_enrich", "lateral_ventricles_enrich"]].mean().groupby(["model", "method", "kind"]).mean()
for k in ["A", "GF"]:
    for q, t in [("hippocampus_enrich", "Hip"), ("lateral_ventricles_enrich", "Ven")]:
        v = [ab.loc[(*c, k), q] for c in CE]
        mac(f"abs{k}{t}Med", num(np.median(v))), mac(f"abs{k}{t}Lo", num(min(v))), mac(f"abs{k}{t}Hi", num(max(v)))
REG = [("hippocampus_enrich", "Hippocampus"), ("lateral_ventricles_enrich", "Lateral ventricles")]


def f2(m, k):
    o = []
    for r, _ in REG:
        for h in ["H2a", "H2b"]:
            x = h2[(h2.hyp == h) & (h2.model == m) & (h2.method == k) & (h2.measure == r)].iloc[0]
            s = f"{num(x['diff'])} {ci(x.ci90_lo, x.ci90_hi)}"
            o.append(r"\textbf{%s}" % s if x.holds == True else s)  # noqa: E712
        x = h2[(h2.hyp == "H2c") & (h2.model == m) & (h2.method == k) & (h2.measure == r)].iloc[0]
        o.append(r"\textbf{%s}" % num(x["diff"]) if x.holds == True else num(x["diff"]))  # noqa: E712
    return " & ".join(o)


rows("h2", grouped(f2))

# ------------------------------------------------------------- H3, H4
h3 = rd("h3a")
mac("HthreeaW", int(h3["weak"].sum())), mac("HthreeaN", len(h3)), mac("HthreeaMax", num(h3["rho"].abs().max()))
h3b = rd("h3b")
r = h3b[h3b["claim"].str.contains("rim")].set_index("model")
fa = h3b[h3b["claim"].str.contains("faith")].set_index("model")
rows("h3b", [" & ".join([MN[m], f"{r.loc[m, 'rank']:.0f} of {len(cells([m]))}", f"{fa.loc[m, 'rank']:.0f} of {len(cells([m]))}", KN[fa.loc[m, 'next']],
                         f"{num(fa.loc[m, 'diff'], 3)} {ci(fa.loc[m, 'ci95_lo'], fa.loc[m, 'ci95_hi'], 3)}", pv(fa.loc[m, "p_holm"])]) + r" \\"
             for m in MODELS[:3]])
h4 = rd("h4").set_index(["model", "method"])
t4 = h4[h4["between"].notna()]
mac("HfourN", len(t4)), mac("HfourYes", int((t4["within_gt_between"] == True).sum()))  # noqa: E712
g4 = h4[h4["within_below_0.5"].notna()]
mac("HfourGradN", len(g4)), mac("HfourGradYes", int((g4["within_below_0.5"] == 1).sum()))
for k in ["occlusion", "gradcam"]:
    v = [h4.loc[(m, k), "within"] for m in (MODELS if k == "occlusion" else MODELS[:3])]
    mac(f"st{KM[k]}Lo", num(min(v))), mac(f"st{KM[k]}Hi", num(max(v)))


def f4(m, k):
    x, y = h4.loc[(m, k)], sn.loc[(m, k)]
    nt = not np.isfinite(x["between"])
    h = h3[(h3.model == m) & (h3.method == k)].set_index("measure")
    rr = [f"{num(h.loc[q, 'rho'])} {ci(h.loc[q, 'ci90_lo'], h.loc[q, 'ci90_hi'])}" for q, _ in REG]
    s = "constant" if not np.isfinite(y.median_spearman) else num(y.median_spearman)
    return " & ".join([s, num(x.within), "n/a" if nt else num(x["between"]),
                       "n/a" if nt else pv(x.p_holm)] + rr)


rows("h4", grouped(f4))

# ------------------------------------------------------------- literature extraction
ex = pd.read_csv(HERE.parent / "extraction" / "maps_extraction.csv")
xt = pd.read_csv(ROOT / "reports/paper4/extraction/crosstab.csv")
xt = xt.set_index(xt.columns[0]).T
want = [("maps shown", "Show explanation maps"), ("evaluation: qualitative only", r"\quad judged by eye only"),
        ("region-quantitative", r"\quad measured against regions"), ("perturbation", r"\quad perturbation test"),
        ("none", r"\quad not evaluated"), ("sanity check", r"\quad randomisation (sanity) check"), ("reader study", r"\quad reader study"),
        ("claimed only", "Mention maps but show none"), ("leakage discussed", "Discuss leakage"),
        ("maps shown and leakage discussed", "Show maps and discuss leakage")]
cols = ["all", "leakage risk high", "leakage risk unclear", "leakage risk low"]
rows("extraction", ["Studies & " + " & ".join(str(int(xt.loc["studies", c])) for c in cols) + r" \\", r"\midrule"] +
     [t + " & " + " & ".join(str(int(xt.loc[k, c])) for c in cols) + r" \\" for k, t in want])
for k, t in [("studies", "exN"), ("maps shown", "exMaps"), ("evaluation: qualitative only", "exQual"), ("region-quantitative", "exRegion"),
             ("perturbation", "exPert"), ("none", "exNone"), ("sanity check", "exSanity"), ("reader study", "exReader"),
             ("maps shown and leakage discussed", "exBoth"), ("claimed only", "exClaim")]:
    mac(t, int(xt.loc[k, "all"]))
mac("exHigh", int(xt.loc["studies", "leakage risk high"])), mac("exMapsHigh", int(xt.loc["maps shown", "leakage risk high"]))
mac("exCam", int(((ex.iloc[:, 1] == "y") & ex.iloc[:, 2].fillna("").str.split(";").map(lambda z: "Grad-CAM" in z)).sum()))

# ------------------------------------------------------------- figures
def ylayout():
    y, pos, lab, head = 0, {}, [], []
    for m in MODELS:
        head.append((y, MN[m]))
        y += 1
        for c in cells([m]):
            pos[c] = y
            lab.append((y, kplain(*c)))
            y += 1
        y += .5
    return pos, lab, head, y


def axes_rows(ax, lab, head, ymax, left=True):
    ax.set_ylim(ymax - .6, -.7)
    ax.set_yticks([p for p, _ in lab], [t for _, t in lab] if left else [""] * len(lab))
    for p, _ in lab:
        ax.axhline(p, color=GRID, lw=.5, zorder=0)
    if left:
        for p, t in head:
            ax.annotate(t, (0, p), xycoords=("axes fraction", "data"), xytext=(-4, 0), textcoords="offset points",
                        ha="right", va="center", fontweight="bold", fontsize=8)


pos, lab, head, ymax = ylayout()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 5.1), gridspec_kw={"width_ratios": [1.25, 1], "wspace": .06})
for a, l in [(a1, True), (a2, False)]:
    axes_rows(a, lab, head, ymax, l)
a1.axvline(.5, color=INK2, lw=.7, ls=(0, (3, 2)))
for q, col, mk, t in [("D_null", C_NULL, "|", "another grouped retrain (null)"), ("D_L", C_L, "o", "leaked"),
                      ("D_M", C_M, "s", "leaked, recipe matched"), ("Pm", C_P, "^", "planted mark")]:
    xs = [det.loc[(*c, "Pm"), "auroc"] if q == "Pm" else ph.loc[c, q] for c in CE]
    kw = dict(s=70, lw=1.6, color=col) if mk == "|" else dict(s=26, color=col, edgecolor="white", lw=.7)
    a1.scatter(xs, [pos[c] + {"D_L": -.14, "D_M": .14}.get(q, 0) for c in CE], marker=mk, zorder=3, label=t, **kw)
a1.set_xlabel("Detection score, AUROC against grouped models")
a1.set_xlim(.22, 1.03)
a2.axvspan(-.1, .1, color="#F4F3EF", zorder=0)
a2.axvline(0, color=INK2, lw=.7, ls=(0, (3, 2)))
for dy, col, mk, p, lo, hi, src in [(-.17, C_L, "o", "estimate", "ci90_lo", "ci90_hi", h1a),
                                    (.17, C_M, "s", "M_null", "M_null_lo", "M_null_hi", ph)]:
    for c in CE:
        a2.plot([src.loc[c, lo], src.loc[c, hi]], [pos[c] + dy] * 2, color=col, lw=1.4, zorder=2)
        a2.scatter(src.loc[c, p], pos[c] + dy, s=20, color=col, marker=mk, edgecolor="white", lw=.6, zorder=3)
a2.set_xlabel("Score minus null (90% CI)")
a1.set_title("(a) Scores", loc="left", fontsize=8.5), a2.set_title("(b) Difference from the null", loc="left", fontsize=8.5)
fig.legend(*a1.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, -.02),
           handletextpad=.2, columnspacing=1.2)
fig.savefig(FIG / "fig_detection.pdf", bbox_inches="tight"), plt.close(fig)

b1x = b1.set_index(["model", "method", "measure"])
fig, ax = plt.subplots(1, 3, figsize=(6.5, 4.3), sharex=True, gridspec_kw={"wspace": .07})
for i, (a, (q, t)) in enumerate(zip(ax, [("background_share", "Background"), ("rim_share", "Rim of the head"), ("brain_share", "Brain")])):
    axes_rows(a, lab, head, ymax, i == 0)
    a.axvspan(-.05, .05, color="#F4F3EF", zorder=0), a.axvline(0, color=INK2, lw=.7, ls=(0, (3, 2)))
    for c in CE:
        r_ = b1x.loc[(*c, q)]
        a.plot([r_.ci90_lo, r_.ci90_hi], [pos[c]] * 2, color=C_L, lw=1.6)
        a.scatter(r_["diff"], pos[c], s=22, color=C_L if r_.equivalent else "white", edgecolor=C_L, lw=1.1, zorder=3)
    a.set_title(t, loc="left", fontsize=8.5)
ax[1].set_xlabel("Share of the map, leaked minus grouped (90% CI)")
fig.savefig(FIG / "fig_location.pdf", bbox_inches="tight"), plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(6.5, 4.3), gridspec_kw={"wspace": .06})
for i, (a, (q, t), mg) in enumerate(zip(ax, REG, [.15, .30])):
    axes_rows(a, lab, head, ymax, i == 0)
    a.axvline(0, color=INK2, lw=.7, ls=(0, (3, 2))), a.axvline(-mg, color=INK2, lw=.9)
    d = h2[(h2.hyp == "H2a") & (h2.measure == q)].set_index(["model", "method"])
    for c in CE:
        r_ = d.loc[c]
        a.plot([r_.ci90_lo, r_.ci90_hi], [pos[c]] * 2, color=C_M, lw=1.6)
        a.scatter(r_["diff"], pos[c], s=22, color=C_M if r_.holds == True else "white", edgecolor=C_M, lw=1.1, zorder=3)  # noqa: E712
    a.set_title(f"{t} (margin $-${mg:.2f})", loc="left", fontsize=8.5)
fig.supxlabel("Enrichment, age model minus disease model (90% CI)", fontsize=8, y=.02)
fig.savefig(FIG / "fig_age.pdf", bbox_inches="tight"), plt.close(fig)

# example maps: image chosen by rule, not by look (first subset image of fold 0 in index order whose
# slice is 120 to 139, so that occlusion maps exist)
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402
from data import load_index, open_cache  # noqa: E402
meta = load_index()[1]
i0 = im[(im.fold == 0) & im.subset & im.slice.between(120, 139)].sort_values("row").iloc[0]
cache = open_cache(meta)
base = np.asarray(cache[int(i0.row)], dtype=float).squeeze()
print("example image:", i0.subject, i0.slice, i0.label, base.shape, base.min(), base.max())
macros["exSubject"] = i0.subject.replace("_", r"\_")
macros["exSlice"], macros["exLabel"] = str(i0.slice), {"ND": "Non-Demented", "VMD": "Very Mild", "MD": "Mild"}[i0.label]
m = "densenet121"
z = np.load(ROOT / f"runs/paper4/main_maps/{m}/f0.npz")
kinds = [("G", "Grouped"), ("Gr1", "Grouped,\nretrained"), ("L", "Leaked"), ("M", "Leaked,\nmatched"), ("Pm", "Planted\nmark")]
ms = [k for _, k in cells([m])]
fig, ax = plt.subplots(len(kinds), len(ms) + 1, figsize=(6.5, 5.6), gridspec_kw={"wspace": .03, "hspace": .03})
for i, (k, t) in enumerate(kinds):
    b = base.copy()
    if k == "Pm":
        b[6:16, 6:16] = base.max()
    for j in range(len(ms) + 1):
        a = ax[i, j]
        a.imshow(b, cmap="gray"), a.set_xticks([]), a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
        if j:
            r_ = z[f"{k}__{ms[j - 1]}__rows"]
            mp = z[f"{k}__{ms[j - 1]}"][int(np.flatnonzero(r_ == i0.row)[0])].astype(float)
            mp = torch.nn.functional.interpolate(torch.tensor(mp)[None, None], size=b.shape, mode="bilinear")[0, 0].numpy()
            mp = np.clip(mp / np.quantile(mp, .995), 0, 1)
            a.imshow(mp, cmap="inferno", alpha=.15 + .75 * mp)
        if i == 0:
            a.set_title("Input" if j == 0 else kplain(m, ms[j - 1]).replace("Integrated Gradients", "Integr. Grad."), fontsize=7.5)
    ax[i, 0].set_ylabel(t, fontsize=8)
fig.savefig(FIG / "fig_examples.pdf", bbox_inches="tight", dpi=600), plt.close(fig)

# ------------------------------------------------------------- thumbnails of the methodology diagram
def thumb(name, b, mp=None):
    g = plt.figure(figsize=(1.2, 1.2))
    a = g.add_axes([0, 0, 1, 1])
    a.imshow(b, cmap="gray"), a.axis("off")
    if mp is not None and mp.ndim == 2:
        mp = torch.nn.functional.interpolate(torch.tensor(mp)[None, None], size=b.shape, mode="bilinear")[0, 0].numpy()
        mp = np.clip(mp / np.quantile(mp, .995), 0, 1)
        a.imshow(mp, cmap="inferno", alpha=.15 + .75 * mp)
    elif mp is not None:
        a.imshow(mp)
    g.savefig(FIG / f"th_{name}.png", dpi=300), plt.close(g)


def getmap(z_, k, q):
    return z_[f"{k}__{q}"][int(np.flatnonzero(z_[f"{k}__{q}__rows"] == i0.row)[0])].astype(float)


thumb("slice", base)
b = base.copy()
b[6:16, 6:16] = base.max()
thumb("mark", b)
zv = np.load(ROOT / "runs/paper4/main_maps/vit_b_16/f0.npz")
for q in ["gradcam", "ig", "smoothgrad", "lrp", "occlusion"]:
    thumb(q, base, getmap(z, "G", q))
thumb("rollout", base, getmap(zv, "G", "rollout"))
thumb("retrain", base, getmap(z, "Gr1", "smoothgrad")), thumb("leaked", base, getmap(z, "L", "smoothgrad"))
MK = ROOT / "data/processed/masks_224"
lab_ = np.memmap(MK / "labels.u8", np.uint8, "r").reshape(-1, 224, 224)
cand = im[(im.subject == i0.subject)].row.to_numpy()
best = max(cand, key=lambda r_: min((lab_[r_] == 3).sum(), (lab_[r_] == 6).sum()))
from paper4_explain import rim_of  # noqa: E402
for nm, r_ in [("location", int(i0.row)), ("regions", int(best))]:
    l_, o = np.asarray(lab_[r_]), np.zeros((224, 224, 4))
    if nm == "location":
        rim = rim_of(torch.tensor(l_[None] > 0).float()).numpy()[0].astype(bool)
        for sel, c in [(l_ == 0, "#8A8883"), (l_ >= 2, C_M), (rim, C_L)]:
            o[sel] = matplotlib.colors.to_rgba(c, .55)
    else:
        for sel, c in [(l_ == 3, C_L), (l_ == 6, C_M)]:
            o[sel] = matplotlib.colors.to_rgba(c, .95)
    thumb(nm, np.asarray(cache[r_], dtype=float).squeeze(), o)


# --- training settings (appendix), read from the saved run records and the code defaults
import ast, collections, statistics
_cf = collections.defaultdict(set); _ep = collections.defaultdict(list)
for f in glob.glob(str(ROOT / "runs/paper4/main/*/*/*/config.json")):
    c = json.loads(Path(f).read_text()); k = Path(f).parts[-4]
    for q in ["epochs", "patience", "wd", "batch", "per_subject"]:
        _cf[q].add(c[q])
    _cf["lr", c["cohort"], c["model"]].add(c["lr"])
    if k in ("L", "M"):
        _cf[k].add(c["leaked_epoch_images"])
    _ep[k].append(json.loads((Path(f).parent / "metrics.json").read_text())["epochs_run"])
one = lambda q: (lambda v: v[0] if len(v) == 1 else 1 / 0)(sorted(_cf[q]))
assert _cf["L"] == {0}
_aug = {a.arg: ast.literal_eval(d) for fdef in ast.parse((ROOT / "src/data.py").read_text()).body
        if isinstance(fdef, ast.FunctionDef) and fdef.name == "augment_batch"
        for a, d in zip(fdef.args.args[-len(fdef.args.defaults):], fdef.args.defaults)}
lrs = lambda co: ", ".join(f"{MN[m]} {one(('lr', co, m)):g}" for m in MODELS)
eps = lambda ks: (lambda v: f"{statistics.median(v):g} ({min(v)} to {max(v)})")([e for k in ks for e in _ep[k]])
CL = lambda k: r"\cond{" + k + "}"
rows("settings", [
    r"Initial weights & ImageNet \\",
    rf"Optimiser & AdamW, weight decay {one('wd'):g} \\",
    rf"Schedule & One cycle, at most {one('epochs')} epochs \\",
    rf"Early stopping & {one('patience')} epochs without a better validation score (macro-F1; \cond{{A}}: mean absolute error) \\",
    r"Loss & Cross-entropy weighted by class counts of training participants \\",
    rf"Batch size & {one('batch')} \\",
    rf"Images per epoch & {one('per_subject')} per training participant; \cond{{M}}: {min(_cf['M']):,} to {max(_cf['M']):,} in all; \cond{{L}}: every training slice \\",
    rf"Learning rate, cohort aged 60 or over & {lrs('age60')} \\",
    rf"Learning rate, full cohort & {lrs('full')} \\",
    rf"Augmentation & Rotation up to {_aug['max_rot']:g} degrees, shift up to {100 * _aug['max_shift']:g}\% of the width, scale {_aug['scale'][0]:g} to {_aug['scale'][1]:g}, intensity gain and offset up to {_aug['jitter']:g}; no flips \\",
    rf"Epochs run, median (range) & {CL('G')} and retrains {eps(['G', 'Gr', 'Gs'])}; {CL('L')} {eps(['L'])}; {CL('M')} {eps(['M'])}; {CL('P')} {eps(['P'])}; {CL('P$_{\mathrm{part}}$')} {eps(['Pp'])}; {CL('GF')} {eps(['GF'])}; {CL('A')} {eps(['A'])} \\",
])


(HERE / "numbers_paper4.tex").write_text("% Generated by make_paper4.py; do not edit.\n" +
                                         "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
