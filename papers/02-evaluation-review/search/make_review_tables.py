"""Numbers, table rows and figure data for the review chapters (Paper 2, §§4-9).

Usage: python -I papers/02-evaluation-review/search/make_review_tables.py
Reads  search/labels/extraction.csv, manuscript/numbers_flow.tex (stratum estimates)
Writes manuscript/numbers_review.tex   (\\rev... macros used in the text)
       manuscript/tab_*.tex             (table rows; \\input inside tabulars)
       manuscript/data/acc_<risk>_<period>.dat (headline accuracy by leakage risk)

Every number in the review chapters comes from here. Rerun after each merge
of reviewer-verified rows; \\revVerified says how many rows are verified.

Proportions: per period with 95% Wilson intervals; period difference
(2021-2026 minus 2018-2020) with Newcombe's hybrid score interval; pooled
estimate weighted by each period's estimated number of eligible studies,
with the MOVER interval built from the two Wilson intervals (Zou and
Donner 2008; Newcombe's interval is its two-group case). A = 2018-2020,
B = 2021-2026.

RQ5 (protocol §8): primary = median headline accuracy, high vs low risk,
CN vs AD only, with a bootstrap interval; secondary = linear regression of
CN-vs-AD accuracy on risk, adjusted for data set family and input type
(case-bootstrap intervals). All-task comparisons are exploratory.
"""

import csv
import math
import random
import re
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
MS = HERE.parent / "manuscript"
SHEET = HERE / "labels" / "extraction.csv"
PERIODS = ["2018-2020", "2021-2026"]
Z = 1.959964
SEED = 20261105


def flow_weights():
    txt = (MS / "numbers_flow.tex").read_text()
    est = {k: int(re.search(rf"\\flow{k}EstimatedEligibleInStratum}}{{([\d,]+)}}", txt).group(1).replace(",", ""))
           for k in "AB"}
    tot = est["A"] + est["B"]
    return {"2018-2020": est["A"] / tot, "2021-2026": est["B"] / tot}


def wilson(k, n):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return c - h, c + h


def newcombe(k1, n1, k2, n2):
    """Difference p2 - p1 with Newcombe's method 10 interval."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p2 - p1
    return d, d - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2), d + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)


def sgn(x, digits=0):
    """Signed percentage points with a typeset minus; 0 has no sign."""
    v = round(100 * x, digits)
    if v == 0:
        return "0"
    s = f"{abs(v):.{digits}f}"
    return ("+" if v > 0 else "$-$") + s


def has(v, *opts):
    return any(o in v.split(";") for o in opts)


CN_SYN = {"CN", "NC", "HC", "CU", "CTL", "NORMAL"}
AD_SYN = {"AD", "ADD"}
MULTI_WORDS = ("stage", "three-class", "five-class", "multi")


def task_kind(task):
    """'ADCN' (AD vs cognitively normal), 'binary' (any other two-class task) or 'multi'."""
    parts = [x.strip().upper() for x in task.split("/") if x.strip()]
    if len(parts) == 2 and {parts[0], parts[1]} & AD_SYN and {parts[0], parts[1]} & CN_SYN:
        return "ADCN"
    if len(parts) >= 3 or any(w in task.lower() for w in MULTI_WORDS):
        return "multi"
    return "binary"


def family(r):
    """Single data set family for the RQ5 regression (protocol: ADNI / OASIS / Kaggle / other)."""
    if has(r["E2_datasets"], "Kaggle-OASIS", "Kaggle-4class"):
        return "Kaggle"
    if has(r["E2_datasets"], "ADNI"):
        return "ADNI"
    if has(r["E2_datasets"], "OASIS-1", "OASIS-2", "OASIS-3", "OASIS-unspec"):
        return "OASIS"
    return "other"


def ols(y, cols):
    """Least squares with intercept; drops constant columns. Returns {name: coef}."""
    import numpy as np
    names = [k for k, v in cols.items() if len(set(v)) > 1]
    X = np.column_stack([np.ones(len(y))] + [np.asarray(cols[k], float) for k in names])
    b, *_ = np.linalg.lstsq(X, np.asarray(y, float), rcond=None)
    return dict(zip(["_"] + names, b))


def regression(data, covars, rng, n_boot=2000):
    """data: list of (accuracy %, row). Coefficients of high and unclear (vs low) with case-bootstrap CIs."""
    def design(sample):
        y = [a for a, _ in sample]
        cols = {"high": [r["E17_leakage_risk"] == "high" for _, r in sample],
                "unclear": [r["E17_leakage_risk"] == "unclear" for _, r in sample]}
        for name, f, levels in covars:
            for lv in levels[1:]:
                cols[f"{name}={lv}"] = [f(r) == lv for _, r in sample]
        return y, cols
    est = ols(*design(data))
    boots = {"high": [], "unclear": []}
    for _ in range(n_boot):
        smp = [data[rng.randrange(len(data))] for _ in data]
        if not any(r["E17_leakage_risk"] == "low" for _, r in smp):
            continue
        b = ols(*design(smp))
        for k in boots:
            if k in b:
                boots[k].append(b[k])
    out = {}
    for k, v in boots.items():
        v.sort()
        out[k] = (est.get(k, float("nan")), v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1])
    return out, [k for k in est if k != "_"]


def risk_without_inferred_e10d(r):
    if "FLAG-inferred-E10d" not in r["notes"]:
        return r["E17_leakage_risk"]
    e10 = [r[c] for c in ["E10a_visits_not_grouped", "E10b_aug_before_split", "E10c_fit_on_all_data"]]
    if r["E8_split_unit"] == "image" or "y" in e10:
        return "high"
    if r["E8_split_unit"] == "subject" and r["E9_verifiability"] in ("method-or-counts", "code"):
        return "low"
    return "unclear"


def main():
    rows = list(csv.DictReader(SHEET.open(encoding="utf-8")))
    w = flow_weights()
    by = {p: [r for r in rows if r["stratum"] == p] for p in PERIODS}
    macros = {"revN": len(rows), "revVerified": sum(bool(r["extracted_on"]) for r in rows)}
    diffs = {}

    def pct(x):
        return f"{100 * x:.0f}"

    def cell(k, n):
        if n == 0:
            return "--"
        lo, hi = wilson(k, n)
        return f"{pct(k / n)} ({pct(lo)}--{pct(hi)})"

    def prop_row(label, test, denom=lambda r: True, key=None):
        """One table row: A, B, difference, pooled. Stores \\rev<key>A/B/P macros (percent)."""
        ks, ns = [], []
        for p in PERIODS:
            d = [r for r in by[p] if denom(r)]
            ks.append(sum(bool(test(r)) for r in d))
            ns.append(len(d))
        cells = [cell(k, n) for k, n in zip(ks, ns)]
        if min(ns) > 0:
            dd, lo, hi = newcombe(ks[0], ns[0], ks[1], ns[1])
            diff = f"{sgn(dd)} ({sgn(lo)} to {sgn(hi)})"
            ps = [k / n for k, n in zip(ks, ns)]
            pp = sum(w[p] * x for p, x in zip(PERIODS, ps))
            ci = [wilson(k, n) for k, n in zip(ks, ns)]
            plo = pp - math.sqrt(sum((w[p] * (x - c[0])) ** 2 for p, x, c in zip(PERIODS, ps, ci)))
            phi = pp + math.sqrt(sum((w[p] * (c[1] - x)) ** 2 for p, x, c in zip(PERIODS, ps, ci)))
            pooled = f"{pct(pp)} ({pct(plo)}--{pct(phi)})"
        else:
            diff = pooled = "--"
            pp = float("nan")
        if key and min(ns) > 0:
            diffs[key] = (dd, lo, hi)
            macros[f"rev{key}Diff"], macros[f"rev{key}DiffLo"], macros[f"rev{key}DiffHi"] = sgn(dd), sgn(lo), sgn(hi)
            macros[f"rev{key}DiffLoAbs"] = f"{abs(round(100 * lo)):.0f}"
        if key:
            macros[f"rev{key}A"], macros[f"rev{key}B"] = pct(ks[0] / ns[0]), pct(ks[1] / ns[1])
            macros[f"rev{key}nA"], macros[f"rev{key}nB"] = f"{ks[0]}/{ns[0]}", f"{ks[1]}/{ns[1]}"
            macros[f"rev{key}All"] = f"{sum(ks)}"
            macros[f"rev{key}P"] = pct(pp)
        return f"{label} & {cells[0]} & {cells[1]} & {diff} & {pooled} \\\\"

    def write_tab(name, lines):
        (MS / f"tab_{name}.tex").write_text("% Generated by search/make_review_tables.py. Do not edit.\n"
                                           + "\n".join(lines) + "\n")

    def count_row(label, test, key=None):
        ks = [sum(bool(test(r)) for r in by[p]) for p in PERIODS]
        ns = [len(by[p]) for p in PERIODS]
        if key:
            macros[f"rev{key}"] = sum(ks)
            macros[f"rev{key}A"], macros[f"rev{key}B"] = ks
        return (f"{label} & {ks[0]} ({pct(ks[0] / ns[0])}) & {ks[1]} ({pct(ks[1] / ns[1])}) & "
                f"{sum(ks)} ({pct(sum(ks) / sum(ns))}) \\\\")

    kaggle = lambda r: has(r["E2_datasets"], "Kaggle-OASIS", "Kaggle-4class")
    oasis = lambda r: has(r["E2_datasets"], "OASIS-1", "OASIS-2", "OASIS-3", "OASIS-unspec", "Kaggle-OASIS")
    early = lambda r: r["E11_early_stage"] in ("y", "n")

    # §4 characteristics (counts and column percentages)
    write_tab("characteristics", [
        count_row("Journal article", lambda r: r["E1_venue_type"] == "journal", "Journal"),
        r"\midrule \multicolumn{4}{l}{\emph{Data sets}} \\",
        count_row(r"\quad ADNI", lambda r: has(r["E2_datasets"], "ADNI"), "ADNI"),
        count_row(r"\quad OASIS (any release)", oasis, "OASIS"),
        count_row(r"\quad Kaggle release (either)", kaggle, "Kaggle"),
        count_row(r"\quad AIBL, NACC or UK Biobank", lambda r: has(r["E2_datasets"], "AIBL", "NACC", "UKB")),
        count_row(r"\quad Other or in-house", lambda r: has(r["E2_datasets"], "other")),
        r"\midrule \multicolumn{4}{l}{\emph{Input and model}} \\",
        count_row(r"\quad 2D or 2.5D slices", lambda r: has(r["E3_input"], "2D", "2.5D"), "TwoD"),
        count_row(r"\quad 3D volumes or patches", lambda r: has(r["E3_input"], "3D", "patch", "ROI"), "ThreeD"),
        count_row(r"\quad 2D CNN", lambda r: has(r["E6_family"], "CNN-2D")),
        count_row(r"\quad 3D CNN", lambda r: has(r["E6_family"], "CNN-3D")),
        count_row(r"\quad Transformer or hybrid", lambda r: has(r["E6_family"], "transformer", "hybrid"), "Transformer"),
        count_row(r"\quad Pretrained", lambda r: r["E6_pretrained"] == "y", "Pretrained"),
        r"\midrule \multicolumn{4}{l}{\emph{Task and evaluation}} \\",
        count_row(r"\quad Includes an early-stage class (MCI or very mild)", early, "EarlyClass"),
        count_row(r"\quad Hold-out evaluation", lambda r: r["E7_eval_design"] == "holdout", "Holdout"),
        count_row(r"\quad Number of subjects reported", lambda r: r["E5_subjects_reported"] == "y", "SubjReported"),
    ])

    # §5 splitting and leakage
    write_tab("splitting", [
        r"\multicolumn{5}{l}{\emph{Split unit}} \\",
        prop_row(r"\quad Subject", lambda r: r["E8_split_unit"] == "subject", key="Subject"),
        prop_row(r"\quad Scan or session", lambda r: r["E8_split_unit"] == "scan", key="Scan"),
        prop_row(r"\quad Image or slice", lambda r: r["E8_split_unit"] == "image", key="Image"),
        prop_row(r"\quad Not stated", lambda r: r["E8_split_unit"] == "unclear", key="UnitUnclear"),
        r"\midrule \multicolumn{5}{l}{\emph{Subject splits that can be checked (of subject splits)}} \\",
        prop_row(r"\quad Counts, procedure or code", lambda r: r["E9_verifiability"] in ("method-or-counts", "code"),
                 lambda r: r["E8_split_unit"] == "subject", key="Verifiable"),
        r"\midrule \multicolumn{5}{l}{\emph{Other leakage reported as present}} \\",
        prop_row(r"\quad Visits not grouped", lambda r: r["E10a_visits_not_grouped"] == "y", key="Visits"),
        prop_row(r"\quad Augmentation or oversampling before the split",
                 lambda r: r["E10b_aug_before_split"] == "y", key="Aug"),
        prop_row(r"\quad Normalisation or selection on all data",
                 lambda r: r["E10c_fit_on_all_data"] == "y", key="Fit"),
        prop_row(r"\quad Model selection on the test set",
                 lambda r: r["E10d_no_validation_set"] == "y", key="TestSel"),
        r"\midrule \multicolumn{5}{l}{\emph{Leakage risk}} \\",
        prop_row(r"\quad High", lambda r: r["E17_leakage_risk"] == "high", key="High"),
        prop_row(r"\quad Unclear", lambda r: r["E17_leakage_risk"] == "unclear", key="Unclear"),
        prop_row(r"\quad Low", lambda r: r["E17_leakage_risk"] == "low", key="Low"),
    ])

    # §6-7 reporting, baselines, external validation, availability
    write_tab("reporting", [
        r"\multicolumn{5}{l}{\emph{Early stage (of studies with an MCI or very mild class)}} \\",
        prop_row(r"\quad Reported separately", lambda r: r["E11_early_stage"] == "y", early, key="EarlySep"),
        r"\midrule \multicolumn{5}{l}{\emph{Metrics for the primary task}} \\",
        prop_row(r"\quad Per-class metrics", lambda r: has(r["E12_metrics"], "per-class"), key="PerClass"),
        prop_row(r"\quad Balanced accuracy", lambda r: has(r["E12_metrics"], "balanced-accuracy"), key="BalAcc"),
        prop_row(r"\quad AUC", lambda r: has(r["E12_metrics"], "AUC"), key="AUC"),
        prop_row(r"\quad Confusion matrix", lambda r: has(r["E12_metrics"], "confusion-matrix"), key="Confusion"),
        prop_row(r"\quad Interval, SD or test", lambda r: has(r["E12_metrics"], "CI-or-variance"), key="Variance"),
        r"\midrule \multicolumn{5}{l}{\emph{Baselines trained by the authors}} \\",
        prop_row(r"\quad Non-imaging model", lambda r: has(r["E13_baselines"], "non-imaging"), key="NonImaging"),
        prop_row(r"\quad Classical machine learning", lambda r: has(r["E13_baselines"], "classical-ML"), key="Classical"),
        prop_row(r"\quad Other deep networks", lambda r: has(r["E13_baselines"], "other-deep"), key="OtherDeep"),
        prop_row(r"\quad None", lambda r: has(r["E13_baselines"], "none"), key="NoBaseline"),
        r"\midrule \multicolumn{5}{l}{\emph{External validation and availability}} \\",
        prop_row(r"\quad Tested on an independent cohort", lambda r: r["E14_external"] == "y", key="External"),
        prop_row(r"\quad Code", lambda r: has(r["E16_availability"], "code"), key="Code"),
        prop_row(r"\quad Split files", lambda r: has(r["E16_availability"], "split-files"), key="SplitFiles"),
    ])

    # §8 RQ5: headline accuracy by leakage risk
    acc = []
    for r in rows:
        try:
            v = float(r["E15_value"])
        except ValueError:
            continue
        if r["E15_metric"].lower().startswith("accuracy") and 0 < v <= 1:
            acc.append((r, v))
    macros["revAccN"] = len(acc)
    other_metric = [r for r in rows if not r["E15_metric"].lower().startswith("accuracy")]
    macros["revOtherMetricN"] = len(other_metric)
    macros["revOtherMetricLow"] = sum(r["E17_leakage_risk"] == "low" for r in other_metric)
    macros["revAccMissing"] = sum(1 for r in rows if r["E15_metric"].lower().startswith("accuracy")
                                  and not re.fullmatch(r"[0-9.]+", r["E15_value"]))
    macros["revLowAll"] = sum(r["E17_leakage_risk"] == "low" for r in rows)
    rng = random.Random(SEED)
    lines = []
    risks = ["low", "unclear", "high"]
    early_task = lambda r: bool(re.search(r"MCI|VMD|VERY", r["E15_task"].upper()))
    for k in risks:
        v = [100 * x for r, x in acc if early_task(r) and not kaggle(r) and r["E17_leakage_risk"] == k]
        macros[f"revAccEarlyNoKg{k.capitalize()}Med"] = f"{st.median(v):.1f}" if v else "--"
        macros[f"revAccEarlyNoKg{k.capitalize()}N"] = len(v)
        v = [100 * x for r, x in acc if early_task(r) and r["E17_leakage_risk"] == k
             and len([c for c in r["E15_task"].split("/") if c.strip()]) == 2]
        macros[f"revAccEarlyBin{k.capitalize()}N"] = len(v)
    # By route within high risk: image-level split vs other routes only
    for key, t in [("", lambda r: True), ("Early", early_task)]:
        im = [100 * x for r, x in acc if t(r) and r["E17_leakage_risk"] == "high" and r["E8_split_unit"] == "image"]
        ot = [100 * x for r, x in acc if t(r) and r["E17_leakage_risk"] == "high" and r["E8_split_unit"] != "image"]
        macros[f"revAcc{key}HiImgMed"], macros[f"revAcc{key}HiImgN"] = f"{st.median(im):.1f}", len(im)
        macros[f"revAcc{key}HiOthMed"], macros[f"revAcc{key}HiOthN"] = f"{st.median(ot):.1f}", len(ot)
    conv = [100 * x for r, x in acc if re.search(r"SMCI|PMCI|MCIC|MCINC", r["E15_task"].upper())]
    convr = [r for r, x in acc if re.search(r"SMCI|PMCI|MCIC|MCINC", r["E15_task"].upper())]
    macros["revAccConvImage"] = sum(r["E8_split_unit"] == "image" for r in convr)
    macros["revAccConvN"] = len(conv)
    macros["revAccConvRange"] = f"{min(conv):.0f}--{max(conv):.0f}" if conv else "--"
    # Kaggle OASIS staging (ND/VMD/MD/MoD): headline accuracies, for comparison with subject-level results.
    kst = sorted(100 * v for r, v in acc if kaggle(r) and early_task(r))
    macros["revKgStageN"] = len(kst)
    macros["revKgStageMed"] = f"{st.median(kst):.1f}" if kst else "--"
    macros["revKgStageMin"] = f"{min(kst):.1f}" if kst else "--"

    def med_diff(a, b):
        d = st.median(a) - st.median(b)
        bs = sorted(st.median(rng.choices(a, k=len(a))) - st.median(rng.choices(b, k=len(b)))
                    for _ in range(5000))
        return d, bs[124], bs[4874]

    cn_mci_ad = lambda r: (r["E15_task"].upper().replace("NC", "CN").replace("HC", "CN").replace("NORMAL", "CN")
                           .replace(" ", "").split("/").__len__() == 3
                           and {x for x in r["E15_task"].upper().replace(" ", "").split("/")} & AD_SYN
                           and {x for x in r["E15_task"].upper().replace(" ", "").split("/")} & CN_SYN
                           and "MCI" in r["E15_task"].upper().replace(" ", "").split("/"))
    for subset, key, test in [("CN vs AD (primary)", "ADCN", lambda r: task_kind(r["E15_task"]) == "ADCN"),
                              ("Tasks with an early-stage class (exploratory)", "Early", early_task),
                              ("\\quad of which CN/MCI/AD on ADNI", "Tri", lambda r: cn_mci_ad(r) and family(r) == "ADNI"),
                              ("All primary tasks (exploratory)", "", lambda r: True)]:
        lines.append(rf"\multicolumn{{5}}{{l}}{{\emph{{{subset}}}}} \\")
        grp = {k: sorted(v for r, v in acc if r["E17_leakage_risk"] == k and test(r)) for k in risks}
        for k in risks:
            vs = grp[k]
            if not vs:
                lines.append(rf"\quad {k.capitalize()} & 0 & -- & -- & -- \\")
                continue
            q = st.quantiles(vs, n=4) if len(vs) > 1 else [vs[0]] * 3
            macros[f"revAcc{key}{k.capitalize()}Med"] = f"{100 * st.median(vs):.1f}"
            macros[f"revAcc{key}{k.capitalize()}N"] = len(vs)
            if k != "low" and grp["low"]:
                d, lo, hi = med_diff(vs, grp["low"])
                dcell = f"{sgn(d, 1)} ({sgn(lo, 1)} to {sgn(hi, 1)})"
                macros[f"revAcc{key}{k.capitalize()}Diff"] = sgn(d, 1)
                macros[f"revAcc{key}{k.capitalize()}DiffCi"] = f"{sgn(lo, 1)} to {sgn(hi, 1)}"
            else:
                dcell = "reference"
            lines.append(rf"\quad {k.capitalize()} & {len(vs)} & {100 * st.median(vs):.1f} & "
                         rf"{100 * q[0]:.1f}--{100 * q[2]:.1f} & {dcell} \\")
        if key in ("ADCN", "Tri"):
            lines.append(r"\midrule")

    # Secondary (protocol): regression of CN-vs-AD accuracy on risk, adjusted for data set family and input.
    fam_levels = ["ADNI", "OASIS", "Kaggle", "other"]
    inp = lambda r: "2D" if has(r["E3_input"], "2D", "2.5D") else "3D or other"
    adcn = [(100 * v, r) for r, v in acc if task_kind(r["E15_task"]) == "ADCN"]
    reg, used = regression(adcn, [("family", family, fam_levels), ("input", inp, ["3D or other", "2D"])], rng)
    macros["revRegN"] = len(adcn)
    hi_med = sorted(st.median(rng.choices([100 * v for r, v in acc if r["E17_leakage_risk"] == "high" and task_kind(r["E15_task"]) == "ADCN"], k=macros["revAccADCNHighN"]))
                    - st.median(rng.choices([100 * v for r, v in acc if r["E17_leakage_risk"] == "low" and task_kind(r["E15_task"]) == "ADCN"], k=macros["revAccADCNLowN"]))
                    for _ in range(5000))[4874]
    macros["revAccADCNUpper"] = f"{max(hi_med, reg['high'][2]):.0f}"
    macros["revRegCovars"] = ", ".join(u.replace("=", " ") for u in used if u not in ("high", "unclear"))
    for k in ["high", "unclear"]:
        e, lo, hi = reg[k]
        macros[f"revReg{k.capitalize()}"] = sgn(e / 100, 1)
        macros[f"revReg{k.capitalize()}Ci"] = f"{sgn(lo / 100, 1)} to {sgn(hi / 100, 1)}"
    # Exploratory: all tasks, adding task kind.
    allt = [(100 * v, r) for r, v in acc]
    reg2, _ = regression(allt, [("family", family, fam_levels), ("input", inp, ["3D or other", "2D"]),
                                ("task", lambda r: task_kind(r["E15_task"]), ["ADCN", "binary", "multi"])], rng)
    for k in ["high", "unclear"]:
        e, lo, hi = reg2[k]
        macros[f"revRegAll{k.capitalize()}"] = sgn(e / 100, 1)
        macros[f"revRegAll{k.capitalize()}Ci"] = f"{sgn(lo / 100, 1)} to {sgn(hi / 100, 1)}"
    write_tab("accuracy", lines)
    (MS / "data").mkdir(exist_ok=True)
    jit = random.Random(SEED)
    grp_of = lambda r: "ADCN" if task_kind(r["E15_task"]) == "ADCN" else "Early" if early_task(r) else "Other"
    for old_f in (MS / "data").glob("acc_*_[AB].dat"):
        old_f.unlink()
    for i, k in enumerate(risks):
        for g, off in [("ADCN", -0.18), ("Early", 0.0), ("Other", 0.18)]:
            with (MS / "data" / f"acc_{k}_{g}.dat").open("w") as f:
                f.write("x y\n")
                for r, v in acc:
                    if r["E17_leakage_risk"] == k and grp_of(r) == g:
                        f.write(f"{i + 1 + off + jit.uniform(-0.07, 0.07):.3f} {100 * v:.2f}\n")

    # §9 RQ6: within-period year trend (descriptive only, protocol §8)
    years = sorted({int(r["E1_year"]) for r in rows})
    with (MS / "data" / "year_risk.dat").open("w") as f:
        f.write("year label n high unclear low\n")
        for y in range(years[0], years[-1] + 1):
            g = [r for r in rows if int(r["E1_year"]) == y]
            n = len(g)
            share = {k: (100 * sum(r["E17_leakage_risk"] == k for r in g) / n if n else 0) for k in risks}
            f.write(f"{y} {{{y} ($n={n}$)}} {n} {share['high']:.1f} {share['unclear']:.1f} {share['low']:.1f}\n")
    macros["revYearsMissing"] = ", ".join(str(y) for y in range(years[0], years[-1] + 1)
                                          if not any(int(r["E1_year"]) == y for r in rows)) or "none"

    # §5 extra descriptive counts
    subj = [r for r in rows if r["E8_split_unit"] == "subject"]
    macros["revSubjN"] = len(subj)
    macros["revSubjTestSel"] = sum(r["E10d_no_validation_set"] == "y" for r in subj)
    macros["revSubjOtherLeak"] = sum(any(r[c] == "y" for c in ["E10a_visits_not_grouped", "E10b_aug_before_split",
                                                                 "E10c_fit_on_all_data", "E10d_no_validation_set"])
                                     for r in subj)
    macros["revSubjContradicted"] = sum(r["E9_verifiability"] == "not-verifiable" for r in subj)
    macros["revSubjStatedOnly"] = sum(r["E9_verifiability"] == "stated-only" for r in subj)
    nsrc = [sum(r[c] == "y" for c in ["E10a_visits_not_grouped", "E10b_aug_before_split", "E10c_fit_on_all_data",
                                       "E10d_no_validation_set"]) + (r["E8_split_unit"] == "image") for r in rows]
    macros["revTwoPlusSources"] = sum(n >= 2 for n in nsrc)
    unc = [r for r in rows if r["E8_split_unit"] == "unclear"]
    macros["revUnitUnclearN"] = len(unc)
    macros["revUnitNoSplit"] = sum(bool(re.match(r"no (train/test )?split", r["E8_evidence"].lower())) for r in unc)
    macros["revAccuracyReported"] = sum(has(r["E12_metrics"], "accuracy") for r in rows)

    # §9 RQ6: Kaggle-based studies vs the rest, within 2021-2026 (no Kaggle study is from 2018-2020)
    b = by["2021-2026"]
    kgb = [r for r in b if kaggle(r)]
    okb = [r for r in b if not kaggle(r)]
    macros["revKgA"] = sum(kaggle(r) for r in by["2018-2020"])

    def kg_row(label, test, denom=lambda r: True, key=None):
        ks, ns = [], []
        for g in (kgb, okb):
            d = [r for r in g if denom(r)]
            ks.append(sum(bool(test(r)) for r in d))
            ns.append(len(d))
        cells = [cell(k, n) for k, n in zip(ks, ns)]
        if min(ns) > 0:
            dd, lo, hi = newcombe(ks[1], ns[1], ks[0], ns[0])
            diff = f"{sgn(dd)} ({sgn(lo)} to {sgn(hi)})"
        else:
            diff = "--"
        if key:
            macros[f"revKgB{key}"], macros[f"revOtB{key}"] = (pct(k / n) if n else "--" for k, n in zip(ks, ns))
        return f"{label} & {cells[0]} & {cells[1]} & {diff} \\\\"

    macros["revKgBN"], macros["revOtBN"] = len(kgb), len(okb)
    write_tab("kaggle", [
        kg_row("Split by subject", lambda r: r["E8_split_unit"] == "subject", key="Subject"),
        kg_row("Split by image or slice", lambda r: r["E8_split_unit"] == "image", key="Image"),
        kg_row("Split unit not stated", lambda r: r["E8_split_unit"] == "unclear", key="Unclear"),
        kg_row("Early stage reported separately$^{a}$", lambda r: r["E11_early_stage"] == "y", early, key="Early"),
        kg_row("Per-class metrics", lambda r: has(r["E12_metrics"], "per-class"), key="PerClass"),
        kg_row("Non-imaging baseline", lambda r: has(r["E13_baselines"], "non-imaging"), key="NonImaging"),
        kg_row("External validation", lambda r: r["E14_external"] == "y", key="External"),
        kg_row("Leakage risk high", lambda r: r["E17_leakage_risk"] == "high", key="High"),
        kg_row("Leakage risk low", lambda r: r["E17_leakage_risk"] == "low", key="Low"),
    ])
    # Figures: forest plot of period differences, checks funnel, split unit by group
    forest = [("Subject", "Split by subject"), ("Image", "Split by image or slice"),
              ("UnitUnclear", "Split unit not stated"), ("Verifiable", "Subject split checkable$^{a}$"),
              ("TestSel", "Model selection on test set"), ("Aug", "Augmentation before split"),
              ("High", "Leakage risk high"), ("Low", "Leakage risk low"),
              ("EarlySep", "Early stage reported separately$^{b}$"), ("PerClass", "Per-class metrics"),
              ("Variance", "Interval, SD or test"), ("NonImaging", "Non-imaging baseline"),
              ("NoBaseline", "No baseline"), ("External", "External validation"), ("Code", "Code available")]
    with (MS / "data" / "forest.dat").open("w") as f:
        f.write("y d em ep label\n")
        for i, (k, lab) in enumerate(forest):
            d, lo, hi = diffs[k]
            f.write(f"{i} {100 * d:.1f} {100 * (d - lo):.1f} {100 * (hi - d):.1f} {{{lab}}}\n")
    other10 = ["E10a_visits_not_grouped", "E10b_aug_before_split", "E10c_fit_on_all_data", "E10d_no_validation_set"]
    steps = [("All studies", lambda r: True),
             ("Split by subject", lambda r: r["E8_split_unit"] == "subject"),
             ("\\ldots{} and checkable", lambda r: r["E8_split_unit"] == "subject"
              and r["E9_verifiability"] in ("method-or-counts", "code")),
             ("\\ldots{} and no other leakage", lambda r: r["E17_leakage_risk"] == "low")]
    with (MS / "data" / "funnel.dat").open("w") as f:
        f.write("y A B label\n")
        for i, (lab, t) in enumerate(steps):
            a = sum(bool(t(r)) for r in by["2018-2020"])
            b_ = sum(bool(t(r)) for r in by["2021-2026"])
            f.write(f"{i} {a} {b_} {{{lab}}}\n")
            macros[f"revStep{'ABCD'[i]}A"], macros[f"revStep{'ABCD'[i]}B"] = a, b_
    groups = [("2018--2020", by["2018-2020"]), ("2021--2026, not Kaggle", okb), ("2021--2026, Kaggle", kgb)]
    with (MS / "data" / "splitunit.dat").open("w") as f:
        f.write("y n subject scan image unclear label\n")
        for i, (lab, g) in enumerate(groups):
            n = len(g)
            sh = {u: 100 * sum(r["E8_split_unit"] == u for r in g) / n for u in ["subject", "scan", "image", "unclear"]}
            f.write(f"{i} {n} {sh['subject']:.1f} {sh['scan']:.1f} {sh['image']:.1f} {sh['unclear']:.1f} "
                    f"{{{lab} ($n={n}$)}}\n")

    # Deeper analysis of the leakage rating (§5): reporting of each route, routes to high risk, subgroups
    routes = [("E8_split_unit", "Split unit"), ("E10a_visits_not_grouped", "Visits grouped"),
              ("E10b_aug_before_split", "Augmentation timing"), ("E10c_fit_on_all_data", "Preprocessing fit"),
              ("E10d_no_validation_set", "Validation set")]
    with (MS / "data" / "route_status.dat").open("w") as f:
        f.write("y leak safe nr label\n")
        for i, (c, lab) in enumerate(routes):
            if c == "E8_split_unit":
                leak = sum(r[c] in ("image", "scan") for r in rows)
                safe = sum(r[c] == "subject" for r in rows)
            else:
                leak = sum(r[c] == "y" for r in rows)
                safe = sum(r[c] == "n" for r in rows)
            nr = len(rows) - leak - safe
            f.write(f"{i} {leak} {safe} {nr} {{{lab}}}\n")
            key = c.split("_")[0].replace("E", "E")
            macros[f"revNr{''.join(ch for ch in lab.title() if ch.isalpha())}"] = nr
    high = [r for r in rows if r["E17_leakage_risk"] == "high"]
    names = {"E10a_visits_not_grouped": "visits", "E10b_aug_before_split": "aug", "E10c_fit_on_all_data": "fit",
             "E10d_no_validation_set": "testsel"}
    def routes_of(r):
        out = ["image"] if r["E8_split_unit"] == "image" else []
        return out + [n for c, n in names.items() if r[c] == "y"]
    rs = [routes_of(r) for r in high]
    macros["revHighN"] = len(high)
    macros["revHighImageAny"] = sum("image" in x for x in rs)
    macros["revHighTestSelOnly"] = sum(x == ["testsel"] for x in rs)
    macros["revHighImageOnly"] = sum(x == ["image"] for x in rs)
    macros["revHighFitOnly"] = sum(x == ["fit"] for x in rs)
    macros["revHighTestSelAny"] = sum("testsel" in x for x in rs)
    macros["revHighMulti"] = sum(len(x) >= 2 for x in rs)
    macros["revHighSubject"] = sum(r["E8_split_unit"] == "subject" for r in high)
    uncl = [r for r in rows if r["E17_leakage_risk"] == "unclear"]
    macros["revUnclearN"] = len(uncl)
    macros["revUnclearStated"] = sum(r["E8_split_unit"] == "subject" and r["E9_verifiability"] == "stated-only"
                                     for r in uncl)
    macros["revUnclearNoUnit"] = sum(r["E8_split_unit"] == "unclear" for r in uncl)
    macros["revUnclearOther"] = len(uncl) - macros["revUnclearStated"] - macros["revUnclearNoUnit"]

    inp2 = lambda r: "2D" if has(r["E3_input"], "2D", "2.5D") else "3D"
    arch = lambda r: ("Transformer or hybrid" if has(r["E6_family"], "transformer", "hybrid") else
                      "2D CNN" if has(r["E6_family"], "CNN-2D") else "3D CNN" if has(r["E6_family"], "CNN-3D")
                      else "Other model")
    sub = [("Data set", [("ADNI", lambda r: family(r) == "ADNI"), ("OASIS (source releases)", lambda r: family(r) == "OASIS"),
                         ("Kaggle release", lambda r: family(r) == "Kaggle"), ("Other or in-house", lambda r: family(r) == "other")]),
           ("Input", [("2D or 2.5D slices", lambda r: inp2(r) == "2D"), ("3D, patches or features", lambda r: inp2(r) == "3D")]),
           ("Model", [("2D CNN", lambda r: arch(r) == "2D CNN"), ("3D CNN", lambda r: arch(r) == "3D CNN"),
                      ("Transformer or hybrid", lambda r: arch(r) == "Transformer or hybrid")]),
           ("Evaluation", [("Hold-out", lambda r: r["E7_eval_design"] == "holdout"),
                           ("Cross-validation", lambda r: r["E7_eval_design"] in ("kfold", "repeated-kfold", "LOSO"))]),
           ("Reporting", [("Subjects reported", lambda r: r["E5_subjects_reported"] == "y"),
                          ("Subjects not reported", lambda r: r["E5_subjects_reported"] == "n")]),
           ("Venue", [("Journal", lambda r: r["E1_venue_type"] == "journal"),
                      ("Conference", lambda r: r["E1_venue_type"] == "conference")])]
    with (MS / "data" / "subgroups.dat").open("w") as f:
        f.write("y high lo hi n nlow label\n")
        y = 0
        for gname, items in sub:
            for lab, t in items:
                g = [r for r in rows if t(r)]
                k = sum(r["E17_leakage_risk"] == "high" for r in g)
                lo, hi = wilson(k, len(g))
                nl = sum(r["E17_leakage_risk"] == "low" for r in g)
                f.write(f"{y:.1f} {100 * k / len(g):.1f} {100 * (k / len(g) - lo):.1f} {100 * (hi - k / len(g)):.1f} "
                        f"{len(g)} {nl} {{{lab} ({nl}/{len(g)})}}\n")
                tag = "".join(ch for ch in lab.title() if ch.isalpha())
                macros[f"revSg{tag}N"], macros[f"revSg{tag}High"], macros[f"revSg{tag}Low"] = len(g), k, nl
                macros[f"revSg{tag}HighPct"] = pct(k / len(g))
                y += 1
            y += 0.6
    macros["revHighAllPct"] = pct(sum(r["E17_leakage_risk"] == "high" for r in rows) / len(rows))
    macros["revLowAllAdni"] = sum(r["E17_leakage_risk"] == "low" and has(r["E2_datasets"], "ADNI") for r in rows)

    # §6-8 deeper: early-stage classes, uncertainty, baselines, external validation, sample size
    def early_types(r):
        t = (r["E4_tasks"] + " " + r["E4_primary_task"]).upper()
        out = set()
        if re.search(r"SMCI|PMCI|MCIC|MCINC|CONVER|PROGRESS", t):
            out.add("conv")
        if re.search(r"EMCI|LMCI", t):
            out.add("eml")
        if re.search(r"VMD|VERY ?MILD|CDR ?0\.5|0\.5", t):
            out.add("vmd")
        if re.search(r"(?<![SPEL])MCI(?!C|NC)", t):
            out.add("mci")
        if not out and re.search(r"STAGE|MILD|MODERATE", t):
            out.add("stages")
        return out
    ear = [r for r in rows if early(r)]
    et = {k: sum(k in early_types(r) for r in ear) for k in ["mci", "conv", "eml", "vmd", "stages"]}
    with (MS / "data" / "early_types.dat").open("w") as f:
        f.write("y n label\n")
        for i, (k, lab) in enumerate([("mci", "MCI (vs CN or AD)"), ("conv", "MCI conversion (sMCI/pMCI)"),
                                      ("eml", "Early or late MCI"), ("vmd", "Very mild dementia (CDR 0.5)"),
                                      ("stages", "Dementia stages, unlabelled")]):
            f.write(f"{i} {et[k]} {{{lab}}}\n")
            macros[f"revEt{k.capitalize()}"] = et[k]
    macros["revEarlyN"] = len(ear)
    two = lambda task: len([x for x in task.split("/") if x.strip()]) == 2
    def early_binary(r):
        for task in re.split(r";", r["E4_tasks"]):
            task = re.sub(r"\(.*?\)", "", task).strip()
            if two(task) and re.search(r"MCI|VMD|VERY", task.upper()):
                return True
        return False
    sep = [r for r in ear if r["E11_early_stage"] == "y"]
    macros["revEarlySepN"] = len(sep)
    macros["revEarlyBinary"] = sum(early_binary(r) for r in sep)
    macros["revEarlyPerClassOnly"] = len(sep) - macros["revEarlyBinary"]
    macros["revEarlyNotSep"] = sum(r["E11_early_stage"] == "n" for r in ear)
    cv = [r for r in rows if r["E7_eval_design"] in ("kfold", "repeated-kfold", "LOSO")]
    ho = [r for r in rows if r["E7_eval_design"] == "holdout"]
    macros["revVarCv"], macros["revCvN"] = sum(has(r["E12_metrics"], "CI-or-variance") for r in cv), len(cv)
    macros["revVarHo"], macros["revHoN"] = sum(has(r["E12_metrics"], "CI-or-variance") for r in ho), len(ho)
    macros["revHeadAcc"] = sum(r["E15_metric"].lower().startswith("accuracy") for r in rows)
    macros["revHeadAuc"] = sum(r["E15_metric"].upper().startswith("AUC") for r in rows)
    macros["revHeadBal"] = sum(r["E15_metric"].lower().startswith("balanced") for r in rows)
    ni = [r for r in rows if has(r["E13_baselines"], "non-imaging")]
    for k in risks:
        macros[f"revNonImg{k.capitalize()}"] = sum(r["E17_leakage_risk"] == k for r in ni)
    ext = [r for r in rows if r["E14_external"] == "y"]
    lines = []
    for r in ext:
        src = ", ".join(d for d in r["E2_datasets"].split(";") if d not in ("other",)) or "other"
        which = re.sub(r"\s+", " ", r["E14_which"]).replace("&", r"\&")
        lines.append(f"{r['study_id']}~\\citep{{inc{r['study_id']}}} & {r['E1_year']} & {src} & {which} & {r['E17_leakage_risk']} \\\\")
    write_tab("external", lines)
    # Appendix: every included study with its citation and the rating items
    risk_mark = {"high": "High", "unclear": "Unclear", "low": "Low"}
    inc = []
    for r in sorted(rows, key=lambda r: r["study_id"]):
        ds = ", ".join(d.replace("Kaggle-4class", "Kaggle-4c").replace("Kaggle-OASIS", "Kaggle-O").replace("OASIS-unspec", "OASIS")
                       for d in r["E2_datasets"].split(";"))
        task = re.sub(r"\s+", " ", r["E4_primary_task"]).replace("&", r"\&")[:28].replace("/", "/\\allowbreak{}")
        inc.append(f"{r['study_id']} & \\citep{{inc{r['study_id']}}} & {r['E1_year']} & {ds} & {r['E3_input'].replace(';', ', ')} & "
                   f"{task} & {r['E8_split_unit']} & {r['E9_verifiability'].replace('method-or-counts', 'counts').replace('not-verifiable', 'not verif.').replace('stated-only', 'stated')} & "
                   f"{''.join(c[3] for c in ['E10a_visits_not_grouped', 'E10b_aug_before_split', 'E10c_fit_on_all_data', 'E10d_no_validation_set'] if r[c] == 'y') or '--'} & "
                   f"{risk_mark[r['E17_leakage_risk']]} \\\\")
    write_tab("included", inc)
    for k in risks:
        macros[f"revExt{k.capitalize()}"] = sum(r["E17_leakage_risk"] == k for r in ext)
    macros["revExtAibl"] = sum("AIBL" in r["E14_which"] for r in ext)
    cod = [r for r in rows if has(r["E16_availability"], "code")]
    macros["revCodeN"] = len(cod)
    for k in risks:
        macros[f"revCode{k.capitalize()}"] = sum(r["E17_leakage_risk"] == k for r in cod)
    macros["revCodeRevealed"] = sum(r["E17_leakage_risk"] == "high" and "code" in (r["E10_evidence"] + r["E9_evidence"] +
                                    r["E8_evidence"]).lower() for r in cod)

    # Sample size (derived file; see labels/derived_n_subjects.csv)
    nsub = {}
    for d in csv.DictReader((HERE / "labels" / "derived_n_subjects.csv").open(encoding="utf-8")):
        if d["n_subjects"]:
            nsub[d["study_id"]] = int(d["n_subjects"])
    macros["revNsubN"] = len(nsub)
    macros["revNsubMed"] = int(st.median(nsub.values()))
    q = st.quantiles(list(nsub.values()), n=4)
    macros["revNsubQ"] = f"{int(q[0])}--{int(q[2])}"
    for k in risks:
        v = [nsub[r["study_id"]] for r in rows if r["study_id"] in nsub and r["E17_leakage_risk"] == k]
        macros[f"revNsub{k.capitalize()}Med"], macros[f"revNsub{k.capitalize()}N"] = (int(st.median(v)) if v else "--"), len(v)

    def spearman(x, y):
        def rank(a):
            o = sorted(range(len(a)), key=lambda i: a[i])
            rk = [0.0] * len(a)
            i = 0
            while i < len(o):
                j = i
                while j + 1 < len(o) and a[o[j + 1]] == a[o[i]]:
                    j += 1
                for t in range(i, j + 1):
                    rk[o[t]] = (i + j) / 2
                i = j + 1
            return rk
        rx, ry = rank(x), rank(y)
        mx, my = st.mean(rx), st.mean(ry)
        num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
        den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
        return num / den if den else float("nan")
    pairs = [(nsub[r["study_id"]], v, r) for r, v in acc if r["study_id"] in nsub]
    for key, t in [("", lambda r: True), ("ADCN", lambda r: task_kind(r["E15_task"]) == "ADCN")]:
        pp = [(n, v) for n, v, r in pairs if t(r)]
        rho = spearman([math.log(n) for n, _ in pp], [v for _, v in pp])
        bs = []
        for _ in range(2000):
            smp = [pp[rng.randrange(len(pp))] for _ in pp]
            bs.append(spearman([math.log(n) for n, _ in smp], [v for _, v in smp]))
        bs = sorted(b for b in bs if b == b)
        macros[f"revRho{key}"] = f"{rho:.2f}"  # used inside math mode
        macros[f"revRho{key}Ci"] = (f"{bs[int(0.025 * len(bs))]:.2f} to {bs[int(0.975 * len(bs)) - 1]:.2f}"
                                    .replace("-", "$-$"))
        macros[f"revRho{key}N"] = len(pp)
    for k in risks:
        with (MS / "data" / f"nsub_{k}.dat").open("w") as f:
            f.write("n acc\n")
            for n, v, r in pairs:
                if r["E17_leakage_risk"] == k:
                    f.write(f"{n} {100 * v:.2f}\n")
    img = [r for r in rows if r["E8_split_unit"] == "image"]
    macros["revImgN"], macros["revImgNoSubj"] = len(img), sum(r["E5_subjects_reported"] == "n" for r in img)
    kgs = [r for r in rows if kaggle(r)]
    macros["revKgEarlySep"] = sum(r["E11_early_stage"] == "y" for r in kgs)
    macros["revExtNotAibl"] = sum("AIBL" not in r["E14_which"] for r in ext)
    macros["revAccNoN"] = sum(1 for r, v in acc if r["E5_subjects_reported"] == "n")
    macros["revAccNoNMed"] = f"{100 * st.median([v for r, v in acc if r['E5_subjects_reported'] == 'n']):.1f}"
    macros["revAccYesNMed"] = f"{100 * st.median([v for r, v in acc if r['E5_subjects_reported'] == 'y']):.1f}"

    # Accuracy by data set family
    for fam_ in ["ADNI", "OASIS", "Kaggle", "other"]:
        v = [100 * x for r, x in acc if family(r) == fam_]
        macros[f"revAccFam{fam_.capitalize()}Med"] = f"{st.median(v):.1f}" if v else "--"
        macros[f"revAccFam{fam_.capitalize()}N"] = len(v)

    # §9 Kaggle and sensitivity analyses
    write_tab("sensitivity", [
        prop_row(r"High risk, as rated", lambda r: r["E17_leakage_risk"] == "high"),
        prop_row(r"High risk, inferred test-set selection not counted",
                 lambda r: risk_without_inferred_e10d(r) == "high", key="HighNoInferred"),
        prop_row(r"High or unclear risk", lambda r: r["E17_leakage_risk"] in ("high", "unclear"), key="HighUnclear"),
        prop_row(r"High risk, journal articles only", lambda r: r["E17_leakage_risk"] == "high",
                 lambda r: r["E1_venue_type"] == "journal", key="HighJournal"),
        prop_row(r"High risk, Kaggle-based studies excluded", lambda r: r["E17_leakage_risk"] == "high",
                 lambda r: not kaggle(r), key="HighNoKaggle"),
    ])
    macros["revInferredFlags"] = sum("FLAG-inferred-E10d" in r["notes"] for r in rows)
    kg = [r for r in rows if kaggle(r)]
    nk = [r for r in rows if not kaggle(r)]
    for name, grp in [("Kg", kg), ("NotKg", nk)]:
        macros[f"rev{name}N"] = len(grp)
        macros[f"rev{name}High"] = sum(r["E17_leakage_risk"] == "high" for r in grp)
        macros[f"rev{name}Image"] = sum(r["E8_split_unit"] == "image" for r in grp)
        macros[f"rev{name}HighPct"] = pct(macros[f"rev{name}High"] / max(1, len(grp)))
    flags = {"FLAG-source-confound": "SourceConfound", "FLAG-pseudo-external": "PseudoExternal"}
    for t, k in flags.items():
        macros[f"revFlag{k}"] = sum(t in r["notes"] for r in rows)

    out = ["% Generated by search/make_review_tables.py from search/labels/extraction.csv. Do not edit."]
    for k, v in macros.items():
        assert re.fullmatch(r"[A-Za-z]+", k), k
        out.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (MS / "numbers_review.tex").write_text("\n".join(out) + "\n")
    print(f"{macros['revVerified']}/{macros['revN']} verified; high {macros['revHighAll']}, "
          f"unclear {macros['revUnclearAll']}, low {macros['revLowAll']}; {len(acc)} accuracy headlines")


if __name__ == "__main__":
    main()
