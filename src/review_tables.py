"""LaTeX tables for the post hoc analyses added in the first revision of
Paper 1 (MLWA), written from reports/ so no number is typed by hand.

  tab_matched.tex    src/matched.py   -> reports/models/review/matched.csv
  tab_combined.tex   src/combined.py  -> reports/models/review/combined_vs_baseline.csv
  tab_corrected.tex  src/cv_stats.py  -> reports/models/review/cv_corrected.csv,
                     with the paper's bootstrap intervals from
                     reports/models/paired_vs_baseline.csv

The tables are printed in blue (revised material).

Usage: python src/review_tables.py <output dir>
"""

import sys
from pathlib import Path

import pandas as pd

from aggregate import REPORTS

R = REPORTS / "models" / "review"
NAMES = {"resnet18": "ResNet18", "densenet121": "DenseNet121",
         "efficientnet_b0": "EfficientNet-B0", "vit_b_16": "ViT-B/16"}
MODELS = ["densenet121", "efficientnet_b0", "resnet18", "vit_b_16"]
COHORTS = {"age60": r"Age $\geq$ 60", "full": "Full"}


def ci(d, lo, hi):
    star = "" if lo <= 0 <= hi else "$^{*}$"
    return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}"


def matched():
    df = pd.read_csv(R / "matched.csv")
    keys = ["binary_auc", "3class_balanced_acc", "3class_recall_VMD"]
    rows = [("leaked - grouped", "(a) $-$ (c)"),
            ("leaked_matched - grouped", "(b) $-$ (c)"),
            ("leaked - leaked_matched", "(a) $-$ (b)")]
    lines = [r"\begin{table*}[!t]\color{blue}\centering\small",
             r"\caption{Matched control (post hoc, added in revision), age~$\geq$60 cohort: how much of "
             r"the image-level minus subject-grouped difference (Table~\ref{tab:c1}) remains when the "
             r"image-level split is trained with the grouped recipe (Section~\ref{sec:protocols}). "
             r"(a)~Image-level protocol as run; (b)~image-level split with the grouped recipe; "
             r"(c)~subject-grouped protocol. "
             r"Difference of repeat means with 95\% paired bootstrap interval over participants; "
             r"$^{*}$ interval excludes zero. Last column: share of the as-run difference in "
             r"balanced accuracy that remains with the recipe matched.}\label{tab:matched}",
             r"\resizebox{\linewidth}{!}{\begin{tabular}{llcccc}\toprule",
             r"Model & Comparison & Binary AUC & 3-class balanced acc. & Very Mild recall & Share \\ \midrule"]
    for i, m in enumerate(["resnet18", "vit_b_16"]):
        d = df[df.model == m].set_index(["comparison", "metric"])
        full = d.loc[("leaked - grouped", "3class_balanced_acc"), "value"]
        for j, (key, label) in enumerate(rows):
            cells = [ci(d.loc[(key, k), "value"], d.loc[(key, k), "ci_lo"], d.loc[(key, k), "ci_hi"])
                     for k in keys]
            share = ""
            if key == "leaked_matched - grouped":
                share = f"{d.loc[(key, '3class_balanced_acc'), 'value'] / full:.0%}".replace("%", r"\%")
            lines.append(f"{NAMES[m] if j == 0 else ''} & {label} & " + " & ".join(cells) + f" & {share} \\\\")
        if i == 0:
            lines.append(r"\midrule")
    lines += [r"\bottomrule\end{tabular}}\end{table*}"]
    return "\n".join(lines) + "\n"


def combined():
    df = pd.read_csv(R / "combined_vs_baseline.csv")
    keys = [("binary", "auc"), ("3class", "balanced_acc"), ("3class", "recall_VMD")]
    lines = [r"\begin{table*}[!t]\color{blue}\centering\small",
             r"\caption{Does the image score add to age and brain volumes? (post hoc, added in revision). "
             r"Logistic regression on age, nWBV, eTIV and the out-of-fold score of each subject-grouped "
             r"image model, minus the same regression without the image score (the baseline), on the same "
             r"folds and participants. Difference of repeat means with 95\% paired bootstrap interval over "
             r"participants; $^{*}$ interval excludes zero. Baseline values are in "
             r"Table~\ref{tab:main}.}\label{tab:combined}",
             r"\resizebox{\linewidth}{!}{\begin{tabular}{llccc}\toprule",
             r"Cohort & Image score from & Binary AUC & 3-class balanced acc. & Very Mild recall \\ \midrule"]
    for i, (c, cname) in enumerate(COHORTS.items()):
        for j, m in enumerate(MODELS):
            d = df[(df.cohort == c) & (df.model == m)].set_index(["task", "metric"])
            cells = [ci(d.loc[k, "diff_vs_baseline"], d.loc[k, "ci_lo"], d.loc[k, "ci_hi"]) for k in keys]
            lines.append(f"{cname if j == 0 else ''} & {NAMES[m]} & " + " & ".join(cells) + r" \\")
        if i == 0:
            lines.append(r"\midrule")
    lines += [r"\bottomrule\end{tabular}}\end{table*}"]
    return "\n".join(lines) + "\n"


def corrected():
    cv = pd.read_csv(R / "cv_corrected.csv")
    cv = cv[cv.b == "lr_age_vol"]
    bs = pd.read_csv(REPORTS / "models" / "paired_vs_baseline.csv")
    keys = [("binary", "auc"), ("3class", "balanced_acc"), ("3class", "recall_VMD")]
    lines = [r"\begin{table*}[!t]\color{blue}\centering\small",
             r"\caption{Comparison C2 with two kinds of interval (post hoc, added in revision). B: "
             r"difference of repeat means with the paired bootstrap interval over participants used "
             r"throughout the paper (Table~\ref{tab:main}, Figure~\ref{fig:baseline}). C: mean of the "
             r"per-fold differences over the 25 outer folds with the corrected repeated cross-validation "
             r"$t$ interval \citep{nadeau2003inference}, which also reflects training and partition "
             r"variability. $^{*}$ interval excludes zero.}\label{tab:corrected}",
             r"\resizebox{\linewidth}{!}{\begin{tabular}{lllccc}\toprule",
             r"Cohort & Model & & Binary AUC & 3-class balanced acc. & Very Mild recall \\ \midrule"]
    for i, (c, cname) in enumerate(COHORTS.items()):
        for j, m in enumerate(MODELS):
            b = bs[(bs.cohort == c) & (bs.model == m)].set_index(["task", "metric"])
            v = cv[(cv.cohort == c) & (cv.a == m)].set_index(["task", "metric"])
            cb = [ci(b.loc[k, "diff"], b.loc[k, "ci_lo"], b.loc[k, "ci_hi"]) for k in keys]
            cc = [ci(v.loc[k, "mean_fold_diff"], v.loc[k, "corrected_lo"], v.loc[k, "corrected_hi"]) for k in keys]
            lines.append(f"{cname if j == 0 else ''} & {NAMES[m]} & B & " + " & ".join(cb) + r" \\")
            lines.append(r" & & C & " + " & ".join(cc) + r" \\")
        if i == 0:
            lines.append(r"\midrule")
    lines += [r"\bottomrule\end{tabular}}\end{table*}"]
    return "\n".join(lines) + "\n"


def main():
    out = Path(sys.argv[1])
    for name, fn in [("tab_matched", matched), ("tab_combined", combined), ("tab_corrected", corrected)]:
        (out / f"{name}.tex").write_text(fn())
        print("wrote", out / f"{name}.tex")


if __name__ == "__main__":
    main()
