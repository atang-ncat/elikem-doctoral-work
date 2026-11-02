"""Subject table: inventory joined to OASIS-1 demographics (MR1 row)."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "data" / "inventory" / "subjects.csv"
DEMOGRAPHICS = ROOT / "data" / "oasis_cross-sectional.csv"

# Folder name -> short label used everywhere downstream.
CLASS_MAP = {
    "Non Demented": "ND",
    "Very mild Dementia": "VMD",
    "Mild Dementia": "MD",
    "Moderate Dementia": "MOD",
}
CDR_OF = {"ND": 0.0, "VMD": 0.5, "MD": 1.0, "MOD": 2.0}


def load_subjects() -> pd.DataFrame:
    inv = pd.read_csv(INVENTORY)
    demo = pd.read_csv(DEMOGRAPHICS, na_values=["N/A", ""])
    demo = demo[demo["ID"].str.endswith("_MR1")].copy()
    demo["subject"] = demo["ID"].str[:9]
    df = inv.merge(demo.drop(columns="ID"), on="subject", how="left", validate="one_to_one")
    if df["Age"].isna().any():
        raise ValueError("subjects without demographics: "
                         + ", ".join(df.loc[df["Age"].isna(), "subject"]))
    df["label"] = df["class"].map(CLASS_MAP)
    df["cdr_rated"] = df["CDR"].notna()
    # Folder labels must agree with CDR wherever CDR exists.
    rated = df[df["cdr_rated"]]
    bad = rated[rated["CDR"] != rated["label"].map(CDR_OF)]
    if len(bad):
        raise ValueError(f"label/CDR mismatch: {bad['subject'].tolist()}")
    df["age60"] = df["Age"] >= 60
    return df.sort_values("subject").reset_index(drop=True)
