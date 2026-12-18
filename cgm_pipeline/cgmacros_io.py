"""CGMacros free-living cohort I/O (Dexcom-primary + Libre fill)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config

MAIN_MEALS = {"breakfast", "lunch", "dinner"}
GRID_MIN = 5


def a1c_to_diagnosis(a1c: float) -> str:
    if pd.isna(a1c):
        return "unknown"
    if a1c < 5.7:
        return "non-diabetic"
    if a1c < 6.5:
        return "pre-diabetic"
    return "diabetic"


def normalize_meal(x) -> str | None:
    if pd.isna(x):
        return None
    s = str(x).strip().lower().replace("snacks", "snack")
    if s.startswith("snack"):
        return "snack"
    if s in MAIN_MEALS:
        return s
    return None


def unify_subject_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = {c: c.strip() for c in df.columns}
    df = df.rename(columns=cols)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    if "METs" not in df.columns and "Intensity" in df.columns:
        df = df.rename(columns={"Intensity": "METs"})
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["Timestamp"]).sort_values("Timestamp")
    g = df["Dexcom GL"].astype(float) if "Dexcom GL" in df.columns else pd.Series(np.nan, index=df.index)
    if "Libre GL" in df.columns:
        g = g.fillna(df["Libre GL"].astype(float))
    df["GL"] = g
    meal_col = df["Meal Type"] if "Meal Type" in df.columns else pd.Series(index=df.index, dtype=object)
    df["Meal Type Norm"] = meal_col.map(normalize_meal)
    return df.reset_index(drop=True)


def to_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Resample to fixed 5 min grid; time-interpolate gaps ≤15 min."""
    s = df.set_index("Timestamp")["GL"].astype(float)
    s = s[~s.index.duplicated(keep="first")].sort_index()
    if s.empty:
        return pd.DataFrame(columns=["Timestamp", "GL"])
    grid = pd.date_range(
        s.index.min().floor(f"{GRID_MIN}min"),
        s.index.max().ceil(f"{GRID_MIN}min"),
        freq=f"{GRID_MIN}min",
    )
    sg = s.reindex(s.index.union(grid)).interpolate(method="time", limit=3)
    sg = sg.reindex(grid)
    return sg.rename("GL").reset_index().rename(columns={"index": "Timestamp"})


def list_subject_dirs(data_root: Path | None = None) -> list[Path]:
    root = Path(data_root or config.CGMACROS_DATA)
    return sorted([p for p in root.iterdir() if p.is_dir() and p.name.startswith("CGMacros-")])


def load_bio(data_root: Path | None = None) -> pd.DataFrame:
    bio = pd.read_csv(Path(data_root or config.CGMACROS_DATA) / "bio.csv")
    bio["diagnosis"] = bio["A1c PDL (Lab)"].map(a1c_to_diagnosis)
    return bio
