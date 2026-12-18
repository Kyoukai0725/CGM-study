"""Load Glucotypes S1/S5/S6 with Dexcom Low/High cleaning."""
from __future__ import annotations

import sqlite3
from typing import Union

import numpy as np
import pandas as pd

from . import config


def _clean_glucose(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    s = s.replace({"Low": str(config.GLUCOSE_LOW), "High": str(config.GLUCOSE_HIGH)})
    return pd.to_numeric(s, errors="coerce")


def load_cgm(path=None) -> pd.DataFrame:
    path = path or config.S1_PATH
    df = pd.read_csv(path, sep="\t", low_memory=False)
    df["DisplayTime"] = pd.to_datetime(df["DisplayTime"])
    df["InternalTime"] = pd.to_datetime(df["InternalTime"])
    df["GlucoseValue"] = _clean_glucose(df["GlucoseValue"])
    df = df.rename(columns={"subjectId": "userID"})
    df = df.dropna(subset=["GlucoseValue", "DisplayTime", "userID"])
    df = df.sort_values(["userID", "DisplayTime"]).reset_index(drop=True)
    return df


def load_clinical(path=None) -> pd.DataFrame:
    path = path or config.S5_PATH
    conn = sqlite3.connect(path)
    clinical = pd.read_sql("SELECT * FROM clinical", conn)
    conn.close()
    for col in ("SSPG", "perc_cgm_prediabetic_range", "perc_cgm_diabetic_range"):
        if col in clinical.columns:
            clinical[col] = pd.to_numeric(clinical[col], errors="coerce")
    return clinical


def load_meals(path=None) -> pd.DataFrame:
    path = path or config.S6_PATH
    df = pd.read_csv(path, sep="\t")
    df["time"] = pd.to_datetime(df["time"])
    df["GlucoseValue"] = _clean_glucose(df["GlucoseValue"])
    return df


def cf_meal_onsets(meals: pd.DataFrame) -> pd.DataFrame:
    """Infer t0 for each CF meal: min(time) + 30 minutes."""
    cf = meals[meals["Meal"].astype(str).str.startswith("CF")].copy()
    rows = []
    for (uid, meal), g in cf.groupby(["userID", "Meal"], sort=False):
        t_min = g["time"].min()
        t0 = t_min + pd.Timedelta(minutes=30)
        rows.append(
            {
                "userID": uid,
                "meal": meal,
                "t0": t0,
                "s6_t_min": t_min,
                "s6_n": len(g),
            }
        )
    return pd.DataFrame(rows)
