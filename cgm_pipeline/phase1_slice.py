"""Phase 1: CF impulse-response event slicing and ΔG normalization."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd

from . import config
from .io_load import cf_meal_onsets, load_cgm, load_clinical, load_meals


def _resample_event(
    times: pd.Series,
    glucose: pd.Series,
    t0: pd.Timestamp,
    min_post_cover: float = None,
    post_meal_max: float = None,
) -> Tuple[Optional[pd.DataFrame], str]:
    """Align one event to a regular grid; QC on gaps."""
    min_post_cover = config.MIN_POST_MEAL_COVER if min_post_cover is None else min_post_cover
    post_meal_max = config.POST_MEAL_MIN if post_meal_max is None else post_meal_max

    if len(times) < 5:
        return None, "too_few_raw_points"

    t_min = (times - t0).dt.total_seconds() / 60.0
    order = np.argsort(t_min.values)
    t_min = t_min.values[order]
    g = glucose.values[order].astype(float)

    # Keep points inside analysis window (with small margin)
    mask = (t_min >= config.PRE_MEAL_MIN - 1) & (t_min <= post_meal_max + 1)
    t_min, g = t_min[mask], g[mask]
    if len(t_min) < 10:
        return None, "too_few_in_window"

    gaps = np.diff(t_min)
    if np.any(gaps > config.GAP_FAIL_MIN):
        return None, f"gap_gt_{config.GAP_FAIL_MIN:g}min"

    if t_min.max() < min_post_cover:
        return None, "insufficient_post_cover"
    if t_min.min() > config.PRE_MEAL_MIN + 5:
        return None, "insufficient_pre_cover"

    # Grid only up to observed coverage (do not extrapolate past last sample)
    t_end = min(post_meal_max, float(np.floor(t_min.max() / config.SAMPLE_DT_MIN) * config.SAMPLE_DT_MIN))
    if t_end < min_post_cover:
        return None, "insufficient_post_cover"
    grid = np.arange(config.PRE_MEAL_MIN, t_end + 1e-9, config.SAMPLE_DT_MIN)
    g_grid = np.interp(grid, t_min, g)
    out = pd.DataFrame({"t_min": grid, "G": g_grid})
    return out, "ok"


def slice_cf_events(
    cgm: Optional[pd.DataFrame] = None,
    meals: Optional[pd.DataFrame] = None,
    clinical: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return long-table event traces and per-event metadata."""
    cgm = load_cgm() if cgm is None else cgm
    meals = load_meals() if meals is None else meals
    clinical = load_clinical() if clinical is None else clinical

    onsets = cf_meal_onsets(meals)
    clin = clinical.set_index("userID")[
        [c for c in ("diagnosis", "glucotype") if c in clinical.columns]
    ]

    long_rows = []
    meta_rows = []

    cgm_by_user = {uid: g for uid, g in cgm.groupby("userID", sort=False)}

    for _, row in onsets.iterrows():
        uid, meal, t0 = row["userID"], row["meal"], row["t0"]
        meta = {
            "userID": uid,
            "meal": meal,
            "t0": t0,
            "event_id": f"{uid}|{meal}",
            "qc_status": "ok",
            "qc_reason": "",
            "G_baseline": np.nan,
            "n_points": 0,
        }
        if uid in clin.index:
            meta["diagnosis"] = clin.loc[uid, "diagnosis"]
            meta["glucotype"] = clin.loc[uid, "glucotype"]
        else:
            meta["diagnosis"] = np.nan
            meta["glucotype"] = np.nan

        source = "s1"
        aligned, reason = None, "no_attempt"
        if uid in cgm_by_user:
            ug = cgm_by_user[uid]
            t_lo = t0 + pd.Timedelta(minutes=config.PRE_MEAL_MIN - 5)
            t_hi = t0 + pd.Timedelta(minutes=config.POST_MEAL_MIN + 5)
            win = ug[(ug["DisplayTime"] >= t_lo) & (ug["DisplayTime"] <= t_hi)]
            aligned, reason = _resample_event(win["DisplayTime"], win["GlucoseValue"], t0)

        # Fallback: S6 standardized-meal CGM (~[-30,+150]) when S1 window missing
        if aligned is None:
            s6 = meals[(meals["userID"] == uid) & (meals["Meal"] == meal)]
            aligned, reason_s6 = _resample_event(
                s6["time"],
                s6["GlucoseValue"],
                t0,
                min_post_cover=120.0,
                post_meal_max=180.0,
            )
            if aligned is not None:
                source = "s6_fallback"
                reason = "ok"
            else:
                reason = f"s1:{reason}|s6:{reason_s6}"

        if aligned is None:
            meta["qc_status"] = "fail"
            meta["qc_reason"] = reason
            meta["source"] = source
            meta_rows.append(meta)
            continue

        base = aligned[
            (aligned["t_min"] >= config.BASELINE_START)
            & (aligned["t_min"] <= config.BASELINE_END)
        ]["G"]
        g0 = float(np.median(base)) if len(base) else np.nan
        if not np.isfinite(g0):
            meta["qc_status"] = "fail"
            meta["qc_reason"] = "bad_baseline"
            meta["source"] = source
            meta_rows.append(meta)
            continue

        aligned = aligned.copy()
        aligned["delta_G"] = aligned["G"] - g0
        aligned["userID"] = uid
        aligned["meal"] = meal
        aligned["event_id"] = meta["event_id"]
        aligned["diagnosis"] = meta["diagnosis"]
        aligned["glucotype"] = meta["glucotype"]
        aligned["G_baseline"] = g0
        aligned["source"] = source

        meta["G_baseline"] = g0
        meta["n_points"] = len(aligned)
        meta["qc_reason"] = "ok"
        meta["source"] = source
        meta_rows.append(meta)
        long_rows.append(aligned)

    events = pd.concat(long_rows, ignore_index=True) if long_rows else pd.DataFrame()
    meta = pd.DataFrame(meta_rows)
    return events, meta


def run_phase1(save: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    events, meta = slice_cf_events()
    if save:
        events.to_csv(config.OUT_DIR / "cf_impulse_events.csv", index=False)
        meta.to_csv(config.OUT_DIR / "cf_event_meta.csv", index=False)
        n_ok = int((meta["qc_status"] == "ok").sum())
        n_fail = int((meta["qc_status"] != "ok").sum())
        summary = pd.DataFrame(
            [
                {"metric": "n_events_total", "value": len(meta)},
                {"metric": "n_events_pass", "value": n_ok},
                {"metric": "n_events_fail", "value": n_fail},
                {"metric": "n_subjects_pass", "value": meta.loc[meta["qc_status"] == "ok", "userID"].nunique()},
            ]
        )
        summary.to_csv(config.OUT_DIR / "phase1_summary.csv", index=False)
        print(f"[Phase1] pass={n_ok} fail={n_fail} subjects_pass={summary.iloc[-1]['value']}")
    return events, meta
