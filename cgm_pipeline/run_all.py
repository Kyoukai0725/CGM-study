#!/usr/bin/env python3
"""Run CGM critical-slowing-down pipeline Phases 1–4."""
from __future__ import annotations

import sys
from pathlib import Path

# Allow `python cgm_pipeline/run_all.py` from repo root
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cgm_pipeline import config
from cgm_pipeline.phase1_slice import run_phase1
from cgm_pipeline.phase2_csd import run_phase2
from cgm_pipeline.phase3_potential import run_phase3
from cgm_pipeline.phase4_sindy import run_phase4


def main() -> None:
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Phase 1: CF impulse slicing ===")
    events, meta = run_phase1(save=True)
    if events is None or events.empty:
        raise SystemExit("Phase 1 produced no passing events; abort.")

    # Keep only QC-pass event_ids
    ok_ids = set(meta.loc[meta["qc_status"] == "ok", "event_id"])
    events = events[events["event_id"].isin(ok_ids)].copy()

    print("=== Phase 2: offset-exp CSD + Fig1 ===")
    metrics, fits, subj = run_phase2(events=events, save=True)
    if metrics.empty:
        raise SystemExit("Phase 2 fitted no events; abort.")

    print("=== Phase 3: dynamic potential from CF relaxation + Fig2 ===")
    run_phase3(subject_lambda=subj, events=events, metrics=metrics, save=True)

    print("=== Phase 4: autonomous SINDy (unified threshold) + Fig3 ===")
    run_phase4(events=events, metrics=metrics, save=True)

    print("\nDone.")
    print(f"  processed: {config.OUT_DIR}")
    print(f"  figures:   {config.FIG_DIR}")


if __name__ == "__main__":
    main()
