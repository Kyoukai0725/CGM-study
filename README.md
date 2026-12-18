# CGM-study

Analysis code for critical slowing down (CSD) in postprandial glucose relaxation. This repository contains runnable scripts and dependency notes only. It does **not** include raw CGM or clinical data, processed tables, or figures.

## Data

The code expects locally downloaded public datasets in the repository root:

1. **Discovery cohort:** Hall et al., *Glucotypes reveal new patterns of glucose dysregulation*, PLoS Biology 2018
   - `pbio.2005143.s010.gz` (CGM)
   - `pbio.2005143.s014.db` (clinical table)
   - `pbio.2005143.s015.tsv` (standardized meals)
   - These files may also be placed under `Glucotypes reveal new patterns of glucose dysregulation/`
2. **External validation:** CGMacros date-shifted de-identified release
   - `CGMacros/CGMacros_dateshifted365/CGMacros`

Path conventions are defined in `cgm_pipeline/config.py`.

## Setup

```bash
pip install -r cgm_pipeline/requirements.txt
```

Dependencies: pandas, numpy, scipy, matplotlib, statsmodels, pysindy.

## Usage

Run from the repository root:

```bash
# Glucotypes main pipeline, Phases 1–4
python -m cgm_pipeline.run_all

# CSD triad
python -m cgm_pipeline.csd_triad

# MBAM clinical comparison
python -m cgm_pipeline.phase5_mbam

# Duffing simulation adjudication
python -m cgm_pipeline.sim_duffing_sindy_mbam

# CGMacros external validation (CSD → OGTT → three-generation metrics)
python -m cgm_pipeline.run_external

# Phase-randomization null
python -m cgm_pipeline.phase_random_null
```

Additional entry points: `cgmacros_csd`, `cgmacros_ogtt`, `cgmacros_benchmark`, and `glucotypes_benchmark`.

After a run, processed tables and figures are written locally to `cgm_pipeline/data_processed/`, `cgm_pipeline/figures/`, and the root folders `data_processed/` and `figures/`. These outputs are excluded by `.gitignore`.

## Code layout

| File | Role |
|---|---|
| `config.py` | Paths, time windows, QC, and fitting parameters |
| `io_load.py` / `cgmacros_io.py` | Load Glucotypes / CGMacros |
| `phase1_slice.py` | Cornflakes meal impulse slicing and QC |
| `phase2_csd.py` / `csd_core.py` / `csd_triad.py` | Relaxation fitting and the CSD triad |
| `phase3_potential.py` | Dynamic potential well |
| `phase4_sindy.py` | SINDy reduced equations |
| `phase5_mbam.py` | MBAM reduction and clinical comparison |
| `sim_duffing_sindy_mbam.py` | Duffing simulation |
| `metrics_traditional.py` / `benchmark_traditional.py` | Traditional metrics and benchmarks |
| `run_all.py` / `run_external.py` | Main pipeline and external-validation entry points |

## License

This work is licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0). See [LICENSE](LICENSE).
