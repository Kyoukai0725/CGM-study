"""CGM critical-slowing-down pipeline configuration."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --- Glucotypes (Hall) discovery cohort ---
# Prefer nested folder; fall back to files sitting at repo root.
DATA_DIR = ROOT / "Glucotypes reveal new patterns of glucose dysregulation"
if not (DATA_DIR / "pbio.2005143.s014.db").exists():
    DATA_DIR = ROOT
S1_PATH = DATA_DIR / "pbio.2005143.s010.gz"
S5_PATH = DATA_DIR / "pbio.2005143.s014.db"
S6_PATH = DATA_DIR / "pbio.2005143.s015.tsv"

# Pipeline-local outputs (Glucotypes Phases 1–5, Duffing, ND–Pre benchmark)
OUT_DIR = Path(__file__).resolve().parent / "data_processed"
FIG_DIR = Path(__file__).resolve().parent / "figures"

# --- CGMacros external validation ---
# Artifacts keep writing to repo-root data_processed/figures for continuity.
CGMACROS_DATA = ROOT / "CGMacros" / "CGMacros_dateshifted365" / "CGMacros"
CGMACROS_OUT = ROOT / "data_processed"
CGMACROS_FIG = ROOT / "figures"

# Time windows (minutes)
PRE_MEAL_MIN = -30
POST_MEAL_MIN = 240
BASELINE_START = -30
BASELINE_END = 0
SAMPLE_DT_MIN = 5.0
GAP_FAIL_MIN = 15.0  # reject event if adjacent gap > this
MIN_POST_MEAL_COVER = 180.0  # require coverage at least to +180

# Sensor floors/ceilings (Dexcom G4)
GLUCOSE_LOW = 40.0
GLUCOSE_HIGH = 400.0

# Phase 2 peak / fit
PEAK_SEARCH_MAX = 180.0
MIN_PEAK_DELTA = 15.0  # mg/dL above baseline
TAU_MAX = 2000.0

# Phase 4: unified STLSQ threshold across diagnosis groups (fair comparison).
# 1e-3 keeps η / η̇ / η³ fingerprints visible in all three cohorts.
SINDY_THRESHOLD = 0.001

# Savitzky–Golay on CF relaxation before Ġ / ∫ (denoise Dexcom quantization).
# Target window≈7–11, order≈2–3 for 5-min CGM (a literal 711/23 exceeds segment length
# and is auto-clamped in code). Prefer odd window > polyorder.
SAVGOL_WINDOW = 11
SAVGOL_POLYORDER = 3

# Diagnosis display order
DIAGNOSIS_ORDER = ["non-diabetic", "pre-diabetic", "diabetic"]
DIAGNOSIS_LABELS = {
    "non-diabetic": "Non-diabetic",
    "pre-diabetic": "Pre-diabetic",
    "diabetic": "Diabetic",
}
