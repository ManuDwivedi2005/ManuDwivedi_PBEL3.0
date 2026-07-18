"""Configuration values used across the project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_FILE = DATA_DIR / "energy_log.csv"
REPORT_FILE = REPORTS_DIR / "energy_optimization_report.png"

RANDOM_SEED = 42
DAYS_TO_SIMULATE = 30
HOURS_PER_DAY = 24
PEAK_THRESHOLD_KWH = 50.0
