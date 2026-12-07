"""Project paths. Works locally and in Kaggle Notebooks."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KAGGLE_INPUT = Path("/kaggle/input/avito-demand-prediction")

RAW_DIR = KAGGLE_INPUT if KAGGLE_INPUT.exists() else ROOT / "data" / "raw"
SAMPLE_DIR = ROOT / "data" / "sample"
FOLDS_DIR = ROOT / "data" / "folds"
RUNS_DIR = ROOT / "runs"
SUBMISSIONS_DIR = ROOT / "submissions"
REPORTS_DIR = ROOT / "reports"
