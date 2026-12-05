"""Central paths used across the project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
# Real Kaggle file: https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers
DEFAULT_DATA_PATH = DATA_DIR / "BankChurners.csv"
SYNTHETIC_DATA_PATH = DATA_DIR / "synthetic_bankchurners.csv"
