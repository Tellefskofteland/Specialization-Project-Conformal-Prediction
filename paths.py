"""Paths relative to this folder, independent of the working directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "Images"
RESULTS_DIR = ROOT / "results"


def prepare_output():
    FIG_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
