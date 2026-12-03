"""Separate the log-mean simulation rerun from historical paper artifacts."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluate.simulated_data import LOGMEAN_DESIGN


RESULTS_DIR = PROJECT_ROOT / "data" / "results" / LOGMEAN_DESIGN
PILOT_DIR = PROJECT_ROOT / "data" / "pilot_results" / LOGMEAN_DESIGN
FIGURES_DIR = PROJECT_ROOT / "figures" / "review" / LOGMEAN_DESIGN
TABLES_DIR = PROJECT_ROOT / "sections" / "generated" / LOGMEAN_DESIGN
