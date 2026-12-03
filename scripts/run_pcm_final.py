"""Run the final PCM allocation without changing pilot-fingerprinted sources.

The pilot's 254-replication requirement is the default. Override with
GGKM_SIMULATION_REPLICATIONS, using the same value for the summary and workers.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import run_pcm_experiment as pcm
from scripts import run_simulation_pilot as pilot
from scripts.experiment_utils.artifacts import atomic_write_json


DEFAULT_FINAL_REPLICATIONS = 254
REPLICATIONS_ENV = "GGKM_SIMULATION_REPLICATIONS"
build_experiments = pcm.build_experiments


def final_replications():
    value = os.environ.get(REPLICATIONS_ENV, str(DEFAULT_FINAL_REPLICATIONS))
    try:
        count = int(value)
    except ValueError as error:
        raise ValueError(f"{REPLICATIONS_ENV} must be a positive integer; got {value!r}.") from error
    if count < 1:
        raise ValueError(f"{REPLICATIONS_ENV} must be a positive integer; got {value!r}.")
    return count


def validate_allocation(count):
    report_path = pilot.OUTPUT_DIR / "pilot_precision_report.json"
    if not report_path.is_file():
        raise ValueError(f"Missing {report_path}; reassess the completed pilot first.")
    report = json.loads(report_path.read_text())
    if not report.get("ready_for_final") or report.get("final_replications") != count:
        raise ValueError(
            f"The pilot report does not approve {count} final replications. "
            f"Run scripts.summarize_simulation_pilot with {REPLICATIONS_ENV}={count}."
        )
    if report.get("study_id") != pilot.build_pilot_design()["study_id"]:
        raise ValueError("The pilot report belongs to different simulation settings or software.")
    allocation = {
        "final_replications": count,
        "pilot_study_id": report["study_id"],
        "simulation_design": pcm.SIMULATION_DESIGN,
    }
    path = pcm.OUTPUT_DIR / "final_allocation.json"
    if path.exists() and json.loads(path.read_text()) != allocation:
        raise ValueError("The final output directory contains a different allocation; do not mix runs.")
    atomic_write_json(path, allocation)


def main():
    count = final_replications()
    validate_allocation(count)
    original = pcm.N_REPLICATIONS
    try:
        pcm.N_REPLICATIONS = count
        print(f"Final replications: {count}", flush=True)
        pcm.main()
    finally:
        pcm.N_REPLICATIONS = original


if __name__ == "__main__":
    main()
