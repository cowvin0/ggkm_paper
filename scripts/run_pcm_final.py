"""Run the final PCM allocation without changing pilot-fingerprinted sources.

The pilot's 254-replication requirement is the default. Override with
GGKM_SIMULATION_REPLICATIONS, using the same value for the summary and workers.
"""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import run_pcm_experiment as pcm
from scripts import run_simulation_pilot as pilot
from scripts.experiment_utils.artifacts import atomic_write_json


DEFAULT_FINAL_REPLICATIONS = 254
REPLICATIONS_ENV = "GGKM_SIMULATION_REPLICATIONS"
STALE_FILE_ATTEMPTS = 6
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


def _validate_allocation_once(count):
    report_path = pilot.OUTPUT_DIR / "pilot_precision_report.json"
    try:
        report = json.loads(report_path.read_text())
    except FileNotFoundError as error:
        raise ValueError(f"Missing {report_path}; reassess the completed pilot first.") from error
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
    try:
        recorded = json.loads(path.read_text())
    except FileNotFoundError:
        atomic_write_json(path, allocation)
    else:
        if recorded != allocation:
            raise ValueError("The final output directory contains a different allocation; do not mix runs.")
        # Concurrent workers only read an existing allocation. Replacing the
        # same shared file on every start can invalidate other NFS handles.


def validate_allocation(count):
    for attempt in range(STALE_FILE_ATTEMPTS):
        try:
            return _validate_allocation_once(count)
        except OSError as error:
            if error.errno != errno.ESTALE or attempt == STALE_FILE_ATTEMPTS - 1:
                raise
            delay = 0.2 * 2**attempt
            print(
                f"Stale NFS file handle during allocation validation; "
                f"retrying in {delay:g}s ({attempt + 1}/{STALE_FILE_ATTEMPTS - 1}).",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)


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
