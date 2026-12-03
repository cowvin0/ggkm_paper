"""Final allocation can change without invalidating the independent pilot."""

import json

import pytest

from scripts import run_pcm_final as final
from scripts import run_simulation_pilot as pilot


@pytest.fixture
def approved(monkeypatch, tmp_path):
    monkeypatch.delenv(final.REPLICATIONS_ENV, raising=False)
    monkeypatch.setattr(final.pilot, "OUTPUT_DIR", tmp_path / "pilot")
    monkeypatch.setattr(final.pcm, "OUTPUT_DIR", tmp_path / "final")
    monkeypatch.setattr(final.pilot, "build_pilot_design", lambda: {"study_id": "current-study"})
    final.pilot.OUTPUT_DIR.mkdir()
    report = {"ready_for_final": True, "final_replications": 254, "study_id": "current-study"}
    path = final.pilot.OUTPUT_DIR / "pilot_precision_report.json"
    path.write_text(json.dumps(report))
    return path, report


def test_default_is_254_and_final_count_is_applied_only_during_fit(monkeypatch, approved):
    original = final.pcm.N_REPLICATIONS
    observed = []
    monkeypatch.setattr(final.pcm, "main", lambda: observed.append(final.pcm.N_REPLICATIONS))
    final.main()
    assert observed == [254]
    assert final.pcm.N_REPLICATIONS == original
    allocation = json.loads((final.pcm.OUTPUT_DIR / "final_allocation.json").read_text())
    assert allocation["final_replications"] == 254
    assert allocation["pilot_study_id"] == "current-study"


def test_environment_override_is_shared_with_the_summary(monkeypatch):
    from scripts.summarize_simulation_pilot import configured_final_replications

    monkeypatch.setenv(final.REPLICATIONS_ENV, "260")
    assert final.final_replications() == configured_final_replications() == 260


@pytest.mark.parametrize("value", ["0", "-1", "254.5", "nan"])
def test_invalid_allocations_are_rejected(monkeypatch, value):
    monkeypatch.setenv(final.REPLICATIONS_ENV, value)
    with pytest.raises(ValueError, match="positive integer"):
        final.final_replications()


@pytest.mark.parametrize("change", [
    {"ready_for_final": False}, {"final_replications": 250}, {"study_id": "different-study"},
])
def test_final_fit_is_blocked_without_approval_for_this_allocation(monkeypatch, approved, change):
    path, report = approved
    path.write_text(json.dumps({**report, **change}))
    monkeypatch.setattr(final.pcm, "main", lambda: pytest.fail("Unapproved fit started"))
    with pytest.raises(ValueError):
        final.main()


def test_different_final_counts_cannot_mix_in_one_output_directory(approved):
    final.validate_allocation(254)
    path = final.pcm.OUTPUT_DIR / "final_allocation.json"
    record = json.loads(path.read_text())
    record["final_replications"] = 250
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="different allocation"):
        final.validate_allocation(254)


def test_allocation_does_not_change_the_pilot_identity(monkeypatch):
    before = pilot.build_pilot_design()
    monkeypatch.setenv(final.REPLICATIONS_ENV, "260")
    monkeypatch.setattr(final.pcm, "N_REPLICATIONS", 260)
    assert pilot.build_pilot_design() == before


def test_final_worker_preserves_the_original_array_order():
    assert final.build_experiments() == final.pcm.build_experiments()
    assert len(final.build_experiments()) == 960
