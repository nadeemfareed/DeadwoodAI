import json

import pytest

from deadwoodai import workflow


def test_stage_timing_records_success_and_failure(monkeypatch):
    ticks = iter([10.0, 10.75, 20.0, 21.25])
    monkeypatch.setattr(workflow, "perf_counter", lambda: next(ticks))
    state = {"timing": {"stages": {}}}

    with workflow._timed_stage(state, "training"):
        pass
    with pytest.raises(ValueError):
        with workflow._timed_stage(state, "inference"):
            raise ValueError("test failure")

    stages = state["timing"]["stages"]
    assert stages["training"]["elapsed_seconds"] == 0.75
    assert stages["training"]["status"] == "complete"
    assert stages["inference"]["elapsed_seconds"] == 1.25
    assert stages["inference"]["status"] == "failed"
    assert stages["training"]["started_utc"]
    assert stages["training"]["finished_utc"]


def test_failed_workflow_persists_total_timing(tmp_path, monkeypatch):
    image = tmp_path / "site.tif"
    image.write_bytes(b"test")
    output = tmp_path / "output"

    def reject_image(_):
        raise ValueError("invalid image")

    monkeypatch.setattr(workflow, "_validated_image", reject_image)
    with pytest.raises(ValueError, match="invalid image"):
        workflow.run_workflow(image, output)

    manifest = json.loads((output / "workflow_manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["timing"]["elapsed_seconds"] >= 0
    assert manifest["timing"]["finished_utc"]
    assert manifest["timing"]["stages"] == {}

def test_interrupted_workflow_persists_timing(tmp_path, monkeypatch):
    image = tmp_path / "site.tif"
    image.write_bytes(b"test")
    output = tmp_path / "output"

    def interrupt(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(workflow, "_validated_image", interrupt)
    with pytest.raises(KeyboardInterrupt):
        workflow.run_workflow(image, output)

    manifest = json.loads((output / "workflow_manifest.json").read_text())
    assert manifest["status"] == "interrupted"
    assert manifest["timing"]["elapsed_seconds"] >= 0