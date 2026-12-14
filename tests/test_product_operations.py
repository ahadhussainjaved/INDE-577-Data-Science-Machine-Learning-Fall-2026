"""Activation transactions and explicit monitoring boundary behavior."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from dsm_project.monitoring import operations


def _passed_gate():
    return {
        "eligible_method": "concrete_random_forest",
        "status": "passed",
        "finite_predictions": True,
        "rmse_beats_baseline": True,
        "mae_beats_baseline": True,
        "serialized_contract_valid": True,
        "artifact_tests_passed": True,
        "passed": True,
    }


def test_invalid_candidate_cannot_replace_valid_active_pointer(tmp_path, monkeypatch):
    def loader(directory, *, expected_manifest_sha256=None):
        raw = (directory / "manifest.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_manifest_sha256:
            raise ValueError("Manifest digest changed")
        document = json.loads(raw)
        if document.get("corrupt"):
            raise ValueError("Artifact is corrupt")
        return SimpleNamespace(metadata=document)

    monkeypatch.setattr(operations, "load_product_bundle", loader)
    good = tmp_path / "v1"
    bad = tmp_path / "bad"
    good.mkdir()
    bad.mkdir()
    (good / "manifest.json").write_text(
        json.dumps({"artifact_id": "known-good", "quality_gate": _passed_gate()})
    )
    (bad / "manifest.json").write_text(json.dumps({"corrupt": True}))
    pointer = tmp_path / "active.json"
    receipt = operations.promote_artifact(pointer, good)
    original = pointer.read_bytes()
    assert operations.resolve_active_artifact(pointer) == good.resolve()
    assert receipt["artifact_id"] == "known-good"
    with pytest.raises(ValueError, match="corrupt"):
        operations.promote_artifact(pointer, bad)
    assert pointer.read_bytes() == original
    rollback = operations.promote_artifact(pointer, good, action="rollback")
    assert rollback["action"] == "rollback"
    (good / "manifest.json").write_text(json.dumps({"artifact_id": "replaced"}))
    with pytest.raises(ValueError, match="digest changed"):
        operations.resolve_active_artifact(pointer)


@pytest.mark.parametrize(
    "bad_gate",
    [
        {"status": "pending"},
        {"status": "failed", "passed": False},
        _passed_gate() | {"rmse_beats_baseline": False},
    ],
)
def test_unapproved_activation_preserves_pointer(tmp_path, monkeypatch, bad_gate):
    def loader(directory, **kwargs):
        return SimpleNamespace(
            metadata=json.loads((directory / "manifest.json").read_text())
        )

    monkeypatch.setattr(operations, "load_product_bundle", loader)
    good, bad = tmp_path / "good", tmp_path / "bad"
    good.mkdir()
    bad.mkdir()
    (good / "manifest.json").write_text(
        json.dumps({"artifact_id": "good", "quality_gate": _passed_gate()})
    )
    (bad / "manifest.json").write_text(
        json.dumps({"artifact_id": "bad", "quality_gate": bad_gate})
    )
    pointer = tmp_path / "active.json"
    operations.promote_artifact(pointer, good)
    previous = pointer.read_bytes()
    with pytest.raises(ValueError, match="quality gate"):
        operations.promote_artifact(pointer, bad)
    assert pointer.read_bytes() == previous
    contents = json.loads(previous)
    contents.update(
        artifact_directory=str(bad),
        artifact_id="bad",
        manifest_sha256=hashlib.sha256(
            (bad / "manifest.json").read_bytes()
        ).hexdigest(),
    )
    pointer.write_text(json.dumps(contents))
    with pytest.raises(ValueError, match="quality gate"):
        operations.resolve_active_artifact(pointer)


def test_cumulative_alert_thresholds_and_low_traffic_guard():
    snapshot = {
        "requests_total": 20,
        "status_counts": {"200": 18, "422": 2},
        "latency_ms": {"count": 20, "buckets": {"5": 18, "2000": 20, "+Inf": 20}},
    }
    assert {a["signal"] for a in operations.operational_alerts(snapshot)} == {
        "validation_error_rate",
        "latency_p95_bucket",
    }
    snapshot["requests_total"] = 19
    assert operations.operational_alerts(snapshot) == []
    snapshot["status_counts"]["500"] = 1
    signals = operations.operational_alerts(snapshot, ready=False)
    assert {a["signal"] for a in signals} == {
        "artifact_unavailable",
        "inference_or_service_error",
    }


def test_batch_shift_is_aggregate_only_and_preserves_inputs():
    reference = {
        "feature_names": ["cement", "water"],
        "mean": [100, 20],
        "scale": [10, 0],
    }
    baseline = np.array([[100.0, 20.0], [100.0, 20.0]])
    assert not operations.profile_mean_shift(baseline, reference)["alert"]
    shifted = baseline + [40, 1]
    original = shifted.copy()
    signal = operations.profile_mean_shift(shifted, reference)
    assert signal["alert"]
    assert signal["standardized_mean_shift"][0] == 4
    assert "features" not in signal and "rows" not in signal
    np.testing.assert_array_equal(shifted, original)


@pytest.mark.parametrize("features", [[], [[np.nan]], [[1, 2]], [[1j]]])
def test_invalid_monitoring_batch_is_rejected(features):
    with pytest.raises(ValueError):
        operations.profile_mean_shift(
            features, {"feature_names": ["x"], "mean": [0], "scale": [1]}
        )
