"""Payload-free operational evidence and bounded educational prediction API."""

import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsm_project.product import FEATURE_NAMES, PRODUCT_NAME, QUALITY_GATE_CHECKS
from dsm_project.service import product

OBSERVATION = {
    "cement": 350,
    "blast_furnace_slag": 0,
    "fly_ash": 0,
    "water": 175,
    "superplasticizer": 5,
    "coarse_aggregate": 1050,
    "fine_aggregate": 800,
    "age": 28,
}


@pytest.fixture
def workbench(monkeypatch):
    class Estimator:
        fail = False

        def predict(self, frame):
            assert tuple(frame.columns) == FEATURE_NAMES
            if self.fail:
                raise RuntimeError("SECRET raw payload must never appear")
            return np.repeat(31.25, len(frame))

    estimator = Estimator()
    bundle = SimpleNamespace(
        estimator=estimator,
        metadata={
            "artifact_id": "sha256:test-artifact",
            "source_version": "1.0.0",
            "product_name": PRODUCT_NAME,
            "product_version": "1.0.0",
            "quality_gate": {"status": "pending"},
            "feature_names": list(FEATURE_NAMES),
        },
    )
    monkeypatch.setattr(product, "load_product_bundle", lambda _: bundle)
    app = product.create_product_app("unused", allow_unpromoted=True)
    return TestClient(app), app, estimator


def test_identity_prediction_metrics_and_labelled_client(workbench) -> None:
    client, app, _ = workbench
    health = client.get("/health").json()
    model = client.get("/model").json()
    assert not health["ready"] and health["quality_gate"]["status"] == "pending"
    assert model["artifact_id"] == health["artifact_id"]
    page = client.get("/").text
    assert PRODUCT_NAME in page and "not structural certification" in page
    assert all(f'id="{name}"' in page for name in FEATURE_NAMES)
    response = client.post(
        "/predict", json={"observations": [OBSERVATION, OBSERVATION]}
    )
    assert response.status_code == 200
    output = response.json()
    assert output["artifact_id"] == model["artifact_id"]
    assert output["unit"] == "MPa" and output["source_version"] == "1.0.0"
    assert output["predictions"] == [31.25, 31.25]
    assert output["request_id"] == response.headers["x-request-id"]
    metrics = app.state.metrics.snapshot()
    assert metrics["requests_total"] == 4
    assert metrics["predictions_total"] == 1 and metrics["observations_total"] == 2
    assert metrics["latency_ms"]["buckets"]["+Inf"] == 4
    assert client.get("/metrics").json()["artifact_id"] == model["artifact_id"]


@pytest.mark.parametrize(
    "change",
    [
        {"cement": 0},
        {"water": 0},
        {"age": 0},
        {"age": 366},
        {"fly_ash": -1},
        {"water": "175"},
        {"water": True},
        {"water": None},
        {"unknown_feature": 4},
    ],
)
def test_invalid_named_features_are_rejected(workbench, change) -> None:
    client, _, _ = workbench
    observation = OBSERVATION | change
    response = client.post("/predict", json={"observations": [observation]})
    assert response.status_code == 422
    assert all("input" not in item for item in response.json()["detail"])


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_json_is_sanitized(workbench, value) -> None:
    client, _, _ = workbench
    body = json.dumps({"observations": [OBSERVATION]}).replace(
        '"water": 175', f'"water": {value}'
    )
    response = client.post(
        "/predict", content=body, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    assert "input" not in response.text


def test_missing_features_extra_body_and_batch_limit(workbench) -> None:
    client, _, _ = workbench
    for payload in (
        {"observations": [{"cement": 1}]},
        {"observations": [OBSERVATION], "extra": "private-sentinel"},
        {"observations": []},
        {"observations": [OBSERVATION] * 101},
    ):
        response = client.post("/predict", json=payload)
        assert response.status_code == 422
        assert "private-sentinel" not in response.text
    oversized = b'{"padding":"' + b"x" * product.MAX_BODY_BYTES + b'"}'
    assert client.post("/predict", content=oversized).status_code == 413


def test_failure_is_generic_and_metrics_and_logs_exclude_payload(
    workbench, caplog
) -> None:
    client, app, estimator = workbench
    estimator.fail = True
    with caplog.at_level(logging.INFO):
        response = client.post("/predict", json={"observations": [OBSERVATION]})
    assert response.status_code == 500
    assert "SECRET" not in response.text and response.json()["request_id"]
    metrics = app.state.metrics.snapshot()
    assert metrics["errors_total"] == 1 and metrics["status_counts"] == {"500": 1}
    assert metrics["predictions_total"] == 0
    events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "prediction"
    ]
    assert len(events) == 1
    record = events[0]
    assert record.status == 500 and record.error_type == "RuntimeError"
    assert record.artifact_id == "sha256:test-artifact"
    assert record.request_id == response.json()["request_id"]
    assert record.row_count == 1 and record.duration_ms >= 0
    assert "SECRET" not in caplog.text and "cement" not in caplog.text
    assert "payload" not in record.__dict__ and "observations" not in record.__dict__


def test_default_service_rejects_unpromoted_artifact(workbench) -> None:
    with pytest.raises(ValueError, match="quality gate"):
        product.create_product_app("unused")


def test_default_service_accepts_passed_gate(workbench) -> None:
    _, app, _ = workbench
    app.state.bundle.metadata["quality_gate"] = {
        "status": "passed",
        "passed": True,
        "eligible_method": "concrete_random_forest",
        **dict.fromkeys(QUALITY_GATE_CHECKS, True),
    }
    client = TestClient(product.create_product_app("unused"))
    health = client.get("/health").json()
    assert health["ready"] and not health["preview_mode"]
    assert (
        client.post("/predict", json={"observations": [OBSERVATION]}).status_code == 200
    )


@pytest.mark.parametrize(
    "change",
    [
        {"finite_predictions": False},
        {"artifact_tests_passed": 1},
        {"status": "failed"},
        {"eligible_method": "another_method"},
    ],
)
def test_default_service_rejects_contradictory_gate(workbench, change) -> None:
    _, app, _ = workbench
    app.state.bundle.metadata["quality_gate"] = {
        "status": "passed",
        "passed": True,
        "eligible_method": "concrete_random_forest",
        **dict.fromkeys(QUALITY_GATE_CHECKS, True),
        **change,
    }
    with pytest.raises(ValueError, match="quality gate"):
        product.create_product_app("unused")
