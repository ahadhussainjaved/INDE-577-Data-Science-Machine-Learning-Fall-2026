"""Exercise local product alerts, rejected activation and verified rollback."""

from __future__ import annotations

import argparse
import io
import json
import logging
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from fastapi.testclient import TestClient

from dsm_project.artifacts.product import load_product_bundle
from dsm_project.monitoring.logging import JSONFormatter
from dsm_project.monitoring.operations import (
    operational_alerts,
    profile_mean_shift,
    promote_artifact,
    resolve_active_artifact,
)
from dsm_project.service.product import create_product_app


def run_exercise(artifact_directory: Path, output_directory: Path) -> dict:
    """Record a real local API/rollback exercise without reopening final data.

    Parameters
    ----------
    artifact_directory
        Trusted concrete artifact with the completed, passed quality gate.
    output_directory
        New directory; an existing exercise will not be overwritten.

    Returns
    -------
    dict
        Observed outcomes, aggregate metrics, events and privacy-safe logs.

    Raises
    ------
    ValueError
        If the artifact has not passed its frozen promotion gate.
    FileExistsError
        If an earlier exercise already occupies the requested directory.
    """
    artifact_directory = artifact_directory.resolve()
    bundle = load_product_bundle(artifact_directory)
    if bundle.metadata["quality_gate"].get("status") != "passed":
        raise ValueError("The operational exercise requires a passed artifact")
    output_directory = output_directory.resolve()
    output_directory.mkdir(parents=True, exist_ok=False)
    receipt_path = output_directory / "receipt.json"
    started = perf_counter()
    receipt = {
        "schema_version": 1,
        "status": "started",
        "started_at_utc": datetime.now(UTC).isoformat(),
        "artifact_id": bundle.metadata["artifact_id"],
        "model_sha256": bundle.metadata["model_sha256"],
        "scope": "Local in-process TestClient exercise, not deployed uptime evidence",
        "final_test_opened": False,
        "events": [],
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    captured = io.StringIO()
    handler = logging.StreamHandler(captured)
    handler.setFormatter(JSONFormatter())
    logger = logging.getLogger()
    previous_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

    def event(name: str, **evidence: object) -> None:
        receipt["events"].append(
            {
                "event": name,
                "at_utc": datetime.now(UTC).isoformat(),
                **evidence,
            }
        )

    try:
        pointer = output_directory / "active_product.json"
        promote_artifact(pointer, artifact_directory)
        app = create_product_app(resolve_active_artifact(pointer))
        observation = {
            "cement": 300.0,
            "blast_furnace_slag": 50.0,
            "fly_ash": 0.0,
            "water": 180.0,
            "superplasticizer": 5.0,
            "coarse_aggregate": 1000.0,
            "fine_aggregate": 800.0,
            "age": 28,
        }
        secret_marker = "ops-private-marker-never-log"
        with TestClient(app, raise_server_exceptions=False) as client:
            assert client.get("/health").status_code == 200
            for _ in range(20):
                response = client.post("/predict", json={"observations": [observation]})
                assert response.status_code == 200
                assert response.json()["artifact_id"] == bundle.metadata["artifact_id"]
            baseline_metrics = app.state.metrics.snapshot()
            event("baseline_healthy", health_status=200, successful_predictions=20)
            for _ in range(4):
                response = client.post(
                    "/predict",
                    json={"observations": [observation | {"water": secret_marker}]},
                )
                assert response.status_code == 422
                assert secret_marker not in response.text
            rejected_metrics = app.state.metrics.snapshot()
            validation_alerts = operational_alerts(rejected_metrics)
            assert any(
                a["signal"] == "validation_error_rate" for a in validation_alerts
            )
            event(
                "invalid_requests_detected",
                rejected_requests=4,
                alerts=validation_alerts,
            )
            original_predict = app.state.bundle.estimator.predict

            def broken_predict(*args, **kwargs):
                raise RuntimeError(secret_marker)

            app.state.bundle.estimator.predict = broken_predict
            try:
                response = client.post("/predict", json={"observations": [observation]})
                assert response.status_code == 500
                assert secret_marker not in response.text
            finally:
                app.state.bundle.estimator.predict = original_predict
            failed_metrics = app.state.metrics.snapshot()
            failure_alerts = operational_alerts(failed_metrics)
            assert any(a["severity"] == "critical" for a in failure_alerts)
            event("inference_failure_detected", status=500, alerts=failure_alerts)
        # Validate the exact generated cleanup target before TemporaryDirectory
        # recursively removes its own controlled incident candidate on Windows.
        with tempfile.TemporaryDirectory(
            prefix="incident-", dir=output_directory
        ) as tmp:
            temporary = Path(tmp).resolve()
            assert temporary.is_relative_to(output_directory)
            candidate = temporary / "corrupt-candidate"
            shutil.copytree(artifact_directory, candidate)
            with (candidate / "model.joblib").open("ab") as stream:
                stream.write(b"incident-corruption")
            before = pointer.read_bytes()
            try:
                promote_artifact(pointer, candidate)
            except ValueError as error:
                event("corrupt_candidate_rejected", error_type=type(error).__name__)
            else:
                raise AssertionError("Corrupt artifact was incorrectly activated")
            assert pointer.read_bytes() == before
        rollback = promote_artifact(pointer, artifact_directory, action="rollback")
        restored = create_product_app(resolve_active_artifact(pointer))
        with TestClient(restored, raise_server_exceptions=False) as client:
            health = client.get("/health")
            prediction = client.post("/predict", json={"observations": [observation]})
            assert health.status_code == prediction.status_code == 200
            assert prediction.json()["artifact_id"] == rollback["artifact_id"]
        event(
            "rollback_verified",
            health_status=200,
            prediction_status=200,
            artifact_id=rollback["artifact_id"],
        )
        profile = bundle.metadata["training_profile"]
        shifted = np.tile(np.asarray(profile["mean"], dtype=float), (20, 1))
        shifted[:, 0] += 5 * profile["scale"][0]
        shift = profile_mean_shift(shifted, profile)
        assert shift["alert"]
        event("aggregate_input_shift_detected", maximum_shift=shift["maximum_shift"])
        logs = [json.loads(line) for line in captured.getvalue().splitlines() if line]
        assert secret_marker not in captured.getvalue()
        receipt.update(
            {
                "status": "completed",
                "completed_at_utc": datetime.now(UTC).isoformat(),
                "elapsed_seconds": perf_counter() - started,
                "baseline_metrics": baseline_metrics,
                "rejected_request_metrics": rejected_metrics,
                "inference_failure_metrics": failed_metrics,
                "recovered_metrics": restored.state.metrics.snapshot(),
                "input_shift_signal": shift,
                "logs": logs,
                "privacy_check": "No request payloads or private marker were logged",
                "competing_hypotheses": [
                    "Candidate bytes changed: confirmed by integrity rejection",
                    "Input/preprocessing change did not cause the artifact rejection",
                    "Known-good artifact recovered: health and prediction passed",
                ],
            }
        )
    except Exception as error:
        receipt.update(status="failed", error_type=type(error).__name__)
        raise
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        receipt_path.write_text(
            json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return receipt


def main() -> None:
    """Run the controlled exercise against the approved local artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/operations-v1"))
    args = parser.parse_args()
    result = run_exercise(args.artifact, args.output)
    print(
        json.dumps(
            {
                "status": result["status"],
                "events": len(result["events"]),
                "artifact_id": result["artifact_id"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
