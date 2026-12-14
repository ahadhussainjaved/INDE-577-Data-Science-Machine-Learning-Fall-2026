"""Local artifact activation and explicit demonstration monitoring rules."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from dsm_project.artifacts.product import load_product_bundle
from dsm_project.product import has_passed_quality_gate


def promote_artifact(
    pointer_file: str | Path,
    candidate_directory: str | Path,
    *,
    action: str = "activate",
) -> dict[str, Any]:
    """Validate a trusted artifact before atomically updating its local pointer.

    Parameters
    ----------
    pointer_file
        Local JSON pointer read when the service starts. Changing this file
        requires a service restart to switch the loaded estimator.
    candidate_directory
        Trusted local artifact directory, never an unverified uploaded model.
    action
        ``activate`` or ``rollback``; both enforce the same integrity checks.

    Returns
    -------
    dict
        Activation receipt containing the manifest digest and artifact identity.

    Raises
    ------
    ValueError
        If action, manifest, estimator or integrity checks are invalid.
    FileNotFoundError
        If required artifact files do not exist.

    Notes
    -----
    A checksum is an integrity check, not a signature or protection against
    an attacker who can replace the artifact and the trusted pointer together.
    No old artifact is deleted; rollback activates a retained trusted version.
    """
    if action not in {"activate", "rollback"}:
        raise ValueError("action must be activate or rollback")
    candidate = Path(candidate_directory).resolve()
    manifest_sha = hashlib.sha256(
        (candidate / "manifest.json").read_bytes()
    ).hexdigest()
    bundle = load_product_bundle(candidate, expected_manifest_sha256=manifest_sha)
    if not has_passed_quality_gate(bundle.metadata):
        raise ValueError("Activation requires a passed concrete quality gate")
    receipt = {
        "schema_version": 1,
        "artifact_directory": str(candidate),
        "artifact_id": bundle.metadata["artifact_id"],
        "manifest_sha256": manifest_sha,
        "activated_at": datetime.now(tz=UTC).isoformat(),
        "action": action,
    }
    pointer = Path(pointer_file).resolve()
    pointer.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=pointer.parent, prefix=".active-", delete=False
    ) as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
        temporary = Path(stream.name)
    try:
        os.replace(temporary, pointer)
    finally:
        if temporary.exists():
            temporary.unlink()
    return receipt


def resolve_active_artifact(pointer_file: str | Path) -> Path:
    """Resolve a trusted pointer and verify its pinned artifact before use.

    Parameters
    ----------
    pointer_file
        Previously created activation/rollback JSON receipt.

    Returns
    -------
    pathlib.Path
        Validated directory for a fresh service startup.

    Raises
    ------
    ValueError
        If pointer contents or the referenced artifact have changed.
    """
    receipt = json.loads(Path(pointer_file).read_text(encoding="utf-8"))
    required = {
        "schema_version",
        "artifact_directory",
        "artifact_id",
        "manifest_sha256",
    }
    if not isinstance(receipt, dict) or not required.issubset(receipt):
        raise ValueError("Active pointer is missing required fields")
    if receipt["schema_version"] != 1:
        raise ValueError("Unsupported active pointer schema")
    candidate = Path(receipt["artifact_directory"]).resolve()
    bundle = load_product_bundle(
        candidate, expected_manifest_sha256=receipt["manifest_sha256"]
    )
    if not has_passed_quality_gate(bundle.metadata):
        raise ValueError("Active artifact must retain a passed concrete quality gate")
    if bundle.metadata["artifact_id"] != receipt["artifact_id"]:
        raise ValueError("Active pointer artifact identity does not match")
    return candidate


def operational_alerts(
    snapshot: Mapping[str, Any],
    *,
    ready: bool = True,
    minimum_requests: int = 20,
    validation_error_fraction: float = 0.1,
    latency_limit_ms: float = 500,
) -> list[dict[str, Any]]:
    """Evaluate documented cumulative-process demonstration alert rules.

    Parameters
    ----------
    snapshot
        Product metrics JSON. Histogram buckets must be cumulative counts.
    ready
        Whether artifact startup and the health contract succeeded.
    minimum_requests
        Minimum traffic before validation-rate and latency alerts apply.
    validation_error_fraction
        Trigger when the cumulative 4xx fraction meets this threshold.
    latency_limit_ms
        Upper bound allowed for the histogram's conservative p95 estimate.

    Returns
    -------
    list of dict
        Signals and severities; no external notifications are sent.

    Notes
    -----
    Counters reset on restart. These are cumulative local exercise rules,
    not a production rolling-window alerting system or statistical guarantees.
    """
    if minimum_requests < 1 or not 0 < validation_error_fraction <= 1:
        raise ValueError("Invalid monitoring thresholds")
    if not np.isfinite(latency_limit_ms) or latency_limit_ms <= 0:
        raise ValueError("latency_limit_ms must be finite and positive")
    signals: list[dict[str, Any]] = []
    statuses = {
        int(key): int(value) for key, value in snapshot["status_counts"].items()
    }
    total = int(snapshot["requests_total"])
    if not ready:
        signals.append({"signal": "artifact_unavailable", "severity": "critical"})
    failed = sum(count for status, count in statuses.items() if status >= 500)
    if failed:
        signals.append(
            {
                "signal": "inference_or_service_error",
                "severity": "critical",
                "count": failed,
            }
        )
    rejected = sum(count for status, count in statuses.items() if 400 <= status < 500)
    if total >= minimum_requests and rejected / total >= validation_error_fraction:
        signals.append(
            {
                "signal": "validation_error_rate",
                "severity": "warning",
                "fraction": rejected / total,
            }
        )
    histogram = snapshot.get("latency_ms", {})
    count = int(histogram.get("count", 0))
    if total >= minimum_requests and count:
        buckets = sorted(
            (
                (float(bound), int(value))
                for bound, value in histogram["buckets"].items()
            ),
            key=lambda pair: pair[0],
        )
        p95 = next((bound for bound, value in buckets if value >= 0.95 * count), np.inf)
        if p95 > latency_limit_ms:
            signals.append(
                {
                    "signal": "latency_p95_bucket",
                    "severity": "warning",
                    "upper_bound_ms": float(p95) if np.isfinite(p95) else None,
                }
            )
    return signals


def profile_mean_shift(
    features: ArrayLike,
    reference: Mapping[str, Any],
    *,
    threshold: float = 3.0,
) -> dict[str, Any]:
    """Measure descriptive batch-mean shift against development-only statistics.

    Parameters
    ----------
    features
        Finite two-dimensional batch in the reference feature order.
    reference
        Training profile with feature_names, mean and scale arrays.
    threshold
        Positive standardized mean-shift warning threshold.

    Returns
    -------
    dict
        Aggregate shifts only; raw observations are not returned or logged.

    Raises
    ------
    ValueError
        If shapes, values, profile or threshold are invalid.

    Notes
    -----
    This fixed engineering signal is not a significance test, fairness audit
    or proof that prediction quality has changed. Zero-scale inputs use an
    epsilon denominator, so any material shift is explicitly flagged.
    """
    if not np.isfinite(threshold) or threshold <= 0 or np.iscomplexobj(features):
        raise ValueError("Use real features and a finite positive threshold")
    x = np.asarray(features, dtype=float)
    mean = np.asarray(reference["mean"], dtype=float)
    scale = np.asarray(reference["scale"], dtype=float)
    names = list(reference["feature_names"])
    if (
        x.ndim != 2
        or not len(x)
        or x.shape[1] != len(names)
        or mean.shape != (len(names),)
        or scale.shape != mean.shape
        or not np.isfinite(x).all()
        or not np.isfinite(mean).all()
        or not np.isfinite(scale).all()
        or (scale < 0).any()
    ):
        raise ValueError("Features and finite reference statistics must align")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        shift = np.abs((x / len(x)).sum(axis=0) - mean)
        shift /= np.maximum(scale, np.finfo(float).eps)
    return {
        "observations": len(x),
        "feature_names": names,
        "standardized_mean_shift": shift.tolist(),
        "maximum_shift": float(shift.max()),
        "threshold": float(threshold),
        "alert": bool((shift > threshold).any()),
    }
