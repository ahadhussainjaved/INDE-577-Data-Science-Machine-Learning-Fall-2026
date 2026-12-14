"""Integrity-checked educational artifacts from trusted local/release sources.

SHA-256 checks detect corruption; they do not authenticate a publisher. Joblib
can execute code. Never load an untrusted artifact, even if its hashes match.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from dsm_project.algorithms.student.random_forest import NumpyRandomForestRegressor
from dsm_project.data.preprocessing import ZeroAsMissing
from dsm_project.product import (
    ESTIMATOR_TYPE,
    FEATURE_NAMES,
    FEATURE_UNITS,
    MODEL_PARAMETERS,
    PRODUCT_NAME,
    PRODUCT_VERSION,
    QUALITY_GATE_CHECKS,
    canonical_hash,
    has_passed_quality_gate,
)


@dataclass(frozen=True)
class ProductBundle:
    """A fitted pipeline and the verified manifest defining its contract."""

    estimator: Pipeline
    metadata: dict[str, Any]


def _validate_manifest(metadata: dict[str, Any]) -> None:
    required = {
        "schema_version",
        "product_name",
        "product_version",
        "source_version",
        "model_name",
        "estimator_type",
        "estimator_parameters",
        "preprocessing",
        "feature_names",
        "feature_units",
        "prediction_unit",
        "educational_scope",
        "dataset",
        "data_sha256",
        "configuration",
        "configuration_sha256",
        "source_code",
        "training",
        "reference_feature_profile",
        "versions",
        "quality_gate",
        "model_sha256",
        "artifact_id",
    }
    if not isinstance(metadata, dict) or required - set(metadata):
        raise ValueError("Product manifest is missing required identity fields")
    expected = {
        "schema_version": 1,
        "product_name": PRODUCT_NAME,
        "product_version": PRODUCT_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "feature_units": FEATURE_UNITS,
        "estimator_type": ESTIMATOR_TYPE,
        "estimator_parameters": MODEL_PARAMETERS,
        "prediction_unit": "MPa",
        "preprocessing": ["median_imputation", "standard_scaling"],
    }
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError(
            "Product manifest has an unsupported feature or estimator contract"
        )
    for key in ("model_sha256", "data_sha256", "configuration_sha256"):
        value = metadata[key]
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError("Product manifest contains an invalid SHA-256")
    identity = {key: value for key, value in metadata.items() if key != "artifact_id"}
    if metadata["artifact_id"] != "sha256:" + canonical_hash(identity):
        raise ValueError(
            "Product manifest artifact identity does not match its contents"
        )
    if metadata["configuration_sha256"] != canonical_hash(metadata["configuration"]):
        raise ValueError("Product configuration integrity check failed")
    source = metadata["source_code"]
    if (
        not isinstance(source, dict)
        or not isinstance(source.get("files"), dict)
        or source.get("sha256") != canonical_hash(source["files"])
    ):
        raise ValueError("Product source identity integrity check failed")
    training = metadata["training"]
    if (
        not isinstance(training, dict)
        or training.get("partition") != "development_train_plus_validation"
        or training.get("final_test_used") is not False
    ):
        raise ValueError("Product training partition is not development-only")
    gate = metadata["quality_gate"]
    if not isinstance(gate, dict):
        raise ValueError("Product quality gate must be an object")
    status = gate.get("status")
    if status == "pending":
        if "passed" in gate and gate["passed"] is not False:
            raise ValueError("A pending quality gate cannot claim approval")
    elif status in ("passed", "failed"):
        checks = (*QUALITY_GATE_CHECKS, "passed")
        if (
            gate.get("eligible_method") != "concrete_random_forest"
            or any(type(gate.get(check)) is not bool for check in checks)
            or gate["passed"] != all(gate[check] for check in QUALITY_GATE_CHECKS)
            or (status == "passed") != gate["passed"]
            or (status == "passed" and not has_passed_quality_gate(metadata))
        ):
            raise ValueError("Product quality gate has inconsistent approval evidence")
    else:
        raise ValueError("Product quality gate has an unsupported status")


def _validate_estimator(estimator: Any) -> None:
    if type(estimator) is not Pipeline or list(estimator.named_steps) != [
        "preprocess",
        "estimator",
    ]:
        raise ValueError("Product artifact does not contain the expected pipeline")
    if type(estimator.named_steps["preprocess"]) is not Pipeline:
        raise ValueError("Product preprocessing must be a fitted pipeline")
    steps = estimator.named_steps["preprocess"].named_steps
    model = estimator.named_steps["estimator"]
    if (
        list(steps) != ["zero_as_missing", "imputer", "scaler"]
        or type(steps["zero_as_missing"]) is not ZeroAsMissing
        or tuple(steps["zero_as_missing"].columns) != ()
        or type(steps["imputer"]) is not SimpleImputer
        or steps["imputer"].strategy != "median"
        or not steps["imputer"].keep_empty_features
        or type(steps["scaler"]) is not StandardScaler
        or type(model) is not NumpyRandomForestRegressor
        or any(
            model.get_params()[key] != value for key, value in MODEL_PARAMETERS.items()
        )
    ):
        raise ValueError(
            "Product artifact estimator settings differ from the frozen contract"
        )
    for step in steps.values():
        check_is_fitted(step)
    check_is_fitted(model)
    if estimator.n_features_in_ != len(FEATURE_NAMES) or not np.array_equal(
        estimator.feature_names_in_, FEATURE_NAMES
    ):
        raise ValueError("Product estimator feature order differs from the manifest")


def save_product_bundle(
    estimator: Pipeline,
    metadata: dict[str, Any],
    directory: str | Path,
) -> Path:
    """Save a fitted product with a canonical manifest and model-byte checksum.

    Parameters
    ----------
    estimator, metadata
        Frozen fitted pipeline and development-only provenance.
    directory
        Empty or new destination; existing artifacts are never overwritten.

    Returns
    -------
    pathlib.Path
        Created artifact directory.
    """
    _validate_estimator(estimator)
    output = Path(directory)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Product artifact directory must be empty")
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "model.joblib"
    joblib.dump(estimator, model_path, compress=3)
    document = dict(metadata)
    document.pop("artifact_id", None)
    document["model_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    document["artifact_id"] = "sha256:" + canonical_hash(document)
    _validate_manifest(document)
    (output / "manifest.json").write_text(
        json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return output


def load_product_bundle(
    directory: str | Path,
    *,
    expected_manifest_sha256: str | None = None,
) -> ProductBundle:
    """Validate manifest, contract, and bytes before trusted deserialization.

    Parameters
    ----------
    directory
        Trusted local or release artifact directory, never user-uploaded files.
    expected_manifest_sha256
        Optional manifest-byte checksum from a trusted active-artifact pointer.

    Returns
    -------
    ProductBundle
        Verified metadata and fitted prediction pipeline.

    Raises
    ------
    ValueError
        If metadata, model bytes, or fitted feature contract differ.

    Notes
    -----
    Checksums detect corruption and are not signatures or authentication.
    Joblib deserialization is performed only after all non-executable checks.
    """
    source = Path(directory)
    manifest_path, model_path = source / "manifest.json", source / "model.joblib"
    if not manifest_path.is_file() or not model_path.is_file():
        raise FileNotFoundError("Incomplete product artifact directory")
    if manifest_path.stat().st_size > 2_000_000:
        raise ValueError("Product manifest exceeds the supported size")
    manifest_bytes = manifest_path.read_bytes()
    if (
        expected_manifest_sha256 is not None
        and hashlib.sha256(manifest_bytes).hexdigest() != expected_manifest_sha256
    ):
        raise ValueError("Product manifest checksum differs from the active pointer")
    metadata = json.loads(manifest_bytes.decode("utf-8"))
    _validate_manifest(metadata)
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != metadata["model_sha256"]:
        raise ValueError("Product model checksum mismatch; deserialization refused")
    estimator = joblib.load(model_path)
    _validate_estimator(estimator)
    return ProductBundle(estimator=estimator, metadata=metadata)
