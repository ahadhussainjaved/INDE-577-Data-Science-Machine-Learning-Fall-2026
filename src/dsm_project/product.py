"""Frozen educational concrete model and development-only artifact producer."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.data.splitting import split_grouped_dataset

PRODUCT_NAME = "Machine Learning Investigation Workbench"
PRODUCT_VERSION = "1.0.0"
FEATURE_NAMES = (
    "cement",
    "blast_furnace_slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
    "age",
)
FEATURE_UNITS = {name: "kg/m³" for name in FEATURE_NAMES} | {"age": "days"}
DATA_SHA256 = "710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4"
MODEL_PARAMETERS = {
    "n_estimators": 40,
    "max_depth": 8,
    "min_samples_leaf": 3,
    "max_features": "sqrt",
    "random_state": 438,
}
ESTIMATOR_TYPE = (
    "dsm_project.algorithms.student.random_forest.NumpyRandomForestRegressor"
)
EDUCATIONAL_SCOPE = (
    "Educational concrete-strength demonstration. Predictions are estimates in MPa, "
    "not structural certification, mix-design approval, safety advice, or clinical use."
)
QUALITY_GATE_CHECKS = (
    "finite_predictions",
    "rmse_beats_baseline",
    "mae_beats_baseline",
    "serialized_contract_valid",
    "artifact_tests_passed",
)


def has_passed_quality_gate(metadata: dict[str, Any]) -> bool:
    """Return whether every independent concrete promotion condition passed.

    Parameters
    ----------
    metadata
        Product manifest containing a complete independent quality gate.

    Returns
    -------
    bool
        True only for the eligible method, passed status, and six strict true
        booleans. Missing, pending, failed, or contradictory evidence is false.
    """
    if not isinstance(metadata, dict):
        return False
    gate = metadata.get("quality_gate")
    return (
        isinstance(gate, dict)
        and gate.get("status") == "passed"
        and gate.get("eligible_method") == "concrete_random_forest"
        and all(
            type(gate.get(check)) is bool and gate[check] is True
            for check in (*QUALITY_GATE_CHECKS, "passed")
        )
    )


def make_product_estimator() -> Pipeline:
    """Return the frozen, unfitted imputation/scaling/NumPy forest pipeline.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Median imputation, standard scaling, and the owned 40-tree regressor.

    Notes
    -----
    Fit the whole pipeline on development training plus validation only.
    This factory never accesses observations or final-test data.
    """
    from dsm_project.experiments.final_evaluation import make_frozen_pipeline

    return make_frozen_pipeline("concrete_random_forest", development_rows=850)


def canonical_hash(document: Any) -> str:
    """Return a SHA-256 of stable, finite JSON without formatting differences."""
    encoded = json.dumps(
        document,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def source_identity(root: Path) -> dict[str, Any]:
    """Describe source bytes independently of a potentially uncommitted checkout."""
    files = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((root / "src" / "dsm_project").rglob("*"))
        if path.is_file() and path.suffix in {".py", ".html", ".json"}
    }
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"commit": commit, "sha256": canonical_hash(files), "files": files}


def _profile(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    return {
        name: {
            "minimum": float(frame[name].min()),
            "maximum": float(frame[name].max()),
            "mean": float(frame[name].mean()),
            "standard_deviation": float(frame[name].std(ddof=0)),
            "median": float(frame[name].median()),
        }
        for name in FEATURE_NAMES
    }


def train_product_bundle(
    config_path: str | Path,
    output_directory: str | Path,
    *,
    final_report: str | Path | None = None,
) -> Path:
    """Train the fixed educational model using development partitions only.

    Parameters
    ----------
    config_path
        Concrete configuration with the established grouped split and seed 438.
    output_directory
        New artifact directory for the fitted pipeline and integrity manifest.
    final_report
        Optional independently produced final-evaluation receipt. This function
        never creates, scores, or reruns final evaluation.

    Returns
    -------
    pathlib.Path
        Directory containing model.joblib and manifest.json.

    Raises
    ------
    ValueError
        If the data checksum, feature contract, or fixed split has changed.

    Notes
    -----
    Only selected development features/targets enter fitting and profiling.
    Final-test positions are not indexed, transformed, predicted, or scored.
    """
    from dsm_project.artifacts.product import save_product_bundle
    from dsm_project.experiments.final_evaluation import (
        development_positions,
        read_final_receipt,
    )

    report = read_final_receipt(final_report) if final_report is not None else None

    config = load_config(config_path)
    if (
        config.dataset["adapter"] != "concrete_excel"
        or tuple(config.dataset["feature_columns"]) != FEATURE_NAMES
        or config.tasks["regression"]["target"] != "compressive_strength"
        or config.split
        != {
            "random_state": 438,
            "test_fraction": 0.2,
            "validation_fraction": 0.2,
            "group_columns": list(FEATURE_NAMES[:-1]),
        }
    ):
        raise ValueError(
            "Product requires the frozen concrete feature and split contract"
        )
    data_path = config.root / str(config.dataset["path"])
    data_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()
    if data_hash != DATA_SHA256:
        raise ValueError("Concrete data checksum differs from the verified UCI source")
    dataset = load_project_dataset(config)
    partitions = split_grouped_dataset(dataset, config)
    positions = development_positions(
        partitions,
        total_rows=len(dataset.observations),
        expected_development=850,
        expected_test=180,
    )
    development = dataset.observations.iloc[positions]
    features = development.loc[:, list(FEATURE_NAMES)]
    estimator = make_product_estimator()
    estimator.fit(features, development["compressive_strength"].to_numpy())
    group_values = sorted(
        {
            tuple(float(value) for value in row)
            for row in development.loc[:, list(FEATURE_NAMES[:-1])].to_numpy()
        }
    )
    configuration = {
        "project": config.project,
        "dataset": config.dataset,
        "tasks": config.tasks,
        "split": config.split,
    }
    metadata: dict[str, Any] = {
        "schema_version": 1,
        "product_name": PRODUCT_NAME,
        "product_version": PRODUCT_VERSION,
        "source_version": PRODUCT_VERSION,
        "model_name": "owned_numpy_random_forest_regressor",
        "estimator_type": ESTIMATOR_TYPE,
        "estimator_parameters": dict(MODEL_PARAMETERS),
        "preprocessing": ["median_imputation", "standard_scaling"],
        "feature_names": list(FEATURE_NAMES),
        "feature_units": FEATURE_UNITS,
        "prediction_unit": "MPa",
        "educational_scope": EDUCATIONAL_SCOPE,
        "dataset": asdict(dataset.provenance),
        "data_sha256": data_hash,
        "configuration": configuration,
        "configuration_sha256": canonical_hash(configuration),
        "source_code": source_identity(config.root),
        "training": {
            "partition": "development_train_plus_validation",
            "rows": len(development),
            "groups": len(group_values),
            "row_identity_sha256": canonical_hash(
                sorted(development[dataset.identifier].astype(int).tolist())
            ),
            "group_identity_sha256": canonical_hash(group_values),
            "final_test_used": False,
        },
        "reference_feature_profile": _profile(features),
        "training_profile": {
            "feature_names": list(FEATURE_NAMES),
            "rows": len(features),
            "mean": features.mean().astype(float).tolist(),
            "scale": features.std(ddof=0).astype(float).tolist(),
        },
        "versions": {"python": platform.python_version()}
        | {
            name: version(name)
            for name in ("numpy", "pandas", "scikit-learn", "joblib")
        },
        "quality_gate": {"status": "pending", "reason": "No final receipt supplied"},
    }
    if final_report is not None and report is not None:
        report_path = Path(final_report)
        metadata["final_evaluation_receipt"] = {
            "sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
            "report": report,
        }
        gate = report.get("quality_gate", {})
        checks = (*QUALITY_GATE_CHECKS, "passed")
        if (
            gate.get("eligible_method") != "concrete_random_forest"
            or any(type(gate.get(check)) is not bool for check in checks)
            or gate["passed"] != all(gate[check] for check in checks[:-1])
        ):
            raise ValueError("Final receipt has an invalid concrete promotion gate")
        metadata["quality_gate"] = {
            **gate,
            "status": "passed" if gate["passed"] else "failed",
        }
    return save_product_bundle(estimator, metadata, output_directory)
