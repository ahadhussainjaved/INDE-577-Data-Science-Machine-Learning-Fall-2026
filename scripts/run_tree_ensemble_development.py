"""Reproduce the frozen tree/ensemble comparisons and retain all candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.experiments.tree_ensembles import evaluate_tree_ensemble_development

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "classification_tree": "diabetes",
    "regression_tree": "concrete",
    "random_forest_regression": "concrete",
    "adaboost": "breast_cancer",
}
EXPECTED_HASHES = {
    "diabetes": "b78029447fae2743b3218bb2b76ef0d04afe8d7e55ce2faf4d1ec82d8f8ae8ac",
    "concrete": "710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4",
}


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def run_suite(output: Path, root: Path = ROOT) -> dict[str, Any]:
    """Run the frozen grids, verify input identity, and write retained evidence.

    Parameters
    ----------
    output : Path
        Destination for CSVs and run metadata. Existing files are overwritten.
    root : Path, optional
        Repository containing the package and established configurations.

    Returns
    -------
    dict
        Versioned metadata with selected settings, source/data hashes,
        original-position folds and fitted preprocessing statistics.

    Raises
    ------
    ValueError
        If a local downloaded dataset has an unexpected checksum.
    """
    configurations = {
        name: load_config(root / "configs" / f"{name}.toml")
        for name in set(CASES.values())
    }
    data_hashes = {}
    for name, expected in EXPECTED_HASHES.items():
        path = root / str(configurations[name].dataset["path"])
        actual = _hash(path)
        if actual != expected:
            raise ValueError(f"{name} checksum mismatch; use the verified downloader")
        data_hashes[name] = {
            "sha256": actual,
            "relative_path": str(path.relative_to(root)),
        }
    datasets = {
        name: load_project_dataset(config) for name, config in configurations.items()
    }
    breast_cancer = datasets["breast_cancer"]
    features = list(breast_cancer.tasks["classification"].feature_columns)
    data_hashes["breast_cancer"] = {
        "sha256": hashlib.sha256(
            np.ascontiguousarray(
                breast_cancer.observations[features].to_numpy(dtype="<f8")
            ).tobytes()
            + np.ascontiguousarray(
                breast_cancer.observations["is_malignant"].to_numpy(dtype="<i8")
            ).tobytes()
        ).hexdigest(),
        "identity_rule": (
            "ordered 30-feature float64 little-endian bytes then "
            "is_malignant int64 bytes"
        ),
        "loader": "sklearn.datasets.load_breast_cancer",
    }
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )
    fingerprints = (
        "docs/TREE_ENSEMBLE_PROTOCOL.md",
        "src/dsm_project/experiments/tree_ensembles.py",
        "src/dsm_project/algorithms/student/trees.py",
        "src/dsm_project/algorithms/student/random_forest.py",
        "src/dsm_project/algorithms/student/adaboost.py",
        "src/dsm_project/data/preprocessing.py",
        "src/dsm_project/data/splitting.py",
        "src/dsm_project/data/stratified_splitting.py",
        "scripts/run_tree_ensemble_development.py",
        "configs/diabetes.toml",
        "configs/concrete.toml",
        "configs/breast_cancer.toml",
    )
    metadata = {
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "source_commit": completed.stdout.strip()
        if completed.returncode == 0
        else None,
        "source_file_sha256": {path: _hash(root / path) for path in fingerprints},
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "data": data_hashes,
        "methods": {},
        "final_test_transformed": False,
        "final_test_scored": False,
        "interpretation": (
            "Development evidence. Existing validation sets are not independent "
            "confirmation after prior inspection."
        ),
    }
    output.mkdir(parents=True, exist_ok=True)
    for method, dataset_name in CASES.items():
        config, dataset = configurations[dataset_name], datasets[dataset_name]
        result = evaluate_tree_ensemble_development(dataset, config, method=method)
        for suffix, table in (
            ("cv_results", result.cv_results),
            ("cv_summary", result.cv_summary),
            ("metrics", result.metrics),
        ):
            table.to_csv(output / f"{method}_{suffix}.csv", index=False)
        validation = dataset.observations.iloc[result.partitions.validation]
        predicted = pd.DataFrame(
            {
                "observation_id": validation[dataset.identifier].to_numpy(),
                "observed": result.observed,
            }
        )
        for name, values in result.predictions.items():
            predicted[f"{name}:prediction"] = values
            if name in result.probabilities:
                predicted[f"{name}:positive_probability"] = result.probabilities[name]
        predicted.to_csv(output / f"{method}_validation_predictions.csv", index=False)
        metadata["methods"][method] = {
            "dataset": dataset_name,
            "configuration": result.configuration,
            "partitions": {
                key: getattr(result.partitions, key).tolist()
                for key in ("train", "validation", "test")
            },
            "cv_preprocessing_statistics": result.cv_preprocessing_statistics,
            "validation_metrics": result.metrics.to_dict("records"),
        }
        print(method, "selected:", result.selected_params, flush=True)
        print(result.metrics.to_string(index=False), flush=True)
    # Reject changed downloaded data before declaring a completed run.
    for name, expected in EXPECTED_HASHES.items():
        if _hash(root / str(configurations[name].dataset["path"])) != expected:
            raise ValueError(f"{name} changed while the audit was running")
    destination = output / "run_metadata.json"
    destination.write_text(
        json.dumps(metadata, default=_json_value, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        "This development run does not transform or score final-test observations. "
        "The completed final audit is recorded in docs/final_evaluation_report.md."
    )
    return metadata


def main() -> None:
    """Write the complete frozen development evidence to the requested folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "tree-ensemble-development",
    )
    args = parser.parse_args()
    run_suite(args.output_dir)


if __name__ == "__main__":
    main()
