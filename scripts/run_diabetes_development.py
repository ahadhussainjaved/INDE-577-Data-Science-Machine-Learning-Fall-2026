"""Reproduce the fixed diabetes development protocol and retain its evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from download_diabetes import verify_checksum

from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.experiments.diabetes import (
    DiabetesDevelopmentResult,
    evaluate_diabetes_development,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    "src/dsm_project/algorithms/student/neighbors.py",
    "src/dsm_project/data/diabetes_adapter.py",
    "src/dsm_project/data/preprocessing.py",
    "src/dsm_project/data/stratified_splitting.py",
    "src/dsm_project/experiments/diabetes.py",
    "scripts/run_diabetes_development.py",
)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _git_revision() -> str | None:
    try:
        process = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    return process.stdout.strip() if process.returncode == 0 else None


def write_development_reports(
    result: DiabetesDevelopmentResult,
    output_dir: Path,
    run_metadata: dict[str, Any],
) -> None:
    """Retain scores, timings, predictions, and reproducibility metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "cv_results.csv": result.cv_results,
        "cv_summary.csv": result.cv_summary.drop(columns=["params"]),
        "cv_timings.csv": result.cv_timings,
        "validation_metrics.csv": result.metrics,
    }
    for filename, table in tables.items():
        table.to_csv(output_dir / filename, index=False)

    predictions = pd.DataFrame(
        {
            "row_position": result.partitions.validation,
            "observed": result.observed,
        }
    )
    for name in result.predictions:
        predictions[f"{name}__prediction"] = result.predictions[name]
        predictions[f"{name}__positive_probability"] = result.probabilities[name]
    predictions.to_csv(output_dir / "validation_predictions.csv", index=False)

    metadata = {
        "run": run_metadata,
        "configuration": result.configuration,
        "selected_params": result.selected_params,
        "partition_counts": {
            "training": len(result.partitions.train),
            "validation": len(result.partitions.validation),
            "reserved_test": len(result.partitions.test),
        },
        "cv_partitions": [
            {"fold": fold, "train_positions": train, "validation_positions": held}
            for fold, (train, held) in enumerate(result.cv_partitions)
        ],
        "cv_fitted_statistics": result.cv_fitted_statistics,
        "final_test_transformed": False,
        "final_test_evaluated": False,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(
            metadata,
            default=_json_default,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    """Run the declared protocol and save evidence without final-test scoring."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/diabetes.toml"),
        help="Diabetes configuration, normally used from the repository root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/diabetes-development"),
        help="Directory for generated development reports.",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    data_path = config.root / str(config.dataset["path"])
    contents = data_path.read_bytes()
    verify_checksum(contents)

    dataset = load_project_dataset(config)
    result = evaluate_diabetes_development(dataset, config)
    verify_checksum(data_path.read_bytes())
    metadata = {
        "created_at": datetime.now(ZoneInfo("America/Chicago")).isoformat(),
        "python_version": platform.python_version(),
        "source_revision": _git_revision(),
        "source_sha256": {
            relative: hashlib.sha256(
                (PROJECT_ROOT / relative).read_bytes()
            ).hexdigest()
            for relative in SOURCE_FILES
        },
        "dataset_sha256": hashlib.sha256(contents).hexdigest(),
        "config_sha256": hashlib.sha256(config.path.read_bytes()).hexdigest(),
    }
    write_development_reports(result, args.output_dir, metadata)
    print("Selected settings:", json.dumps(result.selected_params, sort_keys=True))
    selected = result.cv_summary.loc[
        (result.cv_summary["n_neighbors"] == result.selected_params["n_neighbors"])
        & (result.cv_summary["metric"] == result.selected_params["metric"])
        & (result.cv_summary["weights"] == result.selected_params["weights"])
    ].iloc[0]
    print(
        "Training CV balanced accuracy: "
        f"{selected['mean_balanced_accuracy']:.6f}; "
        f"fold SD: {selected['std_balanced_accuracy']:.6f}"
    )
    print(result.metrics.to_string(index=False))
    print(f"Retained candidate/fold records: {len(result.cv_results)}")
    print(f"Reports written to: {args.output_dir.resolve()}")
    print("Reserved final-test features were not transformed or scored.")


if __name__ == "__main__":
    main()
