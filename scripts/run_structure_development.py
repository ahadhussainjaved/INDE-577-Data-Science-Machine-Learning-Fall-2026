"""Reproduce and retain the fixed Wine/Mall exploratory structure evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import load_wine

from dsm_project.data.mall_customers import EXPECTED_SHA256, load_mall_customers
from dsm_project.experiments.structure import evaluate_mall_structure, evaluate_wine_pca

ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    "src/dsm_project/algorithms/student/decomposition.py",
    "src/dsm_project/algorithms/student/clustering.py",
    "src/dsm_project/data/mall_customers.py",
    "src/dsm_project/experiments/structure.py",
    "scripts/run_structure_development.py",
    "docs/REMAINING_DATASETS.md",
)


def _source_hashes() -> dict[str, str]:
    return {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in SOURCE_FILES
    }


def main() -> None:
    """Run the fixed descriptive grids and write tables plus audit metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "artifacts" / "structure-development"
    )
    arguments = parser.parse_args()
    source_hashes = _source_hashes()
    started = datetime.now(UTC).isoformat()
    start = perf_counter()
    mall_path = ROOT / "data/local/mall_customers/Mall_Customers.csv"
    mall = load_mall_customers(mall_path)
    wine = load_wine()
    pca = evaluate_wine_pca(wine.data)
    clustering = evaluate_mall_structure(mall)
    if _source_hashes() != source_hashes:
        raise RuntimeError("Structure experiment source changed during the run")
    # Recheck exact source bytes before writing a report.
    if hashlib.sha256(mall_path.read_bytes()).hexdigest() != EXPECTED_SHA256:
        raise RuntimeError("Mall data identity changed during the run")
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "structure_wine_pca.csv": pca.metrics,
        "structure_wine_stability.csv": pca.stability,
        "structure_mall_kmeans.csv": clustering.kmeans_results,
        "structure_mall_dbscan.csv": clustering.dbscan_results,
        "structure_initialization.csv": clustering.initialization_sensitivity,
        "structure_stability.csv": clustering.stability,
    }
    for filename, table in tables.items():
        table.to_csv(arguments.output_dir / filename, index=False)
    revision = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    metadata = {
        "started_at_utc": started,
        "elapsed_seconds": perf_counter() - start,
        "source_commit": revision.stdout.strip() if revision.returncode == 0 else None,
        "source_sha256": source_hashes,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "scope": "Full-table exploratory reconstruction and clustering; no holdout",
        "supervised_final_test_transformed": False,
        "supervised_final_test_scored": False,
        "wine": {
            "loader": "sklearn.datasets.load_wine",
            "observations": len(wine.data),
            "features": list(wine.feature_names),
            "class_labels_used_for_fit": False,
            "numeric_sha256": hashlib.sha256(
                np.asarray(wine.data, dtype="<f8", order="C").tobytes()
            ).hexdigest(),
            "component_counts": list(pca.models),
            "stability_seeds": [439, 440, 441, 442, 443],
            "stability_fraction": 0.8,
            "stability_scaler": (
                "Full-table scaling held fixed; conditional sensitivity"
            ),
            "scaler_mean": pca.scaler.mean_.tolist(),
            "scaler_scale": pca.scaler.scale_.tolist(),
        },
        "mall": {
            "source_sha256": EXPECTED_SHA256,
            "observations": len(mall.observations),
            "kmeans_features": ["Annual Income (k$)", "Spending Score (1-100)"],
            "dbscan_features": ["Age", "Annual Income (k$)", "Spending Score (1-100)"],
            "excluded_fields": ["CustomerID", "Gender"],
            "random_state": 438,
            "primary_n_init": 10,
            "stability_seeds": [439, 440, 441, 442, 443],
            "stability_fraction": 0.8,
            "subsample_scaler_refitted": True,
            "scalers": {
                name: {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}
                for name, scaler in clustering.scalers.items()
            },
            "kmeans_labels": {
                str(k): model.labels_.tolist()
                for k, model in clustering.kmeans_models.items()
            },
            "kmeans_centers_standardized": {
                str(k): model.cluster_centers_.tolist()
                for k, model in clustering.kmeans_models.items()
            },
            "dbscan_labels": {
                f"eps={eps};min_samples={minimum}": model.labels_.tolist()
                for (eps, minimum), model in clustering.dbscan_models.items()
            },
        },
        "tables_sha256": {
            filename: hashlib.sha256(
                (arguments.output_dir / filename).read_bytes()
            ).hexdigest()
            for filename in tables
        },
    }
    destination = arguments.output_dir / "structure_run_metadata.json"
    destination.write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(pca.metrics.to_string(index=False))
    print(clustering.kmeans_results.to_string(index=False))
    print(clustering.dbscan_results.to_string(index=False))
    print("Retained initialization rows:", len(clustering.initialization_sensitivity))
    print("Retained subsample rows:", len(clustering.stability))
    print("Exploratory scope only. Supervised final tests were not scored.")
    print("Evidence directory:", arguments.output_dir.resolve())


if __name__ == "__main__":
    main()
