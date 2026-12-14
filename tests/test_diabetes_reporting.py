"""Check development report retention and checksum enforcement."""

import json
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from dsm_project.config import load_config
from dsm_project.contracts import (
    DatasetProvenance,
    ProjectDataset,
    TaskDefinition,
    TaskKind,
)
from dsm_project.experiments.diabetes import evaluate_diabetes_development

ROOT = Path(__file__).parents[1]


def test_reports_retain_candidates_predictions_and_reproducibility(
    tmp_path, monkeypatch
):
    """Round-trip actual constructed-data evidence through the report writer."""
    config = load_config("configs/diabetes.toml")
    rng = np.random.default_rng(291)
    frame = pd.DataFrame(
        rng.uniform(10, 30, size=(20, 8)),
        columns=config.dataset["feature_columns"],
    )
    frame["Pregnancies"] = np.arange(20) % 5
    frame["Age"] = 21 + np.arange(20)
    frame["Outcome"] = np.arange(20) % 2
    frame.insert(0, "observation_id", np.arange(1, 21))
    task = TaskDefinition(
        name="constructed classification",
        kind=TaskKind.CLASSIFICATION,
        feature_columns=tuple(config.dataset["feature_columns"]),
        target_column="Outcome",
        metric="balanced_accuracy",
    )
    dataset = ProjectDataset(
        observations=frame,
        identifier="observation_id",
        tasks={"classification": task},
        provenance=DatasetProvenance(
            name="Constructed data",
            source="Unit test",
            license="Project fixture",
            observation_unit="one generated row",
        ),
    )
    result = evaluate_diabetes_development(
        dataset,
        config,
        neighbor_counts=(1,),
        metrics=("euclidean",),
        weights=("uniform",),
        cv_splits=2,
    )
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    runner = runpy.run_path(str(ROOT / "scripts/run_diabetes_development.py"))
    output = tmp_path / "reports"
    runner["write_development_reports"](
        result, output, {"dataset_sha256": "constructed-test-data"}
    )

    pd.testing.assert_frame_equal(
        pd.read_csv(output / "cv_results.csv"),
        result.cv_results,
        check_dtype=False,
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(output / "cv_summary.csv"),
        result.cv_summary.drop(columns=["params"]),
        check_dtype=False,
    )
    predictions = pd.read_csv(output / "validation_predictions.csv")
    np.testing.assert_array_equal(predictions["observed"], result.observed)
    np.testing.assert_array_equal(
        predictions["row_position"], result.partitions.validation
    )
    for name in result.predictions:
        np.testing.assert_array_equal(
            predictions[f"{name}__prediction"], result.predictions[name]
        )
    metadata = json.loads((output / "run_metadata.json").read_text())
    assert metadata["selected_params"] == result.selected_params
    assert metadata["cv_fitted_statistics"] == list(result.cv_fitted_statistics)
    assert metadata["run"]["dataset_sha256"] == "constructed-test-data"
    assert metadata["final_test_evaluated"] is False
    assert metadata["final_test_transformed"] is False
    assert len(metadata["cv_partitions"]) == 2
    assert (output / "cv_timings.csv").is_file()
    assert (output / "validation_metrics.csv").is_file()


def test_cli_rejects_unverified_data_before_creating_reports(tmp_path):
    """A changed dataset must fail before any experiment output is produced."""
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_path = config_dir / "diabetes.toml"
    config_path.write_text(
        (ROOT / "configs/diabetes.toml").read_text(), encoding="utf-8"
    )
    data_dir = tmp_path / "data/local/diabetes"
    data_dir.mkdir(parents=True)
    (data_dir / "diabetes.csv").write_bytes(b"unverified dataset contents")
    output = tmp_path / "reports"

    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            str(ROOT / "scripts/run_diabetes_development.py"),
            "--config",
            str(config_path),
            "--output-dir",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert completed.returncode != 0
    assert "checksum mismatch" in completed.stderr
    assert not output.exists()
