"""Constructed-data checks for the frozen final procedure; no real data access."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from dsm_project.experiments import final_evaluation as final


def _partitions() -> SimpleNamespace:
    return SimpleNamespace(
        train=np.array([0, 2, 3]),
        validation=np.array([1, 4]),
        test=np.array([5, 6]),
    )


def test_development_union_covers_training_and_validation_without_test() -> None:
    positions = final.development_positions(
        _partitions(), total_rows=7, expected_development=5, expected_test=2
    )
    np.testing.assert_array_equal(positions, np.arange(5))
    assert not np.intersect1d(positions, _partitions().test).size


@pytest.mark.parametrize("defect", ["overlap", "omission", "count", "float"])
def test_partition_guard_rejects_overlap_omissions_or_sample_changes(
    defect: str,
) -> None:
    partitions = _partitions()
    if defect == "overlap":
        partitions.test[0] = 0
    elif defect == "omission":
        partitions.validation = np.array([1])
    elif defect == "float":
        partitions.train = partitions.train.astype(float)
    with pytest.raises(ValueError):
        final.development_positions(
            partitions,
            total_rows=7,
            expected_development=6 if defect == "count" else 5,
            expected_test=2,
        )


def test_concrete_refit_preprocessing_learns_all_development_and_excludes_test() -> (
    None
):
    features = pd.DataFrame(
        np.arange(56).reshape(7, 8).astype(float), columns=list("abcdefgh")
    )
    features.iloc[5:] = 100000
    positions = final.development_positions(_partitions(), total_rows=7)
    pipeline = final.make_frozen_pipeline(
        "concrete_random_forest", development_rows=len(positions)
    )
    pipeline.fit(features.iloc[positions], np.arange(5, dtype=float))
    preprocess = pipeline.named_steps["preprocess"]
    np.testing.assert_allclose(
        preprocess.named_steps["scaler"].mean_, features.iloc[:5].mean()
    )
    assert pipeline.named_steps["estimator"].n_estimators == 40
    assert preprocess.named_steps["zero_as_missing"].zero_as_missing_columns_ == ()


@pytest.mark.parametrize("method", final.FROZEN_METHODS)
@pytest.mark.parametrize("reference", [False, True])
def test_all_frozen_estimators_construct_without_reading_datasets(
    method: str, reference: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("A constructor opened real observations")

    monkeypatch.setattr(final, "load_project_dataset", forbidden)
    monkeypatch.setattr(final, "load_fashion_mnist", forbidden)
    model = final.make_frozen_pipeline(
        method, development_rows=455, reference=reference
    )
    assert callable(model.fit)


def test_logistic_reference_matches_refit_sample_count() -> None:
    pipeline = final.make_frozen_pipeline(
        "breast_cancer_logistic", development_rows=455, reference=True
    )
    assert pytest.approx(1 / (455 * 0.01)) == pipeline[-1].C


def test_packaged_frozen_settings_equal_project_configuration() -> None:
    assert final.load_frozen_settings() == final.load_frozen_settings(final.ROOT)


def test_factory_works_without_project_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(final, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    pipeline = final.make_frozen_pipeline(
        "concrete_random_forest", development_rows=850
    )
    assert pipeline.named_steps["estimator"].n_estimators == 40


def test_project_configuration_resource_drift_is_rejected(tmp_path: Path) -> None:
    settings = final.load_frozen_settings()
    config = tmp_path / "configs/final_evaluation.json"
    resource = tmp_path / "src/dsm_project/resources/final_evaluation.json"
    config.parent.mkdir(parents=True)
    resource.parent.mkdir(parents=True)
    config.write_text(json.dumps(settings))
    settings["seed"] = 999
    resource.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="package resource differ"):
        final.load_frozen_settings(tmp_path)


def test_receipt_reservation_refuses_any_existing_run(tmp_path: Path) -> None:
    output = tmp_path / "final"
    path = final.create_run_receipt(output, {"protocol_commit": "fixed"})
    assert json.loads(path.read_text())["status"] == "started"
    saved = path.read_bytes()
    with pytest.raises(FileExistsError):
        final.create_run_receipt(output, {"protocol_commit": "replacement"})
    assert path.read_bytes() == saved


def test_protocol_hash_guard_requires_committed_source_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    relative = "protocol.md"
    (tmp_path / relative).write_text("frozen\n")
    monkeypatch.setattr(final, "PROTOCOL_PATHS", (relative,))
    monkeypatch.setattr(final, "load_frozen_settings", lambda root: {"methods": {}})
    monkeypatch.setattr(
        final.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout=b"frozen\n"),
    )
    hashes = final.verify_protocol_commit(tmp_path, "before-test")
    assert hashes[relative] == final.sha256_file(tmp_path / relative)
    (tmp_path / relative).write_text("changed\n")
    with pytest.raises(ValueError, match="differs from frozen"):
        final.verify_protocol_commit(tmp_path, "before-test")


def test_unauthorized_runner_never_loads_data_or_creates_output(tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        final.run_final_evaluation(
            root=tmp_path,
            output=tmp_path / "artifacts/final",
            protocol_commit="unused",
        )
    assert not (tmp_path / "artifacts").exists()


def test_published_final_receipt_blocks_even_a_different_output(tmp_path: Path) -> None:
    published = tmp_path / "docs/final_evaluation_receipt.json"
    published.parent.mkdir()
    published.write_text('{"status": "completed"}')
    with pytest.raises(FileExistsError, match="Published final evidence"):
        final.run_final_evaluation(
            root=tmp_path,
            output=tmp_path / "artifacts/another-run",
            protocol_commit="unused",
            authorized=True,
        )
    assert not (tmp_path / "artifacts").exists()


def test_completed_receipt_reader_checks_aggregate_integrity(tmp_path: Path) -> None:
    metrics = tmp_path / "metrics.json"
    metrics.write_text("[]\n")
    receipt = tmp_path / "receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "status": "completed",
                "aggregate_sha256": {"metrics.json": final.sha256_file(metrics)},
            }
        )
    )
    assert final.read_final_receipt(receipt)["status"] == "completed"
    metrics.write_text("[1]\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        final.read_final_receipt(receipt)


def test_promotion_gate_requires_both_scores_contract_and_tests() -> None:
    records = [
        {
            "method": "concrete_random_forest",
            "role": "baseline",
            "rmse_mpa": 10,
            "mae_mpa": 8,
        },
        {
            "method": "concrete_random_forest",
            "role": "student",
            "rmse_mpa": 6,
            "mae_mpa": 4,
        },
    ]
    diagnostics = {"concrete_random_forest": {"serialized_contract": {"valid": True}}}
    assert final.compute_quality_gate(records, diagnostics, artifact_tests_passed=True)[
        "passed"
    ]
    assert not final.compute_quality_gate(
        records, diagnostics, artifact_tests_passed=False
    )["passed"]
    records[1]["mae_mpa"] = 9
    assert not final.compute_quality_gate(
        records, diagnostics, artifact_tests_passed=True
    )["passed"]


def test_wilson_interval_retains_zero_denominator_as_undefined() -> None:
    assert final._wilson(0, 0) is None
    low, high = final._wilson(8, 10)
    assert 0 < low < 0.8 < high < 1


def test_constructed_scoring_persists_metrics_and_validates_serialization(
    tmp_path: Path,
) -> None:
    features = pd.DataFrame(
        np.arange(80).reshape(10, 8).astype(float),
        columns=[
            "cement",
            "slag",
            "ash",
            "water",
            "plasticizer",
            "coarse",
            "fine",
            "age",
        ],
    )
    rows, diagnostics = final._fit_and_score(
        "concrete_random_forest",
        "concrete",
        features.iloc[:8],
        np.arange(8, dtype=float),
        features.iloc[8:],
        np.array([8.0, 9.0]),
        tmp_path,
        groups=np.array([0, 1]),
        raw_features=features.iloc[8:],
    )
    assert {row["role"] for row in rows} == {"baseline", "student", "reference"}
    assert all(row["development_rows"] == 8 and row["test_rows"] == 2 for row in rows)
    assert diagnostics["serialized_contract"]["valid"]
    assert len(list(tmp_path.glob("*_predictions.npz"))) == 3
    assert (
        rows[1]["grouped_rmse_95"][0]
        <= rows[1]["rmse_mpa"]
        <= rows[1]["grouped_rmse_95"][1]
    )
