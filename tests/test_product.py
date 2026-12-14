"""Constructed-data artifact integrity and development-only training contracts."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from dsm_project import product
from dsm_project.artifacts import product as artifacts
from dsm_project.config import load_config
from dsm_project.contracts import DatasetProvenance, ProjectDataset
from dsm_project.data.splitting import GroupedPartitions
from dsm_project.experiments import final_evaluation


@pytest.fixture
def constructed_bundle(tmp_path: Path, monkeypatch):
    """Build using constructed rows, never the real concrete workbook."""
    config_path = tmp_path / "configs" / "product.toml"
    config_path.parent.mkdir()
    config_path.write_bytes(Path("configs/product.toml").read_bytes())
    workbook = tmp_path / "data" / "local" / "Concrete_Data.xls"
    workbook.parent.mkdir(parents=True)
    workbook.write_bytes(b"constructed data, not an Excel workbook")
    monkeypatch.setattr(
        product, "DATA_SHA256", hashlib.sha256(workbook.read_bytes()).hexdigest()
    )
    config = load_config(config_path)
    rng = np.random.default_rng(438)
    frame = pd.DataFrame(rng.uniform(1, 10, (12, 8)), columns=product.FEATURE_NAMES)
    frame["age"] = 28.0
    frame["observation_id"] = np.arange(1, 13)
    frame["compressive_strength"] = np.arange(12.0)
    # The final partition is deliberately unusable for model fitting/profiling.
    frame.loc[10:, list(product.FEATURE_NAMES)] = np.nan
    frame.loc[10:, "compressive_strength"] = np.nan
    dataset = ProjectDataset(
        observations=frame,
        identifier="observation_id",
        tasks={},
        provenance=DatasetProvenance("constructed", "test", "test", "row"),
    )
    partitions = GroupedPartitions(np.arange(6), np.arange(6, 10), np.arange(10, 12))
    monkeypatch.setattr(product, "load_project_dataset", lambda _: dataset)
    monkeypatch.setattr(product, "split_grouped_dataset", lambda *_: partitions)
    real_positions = final_evaluation.development_positions

    def positions(value, **kwargs):
        assert kwargs == {
            "total_rows": 12,
            "expected_development": 850,
            "expected_test": 180,
        }
        return real_positions(
            value, total_rows=12, expected_development=10, expected_test=2
        )

    monkeypatch.setattr(final_evaluation, "development_positions", positions)
    directory = product.train_product_bundle(config.path, tmp_path / "bundle")
    return directory, frame.iloc[:10].loc[:, list(product.FEATURE_NAMES)]


def test_product_roundtrip_and_development_only_profile(constructed_bundle) -> None:
    directory, development = constructed_bundle
    loaded = artifacts.load_product_bundle(directory)
    training = loaded.metadata["training"]
    assert training["rows"] == 10
    assert training["final_test_used"] is False
    assert training["row_identity_sha256"] == product.canonical_hash(list(range(1, 11)))
    assert loaded.metadata["quality_gate"]["status"] == "pending"
    assert loaded.metadata["training_profile"]["rows"] == 10
    np.testing.assert_allclose(
        loaded.metadata["training_profile"]["mean"], development.mean()
    )
    preprocessing = loaded.estimator.named_steps["preprocess"]
    np.testing.assert_allclose(
        preprocessing.named_steps["scaler"].mean_, development.mean()
    )
    assert loaded.estimator.named_steps["estimator"].n_samples_fit_ == 10
    assert loaded.estimator.named_steps["estimator"].n_estimators == 40
    assert np.isfinite(loaded.estimator.predict(development)).all()
    manifest = json.loads((directory / "manifest.json").read_text())
    identity = manifest.pop("artifact_id")
    assert identity == "sha256:" + product.canonical_hash(manifest)


@pytest.mark.parametrize(
    "damage", ["model", "feature", "estimator", "manifest_pointer"]
)
def test_corruption_refused_before_deserialization(
    constructed_bundle, monkeypatch, damage
) -> None:
    directory, _ = constructed_bundle
    if damage == "model":
        with (directory / "model.joblib").open("ab") as stream:
            stream.write(b"corruption")
    elif damage != "manifest_pointer":
        path = directory / "manifest.json"
        metadata = json.loads(path.read_text())
        metadata["feature_names" if damage == "feature" else "estimator_type"] = [
            "wrong"
        ]
        metadata.pop("artifact_id")
        metadata["artifact_id"] = "sha256:" + product.canonical_hash(metadata)
        path.write_text(json.dumps(metadata))

    def forbidden_load(*_):
        pytest.fail("joblib.load must not run for corrupt bytes or metadata")

    monkeypatch.setattr(artifacts.joblib, "load", forbidden_load)
    kwargs = (
        {"expected_manifest_sha256": "0" * 64} if damage == "manifest_pointer" else {}
    )
    with pytest.raises(ValueError):
        artifacts.load_product_bundle(directory, **kwargs)


def test_product_factory_uses_shared_frozen_protocol(monkeypatch) -> None:
    calls = []
    sentinel = SimpleNamespace()

    def factory(method, **kwargs):
        calls.append((method, kwargs))
        return sentinel

    monkeypatch.setattr(final_evaluation, "make_frozen_pipeline", factory)
    assert product.make_product_estimator() is sentinel
    assert calls == [("concrete_random_forest", {"development_rows": 850})]


def test_bundle_destination_is_not_overwritten(constructed_bundle) -> None:
    directory, _ = constructed_bundle
    loaded = artifacts.load_product_bundle(directory)
    with pytest.raises(FileExistsError):
        artifacts.save_product_bundle(loaded.estimator, loaded.metadata, directory)


def test_resaving_loaded_metadata_preserves_canonical_identity(
    constructed_bundle,
) -> None:
    directory, development = constructed_bundle
    original = artifacts.load_product_bundle(directory)
    copied_directory = artifacts.save_product_bundle(
        original.estimator,
        original.metadata,
        directory.parent / "second-bundle",
    )
    copied = artifacts.load_product_bundle(copied_directory)
    np.testing.assert_array_equal(
        copied.estimator.predict(development),
        original.estimator.predict(development),
    )
    metadata = dict(copied.metadata)
    assert metadata.pop("artifact_id") == "sha256:" + product.canonical_hash(metadata)


def test_bad_concrete_checksum_stops_before_adapter(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "configs" / "product.toml"
    config_path.parent.mkdir()
    config_path.write_bytes(Path("configs/product.toml").read_bytes())
    workbook = tmp_path / "data" / "local" / "Concrete_Data.xls"
    workbook.parent.mkdir(parents=True)
    workbook.write_bytes(b"wrong data")

    def forbidden_adapter(*_):
        pytest.fail("Adapter must not open a workbook with an invalid checksum")

    monkeypatch.setattr(product, "load_project_dataset", forbidden_adapter)
    with pytest.raises(ValueError, match="checksum"):
        product.train_product_bundle(config_path, tmp_path / "bad")


@pytest.mark.parametrize(
    "change",
    [
        {"finite_predictions": False},
        {"passed": False},
        {"status": "failed"},
        {"artifact_tests_passed": 1},
        {"eligible_method": "other_method"},
        {"status": "unknown"},
    ],
)
def test_inconsistent_gate_refused_before_deserialization(
    constructed_bundle,
    monkeypatch,
    change,
) -> None:
    directory, _ = constructed_bundle
    path = directory / "manifest.json"
    metadata = json.loads(path.read_text())
    metadata["quality_gate"] = {
        "status": "passed",
        "passed": True,
        "eligible_method": "concrete_random_forest",
        **dict.fromkeys(product.QUALITY_GATE_CHECKS, True),
        **change,
    }
    metadata.pop("artifact_id")
    metadata["artifact_id"] = "sha256:" + product.canonical_hash(metadata)
    path.write_text(json.dumps(metadata))

    def forbidden_load(*_):
        pytest.fail("Inconsistent promotion evidence must be rejected before load")

    monkeypatch.setattr(artifacts.joblib, "load", forbidden_load)
    with pytest.raises(ValueError, match="quality gate"):
        artifacts.load_product_bundle(directory)


@pytest.mark.parametrize("passed", [True, False])
def test_complete_quality_gate_consistency(constructed_bundle, passed) -> None:
    directory, _ = constructed_bundle
    original = artifacts.load_product_bundle(directory)
    original.metadata["quality_gate"] = {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "eligible_method": "concrete_random_forest",
        **dict.fromkeys(product.QUALITY_GATE_CHECKS, True),
        "artifact_tests_passed": passed,
    }
    output = artifacts.save_product_bundle(
        original.estimator,
        original.metadata,
        directory.parent / "gated-bundle",
    )
    loaded = artifacts.load_product_bundle(output)
    assert product.has_passed_quality_gate(loaded.metadata) is passed


@pytest.mark.parametrize(
    "gate",
    [
        {"status": "pending"},
        {"status": "passed", "passed": True},
        {"status": "passed", "passed": 1},
        {},
        None,
    ],
)
def test_incomplete_quality_gate_is_not_passed(gate) -> None:
    assert product.has_passed_quality_gate({"quality_gate": gate}) is False
