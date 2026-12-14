"""Constructed release archives: integrity, omissions, provenance, and privacy."""

import importlib.util
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from dsm_project.product import QUALITY_GATE_CHECKS

SPEC = importlib.util.spec_from_file_location(
    "release_builder",
    Path(__file__).parents[1] / "scripts/build_release.py",
)
assert SPEC is not None and SPEC.loader is not None
release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release)


def complete_gate():
    return {
        "eligible_method": "concrete_random_forest",
        "status": "passed",
        "passed": True,
        **dict.fromkeys(QUALITY_GATE_CHECKS, True),
    }


def write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")


def checksums(output):
    files = [*release.asset_names().values(), release.MANIFEST]
    (output / release.CHECKSUMS).write_text(
        "".join(f"{release.sha256_file(output / name)}  {name}\n" for name in files),
        encoding="utf-8",
    )


@pytest.fixture
def constructed_release(tmp_path, monkeypatch):
    root, output = tmp_path / "checkout", tmp_path / "release"
    root.mkdir()
    output.mkdir()
    names = release.asset_names()
    for relative in release.EVIDENCE_FILES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".ipynb":
            write_json(
                path,
                {
                    "cells": [
                        {
                            "cell_type": "code",
                            "outputs": [{"text": "private row"}],
                            "execution_count": 1,
                            "source": [],
                        }
                    ]
                },
            )
        else:
            path.write_text("educational evidence", encoding="utf-8")
    aggregates = {
        name: release.sha256_bytes(b"{}")
        for name in (
            "final_metrics.json",
            "final_metrics.csv",
            "final_diagnostics.json",
        )
    }
    receipt = {
        "status": "completed",
        "protocol_commit": "a" * 40,
        "quality_gate": {
            key: value for key, value in complete_gate().items() if key != "status"
        },
        "source_sha256": {"src/dsm_project/product.py": "b" * 64},
        "aggregate_sha256": aggregates,
        "settings": {},
    }
    for name in aggregates:
        (root / "docs" / name).write_bytes(b"{}")
    write_json(root / release.RECEIPT, receipt)
    members = release.write_evidence_archive(
        root, output / names["evaluation_evidence"]
    )
    with ZipFile(output / names["wheel"], "w") as archive:
        archive.writestr("dsm_project/", "")
        archive.writestr("dsm_final_project-1.0.0.dist-info/", "")
        for name in (
            "dsm_project/product.py",
            "dsm_project/service/static/product.html",
            "dsm_project/resources/final_evaluation.json",
            *[f"dsm_project/{name}/__init__.py" for name in release.FACADE_MODULES],
        ):
            archive.writestr(name, "{}" if name.endswith(".json") else "x")
    with tarfile.open(output / names["source"], "w:gz") as archive:
        info = tarfile.TarInfo("dsm_final_project-1.0.0/src/dsm_project/product.py")
        info.size = 1
        archive.addfile(info, io.BytesIO(b"x"))
    model_bytes = b"constructed bytes; never deserialize"
    metadata = {
        "artifact_id": "sha256:constructed",
        "model_sha256": release.sha256_bytes(model_bytes),
        "data_sha256": "d" * 64,
        "configuration_sha256": "e" * 64,
        "quality_gate": complete_gate(),
        "training": {"rows": 850, "final_test_used": False},
        "source_code": {
            "commit": "c" * 40,
            "sha256": "f" * 64,
            "files": {"src/dsm_project/product.py": release.sha256_bytes(b"x")},
        },
        "final_evaluation_receipt": {
            "sha256": release.sha256_file(root / release.RECEIPT),
            "report": receipt,
        },
    }
    manifest_bytes = json.dumps(metadata).encode()
    with ZipFile(
        output / names["concrete_bundle"], "w", compression=ZIP_DEFLATED
    ) as archive:
        archive.writestr("manifest.json", manifest_bytes)
        archive.writestr("model.joblib", model_bytes)
    write_json(
        output / names["operations_evidence"],
        {
            "status": "completed",
            "artifact_id": metadata["artifact_id"],
            "model_sha256": metadata["model_sha256"],
            "final_test_opened": False,
        },
    )
    manifest = {
        "version": "1.0.0",
        "tag": "v1.0.0",
        "source_commit": "c" * 40,
        "evaluated_commit": "a" * 40,
        "evaluated_source_normalized_sha256": {
            "src/dsm_project/product.py": release.sha256_bytes(b"x"),
        },
        "product": {
            key: metadata[key]
            for key in (
                "artifact_id",
                "model_sha256",
                "data_sha256",
                "configuration_sha256",
                "quality_gate",
            )
        }
        | {
            "manifest_sha256": release.sha256_bytes(manifest_bytes),
            "receipt_sha256": release.sha256_file(root / release.RECEIPT),
            "source_code_sha256": "f" * 64,
        },
        "assets": {
            name: {
                "kind": kind,
                "sha256": release.sha256_file(output / name),
                "bytes": (output / name).stat().st_size,
            }
            for kind, name in names.items()
        },
        "evidence_members_sha256": members,
        "installed_wheel_check": {
            "passed": True,
            "artifact_id": metadata["artifact_id"],
        },
    }
    write_json(output / release.MANIFEST, manifest)
    checksums(output)
    monkeypatch.setattr(
        release,
        "verify_recorded_sources",
        lambda *_: {"src/dsm_project/product.py": release.sha256_bytes(b"x")},
    )
    loads = []

    def loader(*args, **kwargs):
        loads.append((args, kwargs))
        return SimpleNamespace(metadata=metadata)

    monkeypatch.setattr(release, "load_product_bundle", loader)
    return root, output, manifest, metadata, loads


def test_complete_release_verifies_without_real_data(constructed_release):
    root, output, expected, _, loads = constructed_release
    assert release.verify_release_assets(output, root=root) == expected
    assert len(loads) == 1
    with ZipFile(output / release.asset_names()["evaluation_evidence"]) as archive:
        notebook = json.loads(
            archive.read("notebooks/00-guided-case-study-template.ipynb")
        )
        assert notebook["cells"][0]["outputs"] == []
        assert (
            "private row"
            not in archive.read(
                "notebooks/00-guided-case-study-template.ipynb"
            ).decode()
        )


@pytest.mark.parametrize(
    "asset",
    [
        "wheel",
        "source",
        "concrete_bundle",
        "evaluation_evidence",
        "operations_evidence",
    ],
)
def test_asset_corruption_stops_before_model_load(constructed_release, asset):
    root, output, _, _, loads = constructed_release
    with (output / release.asset_names()[asset]).open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        release.verify_release_assets(output, root=root)
    assert not loads


@pytest.mark.parametrize(
    "name", ["../escape", "/absolute", "C:/drive", "a\\b", "a/../b", "a//b", "./a"]
)
def test_unsafe_members_are_rejected(name):
    with pytest.raises(ValueError, match="Unsafe"):
        release.safe_member(name)


@pytest.mark.parametrize("member", ["manifest.json", "model.joblib"])
def test_bundle_omission_is_rejected(tmp_path, member):
    path = tmp_path / "bundle.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr(member, "x")
    with pytest.raises(ValueError, match="exactly"):
        release.validate_archive(path, kind="bundle")


def test_evidence_allowlist_excludes_private_records(constructed_release):
    _, output, _, _, _ = constructed_release
    path = output / release.asset_names()["evaluation_evidence"]
    with ZipFile(path, "a") as archive:
        archive.writestr("data/local/diabetes.csv", "private")
    with pytest.raises(ValueError, match="allowlist"):
        release.validate_archive(path, kind="evidence")


def test_source_hash_normalizes_checkout_line_endings(tmp_path, monkeypatch):
    source = tmp_path / "src" / "model.py"
    source.parent.mkdir()
    source.write_bytes(b"frozen\r\nsource\r\n")
    monkeypatch.setattr(release, "_git", lambda *_: b"frozen\nsource\n")
    receipt = {
        "protocol_commit": "a" * 40,
        "source_sha256": {
            "src/model.py": release.sha256_bytes(source.read_bytes()),
        },
    }
    assert release.verify_recorded_sources(tmp_path, receipt) == {
        "src/model.py": release.sha256_bytes(b"frozen\nsource\n"),
    }
    source.write_bytes(b"changed\nsource\n")
    with pytest.raises(ValueError, match="differs"):
        release.verify_recorded_sources(tmp_path, receipt)


def test_missing_asset_inventory_is_rejected(constructed_release):
    root, output, _, _, loads = constructed_release
    (output / release.asset_names()["wheel"]).unlink()
    with pytest.raises(ValueError, match="omission"):
        release.verify_release_assets(output, root=root)
    assert not loads


def test_model_identity_mismatch_is_rejected_before_loading(constructed_release):
    root, output, manifest, _, loads = constructed_release
    manifest["product"]["artifact_id"] = "sha256:another-artifact"
    write_json(output / release.MANIFEST, manifest)
    checksums(output)
    with pytest.raises(ValueError, match="model identity"):
        release.verify_release_assets(output, root=root)
    assert not loads


def test_operations_identity_mismatch_is_rejected_before_loading(constructed_release):
    root, output, manifest, _, loads = constructed_release
    name = release.asset_names()["operations_evidence"]
    operations = json.loads((output / name).read_text())
    operations["artifact_id"] = "sha256:another-artifact"
    write_json(output / name, operations)
    manifest["assets"][name].update(
        sha256=release.sha256_file(output / name),
        bytes=(output / name).stat().st_size,
    )
    write_json(output / release.MANIFEST, manifest)
    checksums(output)
    with pytest.raises(ValueError, match="operations evidence"):
        release.verify_release_assets(output, root=root)
    assert not loads


def test_changed_wheel_source_is_rejected_before_loading(constructed_release):
    root, output, manifest, _, loads = constructed_release
    name = release.asset_names()["wheel"]
    with ZipFile(output / name) as archive:
        members = {
            info.filename: archive.read(info.filename) for info in archive.infolist()
        }
    members["dsm_project/product.py"] = b"changed mathematics"
    with ZipFile(output / name, "w") as archive:
        for member, contents in members.items():
            archive.writestr(member, contents)
    manifest["assets"][name].update(
        sha256=release.sha256_file(output / name),
        bytes=(output / name).stat().st_size,
    )
    write_json(output / release.MANIFEST, manifest)
    checksums(output)
    with pytest.raises(ValueError, match="Packaged source"):
        release.verify_release_assets(output, root=root)
    assert not loads


def test_release_tag_must_match_version(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "1.0.0"\n')

    def git(_, *args):
        return b"v0.1.0\n" if args[0] == "describe" else (b"c" * 40 + b"\n")

    monkeypatch.setattr(release, "_git", git)
    with pytest.raises(ValueError, match="tag"):
        release.check_version_and_tag(tmp_path, require_tag=True)


def test_nonpackage_data_is_excluded_from_source_archive(tmp_path):
    path = tmp_path / "source.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo("dsm_final_project-1.0.0/data/local/diabetes.csv")
        info.size = 1
        archive.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="nonpackage"):
        release.validate_archive(path, kind="source")


def test_tagged_release_rejects_dirty_checkout(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "1.0.0"\n')

    def git(_, *args):
        if args[0] == "describe":
            return b"v1.0.0\n"
        if args[0] == "status":
            return b"?? src/dsm_project/uncommitted.py\n"
        return b"c" * 40 + b"\n"

    monkeypatch.setattr(release, "_git", git)
    with pytest.raises(ValueError, match="clean committed"):
        release.check_version_and_tag(tmp_path, require_tag=True)


def test_release_workflow_trigger_must_match_version(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "1.0.0"\n')
    monkeypatch.setenv("GITHUB_REF_TYPE", "tag")
    monkeypatch.setenv("GITHUB_REF_NAME", "v0.1.0")
    monkeypatch.setattr(release, "_git", lambda *_: b"c" * 40 + b"\n")
    with pytest.raises(ValueError, match="trigger tag"):
        release.check_version_and_tag(tmp_path, require_tag=True)


def test_release_evidence_includes_review_and_reproduction_guidance():
    assert {
        "MILESTONES.md",
        "docs/DEFENSE_GUIDE.md",
        "docs/TEAM_OWNERSHIP.md",
        "data/README.md",
        "uv.lock",
        "pyproject.toml",
        ".gitattributes",
        "docs/REMAINING_DATASETS.md",
        "docs/browser_verification.json",
        "scripts/run_structure_development.py",
        "docs/structure_mall_dbscan.csv",
    }.issubset(release.EVIDENCE_FILES)
    assert not any(
        "validation_predictions" in path
        or "run_metadata" in path
        or path.startswith("data/local/")
        for path in release.EVIDENCE_FILES
    )
