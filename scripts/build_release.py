"""Build and verify privacy-bounded release assets without final-test access.

Only development concrete rows are fitted. Saved aggregate final evidence is
read and integrity-checked; the final evaluator is never invoked here.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import tomllib
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

from dsm_project.artifacts.product import load_product_bundle
from dsm_project.experiments.final_evaluation import read_final_receipt
from dsm_project.product import (
    PRODUCT_VERSION,
    has_passed_quality_gate,
    train_product_bundle,
)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "dsm_final_project"
RECEIPT = "docs/final_evaluation_receipt.json"
MANIFEST = "RELEASE_MANIFEST.json"
CHECKSUMS = "SHA256SUMS"
FACADE_MODULES = (
    "linear_models",
    "neural_networks",
    "neighbors",
    "trees",
    "ensembles",
    "decomposition",
    "clustering",
)
NOTEBOOKS = (
    "00-guided-case-study-template.ipynb",
    "11-final-evaluation-and-product.ipynb",
    "supervised/01-concrete-linear-regression.ipynb",
    "supervised/02-breast-cancer-logistic-regression.ipynb",
    "supervised/03-fashion-mnist-neural-network.ipynb",
    "supervised/04-diabetes-knn.ipynb",
    "supervised/05-diabetes-classification-tree.ipynb",
    "supervised/06-concrete-trees-and-forests.ipynb",
    "supervised/07-breast-cancer-adaboost.ipynb",
    "unsupervised/01-wine-pca.ipynb",
    "unsupervised/02-mall-customer-clustering.ipynb",
    "unsupervised/09-mall-kmeans-clustering.ipynb",
    "unsupervised/10-mall-dbscan-clustering.ipynb",
)
EVIDENCE_FILES = (
    "LICENSE",
    "NOTICE.md",
    "README.md",
    "PROJECT_CHECKLIST.md",
    "MILESTONES.md",
    "ASSIGNMENT.md",
    "START_HERE.md",
    "STUDENT_IMPLEMENTATION_GUIDE.md",
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    ".gitattributes",
    "Dockerfile",
    "compose.yaml",
    "data/README.md",
    "docs/DEFENSE_GUIDE.md",
    "docs/PRODUCT_MODEL_CARD.md",
    "docs/MODEL_CARD.md",
    "docs/OPERATIONS.md",
    "docs/FINAL_EVALUATION_PROTOCOL.md",
    "docs/TEAM_OWNERSHIP.md",
    "docs/REPOSITORY_LAYOUT.md",
    "docs/ALGORITHM_API.md",
    "docs/BREAST_CANCER_MODEL_CARD.md",
    "docs/BREAST_CANCER_DATASET_CARD.md",
    "docs/DIABETES_MODEL_CARD.md",
    "docs/DIABETES_DATASET_CARD.md",
    "docs/DIABETES_DEVELOPMENT.md",
    "docs/FASHION_MNIST_MODEL_CARD.md",
    "docs/FASHION_MNIST_DATASET_CARD.md",
    "docs/FASHION_MNIST_DEVELOPMENT.md",
    "docs/STRUCTURE_MODEL_CARD.md",
    "docs/TREE_ENSEMBLE_MODEL_CARD.md",
    "docs/TREE_ENSEMBLE_PROTOCOL.md",
    "docs/DATASET_CARD.md",
    "docs/PUBLIC_DATA_SOURCES.md",
    "docs/REMAINING_DATASETS.md",
    "docs/NOTEBOOK_CASE_STUDY_STANDARD.md",
    "docs/decisions/0001-project-scope.md",
    "docs/COURSE_PACKAGE_PROVENANCE.md",
    "docs/CLUSTERING_MODULES.md",
    "docs/PRODUCT_CONTRACT.md",
    "docs/browser_verification.json",
    "docs/operations_incident.json",
    "docs/RELEASE.md",
    "docs/RELEASE_PROGRESS.md",
    "docs/diabetes_cv_results.csv",
    "docs/diabetes_cv_summary.csv",
    "docs/diabetes_validation_metrics.csv",
    "docs/structure_initialization.csv",
    "docs/structure_mall_dbscan.csv",
    "docs/structure_mall_kmeans.csv",
    "docs/structure_stability.csv",
    "docs/structure_wine_pca.csv",
    "docs/structure_wine_stability.csv",
    "docs/tree_ensemble_adaboost_cv_results.csv",
    "docs/tree_ensemble_adaboost_cv_summary.csv",
    "docs/tree_ensemble_adaboost_metrics.csv",
    "docs/tree_ensemble_classification_tree_cv_results.csv",
    "docs/tree_ensemble_classification_tree_cv_summary.csv",
    "docs/tree_ensemble_classification_tree_metrics.csv",
    "docs/tree_ensemble_random_forest_regression_cv_results.csv",
    "docs/tree_ensemble_random_forest_regression_cv_summary.csv",
    "docs/tree_ensemble_random_forest_regression_metrics.csv",
    "docs/tree_ensemble_regression_tree_cv_results.csv",
    "docs/tree_ensemble_regression_tree_cv_summary.csv",
    "docs/tree_ensemble_regression_tree_metrics.csv",
    RECEIPT,
    "docs/final_metrics.json",
    "docs/final_metrics.csv",
    "docs/final_diagnostics.json",
    "docs/final_evaluation_report.md",
    "docs/final_evaluation_checksums.json",
    "docs/final_evaluation_checksums.sha256",
    "docs/final_concrete_rmse.png",
    "notebooks/README.md",
    "notebooks/supervised/README.md",
    "notebooks/unsupervised/README.md",
    "configs/product.toml",
    "configs/concrete.toml",
    "configs/diabetes.toml",
    "configs/breast_cancer.toml",
    "configs/example.toml",
    "configs/final_evaluation.json",
    "scripts/download_concrete.py",
    "scripts/download_diabetes.py",
    "scripts/download_fashion_mnist.py",
    "scripts/download_mall_customers.py",
    "scripts/setup_project.py",
    "scripts/product_smoke_test.py",
    "scripts/run_final_evaluation.py",
    "scripts/run_operations_exercise.py",
    "scripts/run_diabetes_development.py",
    "scripts/run_tree_ensemble_development.py",
    "scripts/run_structure_development.py",
    "scripts/build_release.py",
    ".github/workflows/release.yml",
    ".github/workflows/ci.yml",
    ".github/workflows/system-test.yml",
) + tuple("notebooks/" + name for name in NOTEBOOKS)


def sha256_bytes(contents: bytes) -> str:
    """Return the SHA-256 of bytes without interpreting observations."""
    return hashlib.sha256(contents).hexdigest()


def sha256_file(path: Path) -> str:
    """Hash an asset in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_member(name: str) -> str:
    """Reject absolute, ambiguous, Windows-drive, and traversal archive paths."""
    if (
        not isinstance(name, str)
        or not name
        or "\\" in name
        or ":" in name
        or "\x00" in name
        or name.startswith("/")
        or any(part in {"", ".", ".."} for part in name.rstrip("/").split("/"))
    ):
        raise ValueError("Unsafe archive member path")
    return PurePosixPath(name).as_posix()


def asset_names(version: str = PRODUCT_VERSION) -> dict[str, str]:
    """Return the explicit public asset list, excluding temporary files."""
    return {
        "wheel": f"{PACKAGE}-{version}-py3-none-any.whl",
        "source": f"{PACKAGE}-{version}.tar.gz",
        "concrete_bundle": f"concrete-strength-{version}.zip",
        "evaluation_evidence": f"evaluation-evidence-{version}.zip",
        "operations_evidence": f"operations-evidence-{version}.json",
    }


def _git(root: Path, *arguments: str) -> bytes:
    return subprocess.run(
        ["git", *arguments],
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout


def check_version_and_tag(root: Path, *, require_tag: bool) -> tuple[str, str]:
    """Match project/product version and optionally require its exact HEAD tag."""
    configuration = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    version = configuration["project"]["version"]
    if version != PRODUCT_VERSION or not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("Project and product release versions must match")
    commit = _git(root, "rev-parse", "HEAD").decode().strip()
    if require_tag:
        if (
            os.environ.get("GITHUB_REF_TYPE") == "tag"
            and os.environ.get("GITHUB_REF_NAME") != "v" + version
        ):
            raise ValueError("Workflow trigger tag differs from the project version")
        tag = (
            _git(
                root,
                "describe",
                "--tags",
                "--exact-match",
                "--match",
                "v" + version,
                "HEAD",
            )
            .decode()
            .strip()
        )
        if tag != "v" + version:
            raise ValueError("Release tag must equal v plus the project version")
        if _git(root, "status", "--porcelain", "--untracked-files=all").strip():
            raise ValueError("Tagged releases require a clean committed checkout")
    return version, commit


def verify_recorded_sources(root: Path, receipt: dict[str, Any]) -> dict[str, str]:
    """Pin only receipt-recorded files to evaluated Git bytes, normalizing LF.

    Newly added export-only facades do not change the evaluated mathematical
    implementation. They are packaged and checked by the installed-wheel probe.
    """
    commit = receipt.get("protocol_commit")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Final receipt must identify the full frozen Git commit")
    source_hashes = receipt.get("source_sha256")
    if not isinstance(source_hashes, dict) or not source_hashes:
        raise ValueError("Final receipt is missing evaluated source identities")
    result = {}
    for relative, recorded in source_hashes.items():
        relative = safe_member(relative)
        original_path = root / relative
        path = original_path.resolve()
        if not path.is_relative_to(root.resolve()) or original_path.is_symlink():
            raise ValueError("Evaluated source must remain inside the checkout")
        committed = _git(root, "show", f"{commit}:{relative}")
        current = path.read_bytes()
        normalized = committed.replace(b"\r\n", b"\n")
        if current.replace(b"\r\n", b"\n") != normalized:
            raise ValueError(f"Evaluated source differs from frozen commit: {relative}")
        line_forms = (committed, normalized, normalized.replace(b"\n", b"\r\n"))
        if recorded not in {sha256_bytes(contents) for contents in line_forms}:
            raise ValueError(
                f"Receipt source hash differs from frozen commit: {relative}"
            )
        result[relative] = sha256_bytes(normalized)
    return result


def _receipt_with_gate(path: Path) -> dict[str, Any]:
    receipt = read_final_receipt(path)
    gate = dict(receipt.get("quality_gate", {}))
    gate.setdefault("status", "passed")
    if not has_passed_quality_gate({"quality_gate": gate}):
        raise ValueError("Release requires all independent concrete gates to pass")
    if set(receipt.get("aggregate_sha256", {})) != {
        "final_metrics.json",
        "final_metrics.csv",
        "final_diagnostics.json",
    }:
        raise ValueError("Final receipt aggregate evidence is incomplete")
    return receipt


def evidence_member(relative: str) -> str:
    """Keep the final receipt and aggregate outputs adjacent in the archive."""
    if relative.startswith("docs/final_"):
        return "final_evaluation/" + Path(relative).name
    return safe_member(relative)


def write_evidence_archive(root: Path, destination: Path) -> dict[str, str]:
    """Copy the explicit educational evidence allowlist, stripping notebook outputs."""
    members = {}
    with ZipFile(destination, "x", compression=ZIP_DEFLATED) as archive:
        for relative in EVIDENCE_FILES:
            source = root / relative
            if not source.is_file() or source.is_symlink():
                raise FileNotFoundError(
                    f"Required release evidence is missing: {relative}"
                )
            contents = source.read_bytes()
            if source.suffix == ".ipynb":
                notebook = json.loads(contents)
                for cell in notebook["cells"]:
                    if cell["cell_type"] == "code":
                        cell["outputs"] = []
                        cell["execution_count"] = None
                contents = (
                    json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"
                ).encode()
            member = evidence_member(relative)
            archive.writestr(member, contents)
            members[member] = sha256_bytes(contents)
    return members


def validate_archive(path: Path, *, kind: str) -> set[str]:
    """Check paths, allowlists, runtime resources, and data exclusions."""
    if kind == "source":
        prefix = f"{PACKAGE}-{PRODUCT_VERSION}"
        with tarfile.open(path, "r:gz") as archive:
            names = set()
            for member in archive.getmembers():
                name = safe_member(member.name)
                if name in names or not (member.isfile() or member.isdir()):
                    raise ValueError(
                        "Source archive has duplicate or nonregular members"
                    )
                names.add(name)
                if name == prefix:
                    continue
                if not name.startswith(prefix + "/"):
                    raise ValueError("Source archive has an unexpected root")
                relative = name[len(prefix) + 1 :]
                if relative.startswith("src/"):
                    if member.isfile() and Path(relative).suffix not in {
                        ".py",
                        ".md",
                        ".html",
                        ".json",
                    }:
                        raise ValueError(
                            "Source archive contains an unexpected data file"
                        )
                elif relative not in {
                    "src",
                    "LICENSE",
                    "README.md",
                    "pyproject.toml",
                    "pyproject.toml.orig",
                    "PKG-INFO",
                }:
                    raise ValueError("Source archive contains nonpackage material")
            if prefix + "/src/dsm_project/product.py" not in names:
                raise ValueError("Source archive omits product source")
            return names
    with ZipFile(path) as archive:
        names = set()
        directories = set()
        for info in archive.infolist():
            name = safe_member(info.filename)
            if name in names or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("ZIP archive has duplicate or linked members")
            names.add(name)
            if info.is_dir():
                directories.add(name)
        if kind == "bundle":
            if names != {"model.joblib", "manifest.json"}:
                raise ValueError(
                    "Concrete bundle must contain exactly model and manifest"
                )
        elif kind == "evidence":
            expected = {evidence_member(relative) for relative in EVIDENCE_FILES}
            if names != expected:
                raise ValueError(
                    "Evidence archive member allowlist is incomplete or exceeded"
                )
            for name in names:
                if name.endswith(".ipynb"):
                    notebook = json.loads(archive.read(name))
                    if any(cell.get("outputs") for cell in notebook["cells"]):
                        raise ValueError(
                            "Release notebooks must omit stored row-level outputs"
                        )
        elif kind == "wheel":
            required = {
                "dsm_project/product.py",
                "dsm_project/service/static/product.html",
                "dsm_project/resources/final_evaluation.json",
                *{f"dsm_project/{name}/__init__.py" for name in FACADE_MODULES},
            }
            if not required.issubset(names):
                raise ValueError("Wheel omits a public facade or runtime resource")
            for name in names:
                if name in directories and (
                    name == "dsm_project"
                    or name.startswith("dsm_project/")
                    or name == f"{PACKAGE}-{PRODUCT_VERSION}.dist-info"
                ):
                    continue
                if not (
                    name.startswith("dsm_project/")
                    and Path(name).suffix in {".py", ".md", ".html", ".json"}
                    or name.startswith(f"{PACKAGE}-{PRODUCT_VERSION}.dist-info/")
                ):
                    raise ValueError("Wheel contains nonpackage data")
        else:
            raise ValueError("Unknown release archive kind")
        return names


def _fresh_stage(root: Path, prefix: str) -> Path:
    base = root / "artifacts" / "release-staging"
    base.mkdir(parents=True, exist_ok=True)
    result = Path(tempfile.mkdtemp(prefix=prefix, dir=base)).resolve()
    if not result.is_relative_to(base.resolve()):
        raise ValueError("Release staging directory escaped the workspace")
    return result


def verify_packaged_sources(
    wheel: Path,
    source: Path,
    metadata: dict[str, Any],
    evaluated: dict[str, str],
    settings: dict[str, Any],
) -> None:
    """Match both package archives to evaluated and artifact-recorded source bytes."""
    artifact_sources = metadata["source_code"].get("files")
    if not isinstance(artifact_sources, dict) or not artifact_sources:
        raise ValueError("Release artifact is missing its packaged source inventory")
    prefix = f"{PACKAGE}-{PRODUCT_VERSION}/"
    with ZipFile(wheel) as packaged, tarfile.open(source, "r:gz") as source_archive:
        for relative in set(artifact_sources) | {
            name for name in evaluated if name.startswith("src/")
        }:
            relative = safe_member(relative)
            if not relative.startswith("src/dsm_project/"):
                raise ValueError("Artifact source inventory has a nonpackage path")
            stream = source_archive.extractfile(prefix + relative)
            if stream is None:
                raise ValueError("Source package omits an artifact source file")
            versions = (packaged.read(relative[4:]), stream.read())
            for contents in versions:
                normalized = contents.replace(b"\r\n", b"\n")
                if (
                    relative in evaluated
                    and sha256_bytes(normalized) != evaluated[relative]
                ):
                    raise ValueError(
                        "Packaged source differs from evaluated mathematics"
                    )
                if relative in artifact_sources and artifact_sources[relative] not in {
                    sha256_bytes(contents),
                    sha256_bytes(normalized),
                    sha256_bytes(normalized.replace(b"\n", b"\r\n")),
                }:
                    raise ValueError(
                        "Packaged source differs from the model source inventory"
                    )
        if (
            json.loads(packaged.read("dsm_project/resources/final_evaluation.json"))
            != settings
        ):
            raise ValueError("Packaged frozen settings differ from the final receipt")


def verify_installed_wheel(wheel: Path, bundle: Path, stage: Path) -> dict[str, Any]:
    """Probe a fresh wheel installation without editable-source import hooks."""
    environment = stage / "installed-wheel"
    subprocess.run(
        ["uv", "venv", "--python", sys.executable, str(environment)], check=True
    )
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "--no-deps",
            str(wheel.resolve()),
        ],
        check=True,
    )
    parameters = {
        "dependencies": sysconfig.get_paths()["purelib"],
        "environment": str(environment.resolve()),
        "bundle": str(bundle.resolve()),
        "version": PRODUCT_VERSION,
        "facades": list(FACADE_MODULES),
    }
    # Appending the dependency directory directly does not process its .pth
    # editable-source hooks. -I also excludes cwd and PYTHONPATH.
    probe = """
import importlib, importlib.metadata, json, pathlib, sys
p = json.loads(sys.argv[1]); sys.path.append(p['dependencies'])
import dsm_project
package_path = pathlib.Path(dsm_project.__file__).resolve()
assert package_path.is_relative_to(pathlib.Path(p['environment']))
assert importlib.metadata.version('dsm-final-project') == p['version']
assert dsm_project.__version__ == p['version']
from dsm_project.algorithms.registry import STUDENT_ALGORITHMS
public = []
for name in p['facades']:
    module = importlib.import_module('dsm_project.' + name)
    public.extend(getattr(module, key) for key in module.__all__)
assert all(any(value is exposed for exposed in public)
    for value in STUDENT_ALGORITHMS.values())
from dsm_project.product import make_product_estimator
assert make_product_estimator().named_steps['estimator'].n_estimators == 40
from dsm_project.service.product import create_product_app
from fastapi.testclient import TestClient
app = create_product_app(p['bundle'])
with TestClient(app) as client:
    assert client.get('/').status_code == 200
    assert 'Machine Learning Investigation Workbench' in client.get('/').text
    health = client.get('/health').json(); assert health['ready']
    observation = dict(cement=350, blast_furnace_slag=0, fly_ash=0, water=175,
        superplasticizer=5, coarse_aggregate=1050, fine_aggregate=800, age=28)
    response = client.post('/predict', json={'observations': [observation]})
    assert response.status_code == 200
    assert response.json()['artifact_id'] == health['artifact_id']
print(json.dumps(dict(passed=True, version=p['version'], facades=len(p['facades']),
    artifact_id=health['artifact_id'], imported_from='isolated-wheel-installation')))
"""
    result = subprocess.run(
        [str(python), "-I", "-c", probe, json.dumps(parameters)],
        cwd=stage,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


def run_operations_exercise(root: Path, bundle: Path, stage: Path) -> dict[str, Any]:
    """Run only local API/rollback operations against the exact release bundle."""
    specification = importlib.util.spec_from_file_location(
        "release_operations_exercise",
        root / "scripts/run_operations_exercise.py",
    )
    if specification is None or specification.loader is None:
        raise ImportError("Cannot load the release operations exercise")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module.run_exercise(bundle, stage / "operations")


def _json_write(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def build_release(
    root: Path, output: Path, *, require_tag: bool = False
) -> dict[str, Any]:
    """Build packages, fit development-only concrete, and emit verified assets."""
    root, output = root.resolve(), output.resolve()
    version, commit = check_version_and_tag(root, require_tag=require_tag)
    receipt_path = root / RECEIPT
    receipt = _receipt_with_gate(receipt_path)
    evaluated_sources = verify_recorded_sources(root, receipt)
    stage = _fresh_stage(root, "build-")
    names = asset_names(version)
    output.mkdir(parents=True, exist_ok=True)
    if any(
        (output / names[key]).exists()
        for key in ("concrete_bundle", "evaluation_evidence", "operations_evidence")
    ):
        raise FileExistsError(
            "Release model/evidence assets already exist; use a fresh output directory"
        )
    subprocess.run(
        ["uv", "build", "--out-dir", str(stage / "packages")], cwd=root, check=True
    )
    for kind in ("wheel", "source"):
        source = stage / "packages" / names[kind]
        validate_archive(source, kind=kind)
        shutil.copyfile(source, output / names[kind])
    bundle = train_product_bundle(
        root / "configs/product.toml",
        stage / "concrete-strength",
        final_report=receipt_path,
    )
    loaded = load_product_bundle(bundle)
    if not has_passed_quality_gate(loaded.metadata):
        raise ValueError("Release concrete artifact did not pass independent gates")
    if (
        loaded.metadata["training"]["rows"] != 850
        or loaded.metadata["training"]["final_test_used"]
    ):
        raise ValueError("Release artifact must fit only 850 development observations")
    if loaded.metadata["source_code"]["commit"] != commit:
        raise ValueError(
            "Release model source commit differs from the package checkout"
        )
    with ZipFile(
        output / names["concrete_bundle"], "x", compression=ZIP_DEFLATED
    ) as archive:
        for filename in ("manifest.json", "model.joblib"):
            archive.write(bundle / filename, filename)
    evidence_members = write_evidence_archive(
        root, output / names["evaluation_evidence"]
    )
    operations = run_operations_exercise(root, bundle, stage)
    if (
        operations.get("status") != "completed"
        or operations.get("artifact_id") != loaded.metadata["artifact_id"]
    ):
        raise ValueError(
            "Release operations evidence is incomplete or has a different artifact"
        )
    _json_write(output / names["operations_evidence"], operations)
    wheel_check = verify_installed_wheel(output / names["wheel"], bundle, stage)
    metadata = loaded.metadata
    manifest = {
        "schema_version": 1,
        "version": version,
        "tag": "v" + version,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "source_commit": commit,
        "source_tree_dirty": bool(
            _git(root, "status", "--porcelain", "--untracked-files=all").strip()
        ),
        "evaluated_commit": receipt["protocol_commit"],
        "evaluated_source_normalized_sha256": evaluated_sources,
        "package": {"name": "dsm-final-project", "version": version},
        "product": {
            "artifact_id": metadata["artifact_id"],
            "model_sha256": metadata["model_sha256"],
            "manifest_sha256": sha256_file(bundle / "manifest.json"),
            "data_sha256": metadata["data_sha256"],
            "configuration_sha256": metadata["configuration_sha256"],
            "source_code_sha256": metadata["source_code"]["sha256"],
            "receipt_sha256": sha256_file(receipt_path),
            "training_rows": 850,
            "quality_gate": metadata["quality_gate"],
        },
        "assets": {
            name: {
                "kind": kind,
                "sha256": sha256_file(output / name),
                "bytes": (output / name).stat().st_size,
            }
            for kind, name in names.items()
        },
        "evidence_members_sha256": evidence_members,
        "installed_wheel_check": wheel_check,
        "scope": (
            "Educational concrete artifact and aggregate evidence; "
            "no raw data or clinical artifacts"
        ),
    }
    _json_write(output / MANIFEST, manifest)
    hashes = {name: sha256_file(output / name) for name in (*names.values(), MANIFEST)}
    (output / CHECKSUMS).write_text(
        "".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items())),
        encoding="utf-8",
    )
    verify_release_assets(output, root=root)
    return manifest


def verify_release_assets(output: Path, *, root: Path = ROOT) -> dict[str, Any]:
    """Verify published bytes and provenance before trusted bundle loading.

    The checksums provide integrity, not publisher authentication. Use assets
    obtained from a trusted release and a trusted source checkout.
    """
    output, root = output.resolve(), root.resolve()
    names = asset_names()
    expected = {*names.values(), MANIFEST}
    entries = {}
    for line in (output / CHECKSUMS).read_text(encoding="utf-8").splitlines():
        digest, separator, name = line.partition("  ")
        if (
            not separator
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or safe_member(name) != name
            or "/" in name
            or name in entries
        ):
            raise ValueError("Malformed or unsafe release checksum entry")
        entries[name] = digest
    if set(entries) != expected:
        raise ValueError(
            "Release checksum inventory is incomplete or contains extra assets"
        )
    for name, digest in entries.items():
        path = output / name
        if not path.is_file() or path.is_symlink() or sha256_file(path) != digest:
            raise ValueError(f"Release asset checksum mismatch or omission: {name}")
    manifest = json.loads((output / MANIFEST).read_text(encoding="utf-8"))
    if (
        manifest.get("version") != PRODUCT_VERSION
        or manifest.get("tag") != "v" + PRODUCT_VERSION
    ):
        raise ValueError("Release manifest version/tag differs from product")
    if set(manifest.get("assets", {})) != set(names.values()):
        raise ValueError("Release manifest asset inventory differs from its contract")
    for kind, name in names.items():
        record = manifest["assets"][name]
        if (
            record.get("kind") != kind
            or record.get("sha256") != entries[name]
            or record.get("bytes") != (output / name).stat().st_size
        ):
            raise ValueError("Release manifest asset identity is inconsistent")
        if kind != "operations_evidence":
            validate_archive(
                output / name,
                kind={
                    "concrete_bundle": "bundle",
                    "evaluation_evidence": "evidence",
                }.get(kind, kind),
            )
    stage = _fresh_stage(root, "verify-")
    evidence = output / names["evaluation_evidence"]
    with ZipFile(evidence) as archive:
        members = {
            name: sha256_bytes(archive.read(name)) for name in archive.namelist()
        }
        if members != manifest["evidence_members_sha256"]:
            raise ValueError("Release evidence member identities disagree")
        final = stage / "final_evaluation"
        final.mkdir()
        for filename in (
            Path(RECEIPT).name,
            "final_metrics.json",
            "final_metrics.csv",
            "final_diagnostics.json",
        ):
            (final / filename).write_bytes(archive.read("final_evaluation/" + filename))
    receipt_path = final / Path(RECEIPT).name
    receipt = _receipt_with_gate(receipt_path)
    if sha256_file(receipt_path) != sha256_file(root / RECEIPT):
        raise ValueError("Release receipt differs from the trusted source checkout")
    if receipt["protocol_commit"] != manifest["evaluated_commit"]:
        raise ValueError("Release evaluated source commit disagrees with final receipt")
    normalized_sources = verify_recorded_sources(root, receipt)
    if normalized_sources != manifest["evaluated_source_normalized_sha256"]:
        raise ValueError("Release evaluated source inventory disagrees")
    product = manifest["product"]
    if sha256_file(receipt_path) != product[
        "receipt_sha256"
    ] or not has_passed_quality_gate({"quality_gate": product["quality_gate"]}):
        raise ValueError("Release model receipt identity or quality gate disagrees")
    bundle = stage / "bundle"
    bundle.mkdir()
    with ZipFile(output / names["concrete_bundle"]) as archive:
        for filename in ("manifest.json", "model.joblib"):
            (bundle / filename).write_bytes(archive.read(filename))
    if sha256_file(bundle / "manifest.json") != product["manifest_sha256"]:
        raise ValueError("Release bundle manifest checksum disagrees")
    metadata = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    for key in ("artifact_id", "model_sha256", "data_sha256", "configuration_sha256"):
        if metadata[key] != product[key]:
            raise ValueError("Release model identity disagrees with its manifest")
    if (
        not has_passed_quality_gate(metadata)
        or metadata["quality_gate"] != product["quality_gate"]
        or metadata["final_evaluation_receipt"]["sha256"] != product["receipt_sha256"]
        or metadata["final_evaluation_receipt"]["report"] != receipt
        or metadata["source_code"]["commit"] != manifest["source_commit"]
        or metadata["source_code"]["sha256"] != product["source_code_sha256"]
        or metadata["training"]["rows"] != 850
        or metadata["training"]["final_test_used"] is not False
        or sha256_file(bundle / "model.joblib") != product["model_sha256"]
    ):
        raise ValueError("Release model provenance or development partition disagrees")
    operations = json.loads(
        (output / names["operations_evidence"]).read_text(encoding="utf-8")
    )
    if (
        operations.get("status") != "completed"
        or operations.get("artifact_id") != metadata["artifact_id"]
        or operations.get("model_sha256") != metadata["model_sha256"]
        or operations.get("final_test_opened") is not False
    ):
        raise ValueError(
            "Release operations evidence is not tied to the approved artifact"
        )
    wheel_check = manifest.get("installed_wheel_check", {})
    if (
        wheel_check.get("passed") is not True
        or wheel_check.get("artifact_id") != metadata["artifact_id"]
    ):
        raise ValueError("Release installed-wheel evidence is missing or inconsistent")
    verify_packaged_sources(
        output / names["wheel"],
        output / names["source"],
        metadata,
        normalized_sources,
        receipt["settings"],
    )
    # All asset, identity, evidence, operations and source checks precede loading.
    load_product_bundle(bundle, expected_manifest_sha256=product["manifest_sha256"])
    return manifest


def main() -> None:
    """Build assets or verify an existing trusted release directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("dist"))
    parser.add_argument("--require-tag", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    arguments = parser.parse_args()
    if arguments.verify_only:
        tag_commit = None
        if arguments.require_tag:
            _, tag_commit = check_version_and_tag(ROOT, require_tag=True)
        manifest = verify_release_assets(arguments.output)
        if tag_commit is not None and (
            manifest["source_commit"] != tag_commit
            or manifest.get("source_tree_dirty") is not False
        ):
            raise ValueError(
                "Release manifest does not describe the clean tagged commit"
            )
    else:
        manifest = build_release(
            ROOT, arguments.output, require_tag=arguments.require_tag
        )
    print(
        json.dumps(
            {
                "verified": True,
                "version": manifest["version"],
                "artifact_id": manifest["product"]["artifact_id"],
                "assets": list(manifest["assets"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
