"""Structural safeguards for project guidance and notebook organization."""

from pathlib import Path

import nbformat

ROOT = Path(__file__).parents[1]
EXPECTED_NOTEBOOKS = (
    "00-guided-case-study-template.ipynb",
    "supervised/01-concrete-linear-regression.ipynb",
    "supervised/02-breast-cancer-logistic-regression.ipynb",
    "supervised/03-fashion-mnist-neural-network.ipynb",
    "supervised/04-diabetes-knn.ipynb",
    "supervised/05-diabetes-classification-tree.ipynb",
    "supervised/06-concrete-trees-and-forests.ipynb",
    "supervised/07-breast-cancer-adaboost.ipynb",
    "unsupervised/08-wine-pca.ipynb",
    "unsupervised/09-mall-kmeans-clustering.ipynb",
    "unsupervised/10-mall-dbscan-clustering.ipynb",
    "11-final-evaluation-and-product.ipynb",
)


def test_notebook_catalogue_has_one_global_sequence_and_expected_sections() -> None:
    notebook_root = ROOT / "notebooks"
    discovered = {
        path.relative_to(notebook_root).as_posix()
        for path in notebook_root.rglob("*.ipynb")
        if ".ipynb_checkpoints" not in path.parts
    }
    assert discovered == set(EXPECTED_NOTEBOOKS)
    numbers = [int(Path(path).name.split("-", 1)[0]) for path in discovered]
    assert sorted(numbers) == list(range(12))
    sections = {
        int(Path(path).name.split("-", 1)[0]): Path(path).parent.as_posix()
        for path in discovered
    }
    assert sections == {
        0: ".",
        **dict.fromkeys(range(1, 8), "supervised"),
        **dict.fromkeys(range(8, 11), "unsupervised"),
        11: ".",
    }
    for obsolete in (
        "unsupervised/01-wine-pca.ipynb",
        "unsupervised/02-mall-customer-clustering.ipynb",
    ):
        assert not (notebook_root / obsolete).exists()
    assert not (ROOT / "examples").exists()


def test_required_student_guidance_and_product_boundaries_exist() -> None:
    required = (
        "ASSIGNMENT.md",
        "START_HERE.md",
        "STUDENT_IMPLEMENTATION_GUIDE.md",
        "PROJECT_CHECKLIST.md",
        "MILESTONES.md",
        "docs/PRODUCT_CONTRACT.md",
        "docs/DATASET_CARD.md",
        "docs/MODEL_CARD.md",
        "docs/OPERATIONS.md",
        "docs/NOTEBOOK_CASE_STUDY_STANDARD.md",
        "docs/PUBLIC_DATA_SOURCES.md",
        "docs/REPOSITORY_LAYOUT.md",
        "notebooks/README.md",
        "notebooks/00-guided-case-study-template.ipynb",
        "Dockerfile",
        "compose.yaml",
        "src/dsm_project/algorithms/student/README.md",
    )

    for relative_path in required:
        assert (ROOT / relative_path).is_file(), relative_path


def test_project_notebooks_request_the_named_project_kernel() -> None:
    notebooks = sorted(
        path
        for path in (ROOT / "notebooks").rglob("*.ipynb")
        if ".ipynb_checkpoints" not in path.parts
    )
    for path in notebooks:
        notebook = nbformat.read(path, as_version=4)
        assert notebook.metadata.kernelspec.name == "dsm-project"


def test_student_notebooks_replace_template_prompts() -> None:
    template = ROOT / "notebooks/00-guided-case-study-template.ipynb"
    project_notebooks = sorted(
        path
        for path in (ROOT / "notebooks").rglob("*.ipynb")
        if path != template and ".ipynb_checkpoints" not in path.parts
    )

    for path in project_notebooks:
        notebook = nbformat.read(path, as_version=4)
        markdown = "\n".join(
            cell.source
            for cell in notebook.cells
            if cell.cell_type == "markdown"
        )
        code = "\n".join(
            cell.source
            for cell in notebook.cells
            if cell.cell_type == "code"
        )

        assert "STUDENT WORK" not in markdown, str(path)
        assert "configs/example.toml" not in code, str(path)
        assert notebook.metadata.kernelspec.name == "dsm-project", str(path)


def test_sensitive_and_generated_paths_are_ignored() -> None:
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")

    for pattern in (".env", ".venv/", "data/local/*", "artifacts/*"):
        assert pattern in ignore
