# Project Investigations

Our notebooks are organized into:

- [Supervised learning](supervised/README.md): regression, classification, neural networks, trees, and ensembles.
- [Unsupervised learning](unsupervised/README.md): PCA, K-means, and DBSCAN.

## Current investigations

| Investigation | Notebook |
|---|---|
| Concrete linear regression | [Concrete strength](supervised/01-concrete-linear-regression.ipynb) |
| Breast cancer logistic regression | [Sample classification](supervised/02-breast-cancer-logistic-regression.ipynb) |
| Fashion-MNIST neural network | [Image classification](supervised/03-fashion-mnist-neural-network.ipynb) |
| Pima diabetes K-nearest neighbors | [Recorded outcome classification](supervised/04-diabetes-knn.ipynb) |

All four investigations report development evidence. The diabetes KNN comparison follows its [predeclared protocol](../docs/DIABETES_DEVELOPMENT.md), with selection confined to training folds. Final-test evaluation remains reserved for every investigation.

## Folder structure

```text
notebooks/
├── README.md
├── 00-guided-case-study-template.ipynb
├── supervised/
│   ├── README.md
│   ├── 01-concrete-linear-regression.ipynb
│   ├── 02-breast-cancer-logistic-regression.ipynb
│   ├── 03-fashion-mnist-neural-network.ipynb
│   └── 04-diabetes-knn.ipynb
└── unsupervised/
    └── README.md
```

## Creating an investigation

Copy the guided template into the appropriate learning folder. Replace its prompts and example settings with our investigation's question, data, mathematics, implementation, verification, results, uncertainty, failures, and conclusions.

Reusable algorithms belong under `src/`. Notebooks import our package implementations.

Every required algorithm must be mapped to its implementation, notebook, and tests. A notebook may compare several methods when they answer one coherent question.

## Paths and execution

Notebooks inside the learning folders use `../../` for Markdown links to files at the repository root.

Configuration and data-path discovery must support execution from either the repository root or the notebook folder.

Select the project environment, restart the kernel, and run all cells in order.

Save and close a notebook before using a terminal utility that rewrites its file. Clear outputs before committing unless submission instructions require rendered outputs.

## Data preparation

From the repository root:

- Concrete: `uv run python scripts/download_concrete.py`
- Fashion-MNIST training files: `uv run python scripts/download_fashion_mnist.py`
- Pima diabetes CSV: `uv run python scripts/download_diabetes.py`

The breast cancer dataset is included with scikit-learn.

Do not add `--include-test` when downloading Fashion-MNIST for development. Official test files remain reserved.

## Automated checks

Our notebook tests discover investigations recursively, including nested learning folders.

After preparing the datasets, run:

`uv run pytest tests/test_notebooks.py tests/test_repository_contract.py -q`

## Guidance

- [Project overview](../README.md)
- [Assignment](../ASSIGNMENT.md)
- [Notebook case-study standard](../docs/NOTEBOOK_CASE_STUDY_STANDARD.md)
- [Reference examples](../examples/README.md)
