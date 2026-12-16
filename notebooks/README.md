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
| Diabetes classification tree | [Rule partitions](supervised/05-diabetes-classification-tree.ipynb) |
| Concrete regression trees and forests | [Nonlinear alternatives](supervised/06-concrete-trees-and-forests.ipynb) |
| Breast cancer AdaBoost | [Sequential weighted stumps](supervised/07-breast-cancer-adaboost.ipynb) |
| Wine PCA | [Representation and reconstruction](unsupervised/08-wine-pca.ipynb) |
| Mall K-means | [Compact income/score partitions](unsupervised/09-mall-kmeans-clustering.ipynb) |
| Mall DBSCAN | [Density groups, noise, and coverage](unsupervised/10-mall-dbscan-clustering.ipynb) |
| Frozen final evaluation and product | [Saved aggregate evidence](11-final-evaluation-and-product.ipynb) |

The supervised case studies retain the development boundaries under which their
results were produced. Diabetes KNN follows its [predeclared protocol](../docs/DIABETES_DEVELOPMENT.md);
the [tree/ensemble protocol](../docs/TREE_ENSEMBLE_PROTOCOL.md) likewise confines
selection to training folds. The completed [final report](../docs/final_evaluation_report.md)
and final notebook read the saved aggregate evidence from the one frozen run;
ordinary notebook execution does not repeat held-out scoring. The
[unsupervised studies](../docs/REMAINING_DATASETS.md) describe all analysis
records without claiming held-out generalization.

## Folder structure

```text
notebooks/
├── README.md
├── 11-final-evaluation-and-product.ipynb
├── supervised/
│   ├── README.md
│   ├── 01-concrete-linear-regression.ipynb
│   ├── 02-breast-cancer-logistic-regression.ipynb
│   ├── 03-fashion-mnist-neural-network.ipynb
│   ├── 04-diabetes-knn.ipynb
│   ├── 05-diabetes-classification-tree.ipynb
│   ├── 06-concrete-trees-and-forests.ipynb
│   └── 07-breast-cancer-adaboost.ipynb
└── unsupervised/
    ├── README.md
    ├── 08-wine-pca.ipynb
    ├── 09-mall-kmeans-clustering.ipynb
    └── 10-mall-dbscan-clustering.ipynb
```

## Creating an investigation

The eleven applied notebooks follow one sequence: 01–07 supervised, 08–10
unsupervised, and 11 final evaluation. K-means and DBSCAN each have their own
notebook; their former combined notebook has been removed.

Follow the [case-study standard](../docs/NOTEBOOK_CASE_STUDY_STANDARD.md) for a
new investigation's question, data, mathematics, implementation, verification,
results, uncertainty, failures, and conclusions. Place the report in the
appropriate learning folder.

Reusable algorithms belong under `src/`. Notebooks import our package
implementations. The [public family packages and preserved implementation
paths](../docs/REPOSITORY_LAYOUT.md) expose the same evaluated classes.

Every required algorithm must be mapped to its implementation, notebook, and tests. A notebook may compare several methods when they answer one coherent question.

## Paths and execution

Notebooks inside the learning folders use `../../` for Markdown links to files at the repository root.

Configuration and data-path discovery must support execution from either the repository root or the notebook folder.

Select the project environment, restart the kernel, and run all cells in order.

Save and close a notebook before using a terminal utility that rewrites its file. The eleven submitted notebooks retain reviewed outputs from a complete, top-to-bottom execution so GitHub readers can inspect the tables and plots. Save the notebook after running all cells, inspect the outputs, and commit them with the notebook. Saved outputs and execution counts do not replace the clean-kernel reproduction checks; timings may vary by machine.

Release archives continue to strip notebook outputs during packaging. Earlier cleared-output statements in the frozen final report and release log describe their original publication snapshots.

## Data preparation

From the repository root:

- Concrete: `uv run python scripts/download_concrete.py`
- Fashion-MNIST training files: `uv run python scripts/download_fashion_mnist.py`
- Pima diabetes CSV: `uv run python scripts/download_diabetes.py`
- Mall customer CSV: `uv run python scripts/download_mall_customers.py`

The breast cancer and Wine datasets are included with scikit-learn.

Do not add `--include-test` when downloading Fashion-MNIST for development.
The single frozen final audit is complete; ordinary development and notebook
execution use the training files only. Read the [saved final report](../docs/final_evaluation_report.md)
for held-out results rather than repeating final-test evaluation.

## Automated checks

Our notebook tests discover completed investigations recursively under
`notebooks/`, including nested learning folders.

After preparing the datasets, run:

`uv run pytest tests/test_notebooks.py tests/test_repository_contract.py -q`

## Guidance

- [Project overview](../README.md)
- [Assignment](../ASSIGNMENT.md)
- [Notebook case-study standard](../docs/NOTEBOOK_CASE_STUDY_STANDARD.md)
- [Repository layout and public algorithm imports](../docs/REPOSITORY_LAYOUT.md)
