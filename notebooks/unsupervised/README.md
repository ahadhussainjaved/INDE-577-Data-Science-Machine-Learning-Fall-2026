# Unsupervised Learning

Unsupervised learning investigates structure in data without using target labels to fit the method.

Reusable algorithms belong under `src/dsm_project/algorithms/student/`. Notebooks import those implementations and explain their mathematics, evaluation, and limitations.

## Required algorithms

| Algorithm | Purpose | Investigation |
|---|---|---|
| PCA | Orthogonal variance directions and reconstruction | [Wine chemistry](01-wine-pca.ipynb) |
| K-means | Partition by within-cluster squared distances | [Mall Customers](02-mall-customer-clustering.ipynb) |
| DBSCAN | Density-connected groups and explicit noise | [Mall Customers](02-mall-customer-clustering.ipynb) |

Read the [dataset and analysis protocol](../../docs/REMAINING_DATASETS.md) and [model card](../../docs/STRUCTURE_MODEL_CARD.md). PCA uses all 178 Wine records and thirteen standardized chemical measurements. The cultivar labels never enter fitting or component-count selection. Mall analysis uses all 200 supplied records, with identifiers and gender excluded from numerical features.

The source K-means study uses income and spending score; DBSCAN uses age, income and spending score. Their primary silhouettes measure different geometries, so they cannot rank the algorithms as a controlled comparison. We retain parameter sensitivity and subsampling evidence, including noise and weak cases.

## Evaluation conventions

- Define what useful structure means for the investigation.
- Explain scaling, distance, and feature choices.
- Keep outcome labels out of unsupervised fitting.
- Distinguish external label-based evaluation from label-free evidence.
- Assess stability, reconstruction, geometry, or density as appropriate.
- Compare implementations with hand-computable cases and trusted references.
- Do not interpret clusters or projections as proof of causation.

When PCA feeds a supervised model, fit it within the training boundary. For descriptive analysis using the complete analysis dataset, state that scope explicitly.

## Running investigations

Follow the [root setup instructions](../../README.md) and each notebook's data-access requirements.

Select the project environment, restart the kernel, and run all cells in order.

Wine is included with scikit-learn. From the repository root, prepare the checksum-verified Mall CSV with:

```powershell
uv run python scripts/download_mall_customers.py
```

Run the reusable analysis with `uv run python scripts/run_structure_development.py`. DBSCAN offers `fit_predict`, not an invented prediction rule for new customers. These are descriptive analyses, not demographic categories or customer-targeting recommendations.

## Interpretation limits

A visually appealing projection or high clustering score does not establish scientific usefulness. Conclusions must consider sampling, sensitivity, domain meaning, and failure cases.
