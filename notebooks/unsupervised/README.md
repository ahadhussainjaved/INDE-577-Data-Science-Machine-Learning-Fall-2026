# Unsupervised Learning

Unsupervised learning investigates structure in data without using target labels to fit the method.

Reusable algorithms have [public family imports](../../docs/REPOSITORY_LAYOUT.md)
under `dsm_project.decomposition` and `dsm_project.clustering`. Evaluated class
definitions and existing imports remain under `algorithms/student/` for
compatibility. Notebooks explain their mathematics, evaluation, and limitations.

## Required algorithms

| Algorithm | Purpose | Investigation |
|---|---|---|
| PCA | Orthogonal variance directions and reconstruction | [Wine chemistry](01-wine-pca.ipynb) |
| K-means (Module 9) | Partition by within-cluster squared distances | [Mall income and spending score](09-mall-kmeans-clustering.ipynb) |
| DBSCAN (Module 10) | Density-connected groups and explicit noise | [Mall density, noise, and coverage](10-mall-dbscan-clustering.ipynb) |

Modules 9 and 10 are separate complete case studies with mathematics, our NumPy
implementation API and verification, data audit, interpreted figures, all fixed
candidates, sensitivity, failures, and reproduction. The earlier [combined Mall
investigation](02-mall-customer-clustering.ipynb) remains an integrated view of
both methods. See the [clustering module guide](../../docs/CLUSTERING_MODULES.md)
for the evidence map and the distinction between their fitted geometries.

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
