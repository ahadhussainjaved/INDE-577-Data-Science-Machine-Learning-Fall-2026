# Clustering modules 9 and 10

K-means and DBSCAN each have a complete standalone case study. These replace
the earlier combined notebook, so the catalogue has one clear module for each
required algorithm. PCA is Module 8, K-means is Module 9, and DBSCAN is Module 10.

| Module | Complete case study | Our package class | Primary fitted measurements |
|---|---|---|---|
| 9: K-means | [Compact partitions](../notebooks/unsupervised/09-mall-kmeans-clustering.ipynb) | `NumpyKMeans` | Annual income and spending score |
| 10: DBSCAN | [Density, noise, and coverage](../notebooks/unsupervised/10-mall-dbscan-clustering.ipynb) | `NumpyDBSCAN` | Age, annual income, and spending score |

Both classes are implemented with NumPy in
[the reusable clustering package](../src/dsm_project/algorithms/student/clustering.py).
The notebooks import and exercise those classes rather than implementing
estimators in cells. Each has ten sections: question, provenance, exploration,
boundaries and baseline, mathematics/API, implementation verification,
results and uncertainty, failures, conclusion, and reproduction. Each includes
three purposeful figures with units and interpretations, a hand-computable
case, clone/API checks, and trusted-reference evidence.

## Shared data identity and distinct geometry

Both modules use the same 200-row, five-column, 3,780-byte CSV, loaded through
`load_mall_customers` with exact checksum verification. Source revision is
`810a26170e890d6140c2439d0739a09afbb5ec48`, at
`Unsupervised_Learning/1_k_means_clustering/dataset/Mall_Customers.csv`.
The SHA-256 is
`194975e1f84d29ee7a99ca72bc14dcd55af355384f35171ef7e9e053ac7f6612`.
The [dataset protocol](REMAINING_DATASETS.md) records the pinned source link,
acquisition command, units, unknown sampling mechanism and score construction,
and unverified exact redistribution license. Raw data remain ignored locally.

Each method fits StandardScaler to its entire declared exploratory feature
table. CustomerID and recorded Gender never enter either fit. Age enters only
DBSCAN. There is no outcome used to fit or select the groups. These are
complete-table exploratory analyses, with no held-out generalization claims.
Their primary silhouettes use different feature spaces and cannot rank the
algorithms as a controlled comparison. Cluster IDs are arbitrary identifiers,
not established customer types; noise is a geometric label, not a judgment
about a person.

## Fixed candidates, retained weaknesses, and uncertainty

The shared [experiment evaluator](../src/dsm_project/experiments/structure.py)
retains all candidates and perturbations. Each standalone notebook calls it
with the same full fixed grids, then interprets its own method's results.

| Evidence | Fixed settings and retained result |
|---|---|
| K-means candidates | Every k from 2 through 6; seed 438; 10 k-means++ initializations; one-center inertia baseline 400 |
| K-means primary illustration | k=5: silhouette 0.554657 and inertia 65.5684; k=6 reduces inertia but also silhouette |
| K-means local-solution failure | k=2 differs from the trusted partition, reference ARI 0.75569; k=5 single-start inertia spans 65.568–100.897 |
| DBSCAN candidates | Every eps 0.3/0.5/0.7/1.0 crossed with min_samples 3/5/10; no silhouette-selected winner |
| DBSCAN predeclared illustration | eps=0.5/min_samples=5: 6 groups, 30% noise, non-noise silhouette 0.481715 |
| DBSCAN coverage failure | Largest silhouette 0.642996 rejects 57% of records; eps=0.3/min_samples=10 rejects all records, with undefined silhouette |

K-means retains five single-start runs at each k using seeds 439–443. DBSCAN
has no random initialization and no `n_init` parameter. Both methods retain
five 80% subsamples without replacement using those seeds, refitting the
scaler and model on each 160-record subset. This produces 25 K-means and 60
DBSCAN sensitivity records. These five-run ranges are descriptive sensitivity,
not population confidence intervals.

For k=5, shared-record subsample ARI spans 0.9639–1.0. For the illustrative
DBSCAN fit, overall ARI spans 0.7973–0.8880, while only 60.625–66.875% of shared
records remain non-noise in both fits. Conditional ARI must be read with that
coverage. Overall ARI of 1.0 for two all-noise assignments establishes no
discovered structure. Undefined silhouettes and conditional ARIs remain
undefined rather than being replaced with zero.

The notebooks explicitly distinguish our implementations from trusted
scikit-learn references. K-means uses vanilla k-means++ while the trusted
implementation uses greedy initialization trials, so the same seed need not
find the same local solution. All twelve DBSCAN fits match trusted partitions
and noise flags on this table. Agreement verifies computation under tested
conditions; it does not establish substantive validity or deployment fitness.

## Inspect and reproduce

The retained [K-means grid](structure_mall_kmeans.csv),
[DBSCAN grid](structure_mall_dbscan.csv),
[initialization runs](structure_initialization.csv),
[subsample runs](structure_stability.csv), and
[run metadata](structure_run_metadata.json) preserve favorable and unfavorable
results. Metadata record settings, versions, fitted scaling, assignments, and
source/data fingerprints. Existing evidence and evaluator logic are reused
without changing the predeclared analysis.

From the repository root:

```powershell
uv sync --locked
uv run python scripts/setup_project.py
uv run python scripts/download_mall_customers.py
uv run python scripts/run_structure_development.py
uv run pytest tests/test_student_clustering.py tests/test_clustering_reference.py tests/test_structure_experiments.py tests/test_mall_customers.py -q
```

Select the DSM Project kernel, restart it, and run each notebook from top to
bottom. Working-directory discovery supports the root and the nested notebook
folder. The submitted notebooks retain reviewed tables and plots for GitHub
readers; saved outputs do not replace rerunning the analysis. The runner writes
fresh evidence to ignored `artifacts/structure-development/`. Release archives
continue to clear notebook outputs during packaging.

The [analytic/interface tests](../tests/test_student_clustering.py),
[trusted-reference tests](../tests/test_clustering_reference.py),
[experiment tests](../tests/test_structure_experiments.py), and
[loader tests](../tests/test_mall_customers.py) already cover the reusable
behavior. Notebook execution checks cover the new orchestration and explanatory
calculations; duplicate tests of file layout add no scientific verification.
The [structure model card](STRUCTURE_MODEL_CARD.md) records the broader
exploratory limits. Neither module promotes customer grouping into operational
use. A future study needs documented sampling, score construction, a declared
decision objective, and independent evidence appropriate to that objective.
