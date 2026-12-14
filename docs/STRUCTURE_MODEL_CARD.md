# Model card: exploratory chemical representations and customer geometry

## Purpose and decision boundary

Our Wine PCA and Mall clustering investigations examine what information a
representation preserves and how descriptive groups depend on geometry,
initialization, density settings, and perturbations. The common product story
is an auditable investigation workbench: a reader can recover the data identity,
mathematics, implementation, comparisons, failures, and limits of each result.

These are complete-table exploratory analyses. Their in-sample reconstruction,
silhouette, and stability evidence is not held-out predictive performance.
No representation or customer partition is promoted for operational decisions.
All existing supervised final-test partitions remain outside these analyses.

## Data identity, provenance, and limitations

The [fixed dataset and protocol record](REMAINING_DATASETS.md) specifies the
source mapping before the primary experiments. We use the datasets found in
Kashif's source data-loading code, not the section descriptions alone.

| Analysis | Observations | Fitted inputs | Exclusions |
|---|---:|---|---|
| Wine PCA | 178 | Thirteen Wine recognition chemical features | Cultivar labels never fit or select the representation |
| Mall K-means | 200 | Annual income (k$), spending score (supplied 1–100 scale) | CustomerID, recorded Gender, age |
| Mall DBSCAN | 200 | Age (years), annual income, spending score | CustomerID, recorded Gender |

Wine is loaded with `sklearn.datasets.load_wine`, rather than a Wine Quality
dataset. Its little-endian float64 feature-matrix SHA-256 is
`8edcf3903afd97c64d51e0212eb10b213f7943da650574d1c055b836c5c35d37`.
The historical chemical table does not establish coverage of modern wines,
producers, years, instruments, or downstream physical measurement requirements.
Consult the [packaged Wine documentation](https://scikit-learn.org/stable/datasets/toy_dataset.html#wine-recognition-dataset)
before physical interpretation or data redistribution.

Mall CSV source revision is `810a26170e890d6140c2439d0739a09afbb5ec48`, with
SHA-256 `194975e1f84d29ee7a99ca72bc14dcd55af355384f35171ef7e9e053ac7f6612`.
The loader verifies its exact identity before accepting it. The source links
[Mall Customer Segmentation Data](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python).
Sampling dates, geographic coverage, consent, record independence, and spending
score construction are not established by the mirror. Its exact redistribution
license remains unverified. A checksum does not establish lawful unrestricted
reuse. The raw CSV is ignored locally and not bundled in the package.

The recorded two-category Gender field does not describe every gender identity.
Its exclusion from the feature matrix alone is not a fairness assessment.

## Implementations and public interfaces

Our NumPy implementations live in the package:

- [NumpyPCA](../src/dsm_project/algorithms/student/decomposition.py): centered SVD,
  `fit`, `transform`, `inverse_transform`, and fitted variance/direction state.
- [NumpyKMeans and NumpyDBSCAN](../src/dsm_project/algorithms/student/clustering.py):
  Lloyd updates with seeded k-means++ and deterministic density expansion.
- [Reusable experiment evaluator](../src/dsm_project/experiments/structure.py):
  complete candidate tables, reference comparisons, initialization runs, and
  subsample sensitivity without class labels or customer demographics fitted.
- [Evidence runner](../scripts/run_structure_development.py): data/code hashes,
  versions, fitted scaling, assigned labels, and retained tables.

The estimators follow the project's documented sklearn-compatible interfaces,
validation, type-hint, NumPy-docstring, and explicit fitted-state conventions.
K-means uses Euclidean distance, ten initializations, seed 438, maximum 300
iterations, and an absolute maximum-center-movement tolerance of 0.0001.
Its squared objective must be representable: overflow and nonzero squared
distance underflow raise useful errors rather than fitting invalid geometry.
DBSCAN uses an inclusive radius, includes each point in its neighbor count,
and resolves ambiguous border assignment by source row order. It has no
standard out-of-sample `predict` interface. Its educational batch neighborhood
storage can grow quadratically in the observation count.

Scikit-learn PCA, KMeans, and DBSCAN are visibly separate trusted references.
Our K-means uses vanilla k-means++; the trusted implementation uses greedy
initialization trials. Identical seeds need not produce identical local minima.

## Fixed settings and evidence retention

StandardScaler fits the entire declared exploratory table. PCA retains every
component count 1, 2, 3, 5, 10, and 13, with mean reconstruction as its baseline.
K-means retains every k from 2 through 6, plus the one-cluster inertia baseline.
DBSCAN retains all twelve combinations of eps 0.3/0.5/0.7/1.0 and minimum support
3/5/10. No single DBSCAN winner is selected by silhouette.

The [PCA table](structure_wine_pca.csv),
[K-means table](structure_mall_kmeans.csv),
[DBSCAN table](structure_mall_dbscan.csv), and
[initialization table](structure_initialization.csv) retain favorable and
unfavorable outcomes. Undefined silhouette is empty in CSV and has an explicit
false `silhouette_defined` flag. It is not replaced with an invented zero.

Five single-initialization seeds 439–443 expose K-means initialization effects.
The same seeds generate five 80% subsamples without replacement for every
clustering candidate: 25 K-means and 60 DBSCAN sensitivity records, retained
in [the stability table](structure_stability.csv). Each clustering subsample
refits StandardScaler before its model.

We also retain [PCA sensitivity](structure_wine_stability.csv): five 142-row
subsamples per dimension, with the full-table scaling held fixed. This is an
additional conditional sensitivity diagnostic, not a change to the predeclared
component grid or selection using cultivar labels. Its projector comparison
uses common standardized coordinates and is invariant to component signs.

## Measured results and practical meaning

### Chemical representation

| Retained components | Retained variance | Standardized reconstruction MSE | Mean baseline MSE |
|---:|---:|---:|---:|
| 1 | 0.361988 | 0.638011 | 1.0 |
| 2 | 0.554063 | 0.445937 | 1.0 |
| 3 | 0.665300 | 0.334700 | 1.0 |
| 5 | 0.801623 | 0.198377 | 1.0 |
| 10 | 0.961697 | 0.038303 | 1.0 |
| 13 | 1.000000 | Approximately zero | 1.0 |

A two-dimensional plot loses about 44.59% of standardized variation. In that
view, ash and alcalinity of ash reconstruct much less faithfully (MSE about
0.751 and 0.730) than flavanoids (about 0.158). An attractive cultivar-colored
projection does not establish chemical fidelity or classification accuracy.
Reference projector differences are below 4e-15 in the retained run, and the
largest absolute reconstruction disagreement is about 1.14e-14.

### Customer partitions

| K-means k | Inertia | Silhouette | Reference ARI |
|---:|---:|---:|---:|
| 2 | 269.0168 | 0.29512 | 0.75569 |
| 3 | 157.7040 | 0.46658 | 1.00000 |
| 4 | 108.9213 | 0.49391 | 1.00000 |
| 5 | 65.5684 | 0.55466 | 1.00000 |
| 6 | 55.1038 | 0.53806 | 1.00000 |

The one-cluster inertia is 400.0. Five groups have the largest silhouette in
the retained grid; six lower inertia while reducing silhouette. These
statistics describe a particular scaled table, not a validated number of
customer types. At k=2 the trusted inertia is 269.2993, slightly higher than
ours, and the partitions differ. This documented local-minimum difference is
compatible with both implementations optimizing the same objective.

All twelve DBSCAN settings match trusted partitions (ARI 1.0) and noise
assignments exactly on this table. The predeclared illustrative eps 0.5 /
minimum 5 fit has six clusters, 30% noise, and non-noise silhouette 0.48171.
The largest DBSCAN silhouette, about 0.64300 at eps 0.5 / minimum 10,
excludes 57% of observations. At eps 0.3 / minimum 10 every observation is
noise, and most radius-1.0 fits have one non-noise cluster. Their silhouette
is undefined. None is hidden or reported as a successful segmentation.

K-means uses two features; DBSCAN uses three. Their primary silhouettes have
different geometries and cannot rank the algorithms as a controlled comparison.

## Uncertainty, sensitivity, and failure conditions

These fixed-table descriptions have no claimed population confidence intervals.
Their five subsamples assess limited empirical sensitivity, including the
effect of fewer observations, and do not establish sampling independence.

- The two-component PCA projector distance is 0.125–0.195 across the five
  subsamples; full-table reconstruction MSE is 0.4474–0.4490. Five-component
  reconstruction MSE is 0.2001–0.2048. Scaling is fixed, so these ranges exclude
  uncertainty from changing the full-table standardization.
- K-means k=5 has common-record subsample ARI 0.9639–1.0, median 1.0. Its
  single-start inertia nevertheless spans 65.568–100.897. K=2 subsample ARI
  spans 0.1265–1.0, exposing considerable local/geometry ambiguity.
- Illustrative DBSCAN eps 0.5 / minimum 5 has overall subsample ARI
  0.7973–0.8880. The common non-noise subset covers only 60.625–66.875% of
  the shared observations; higher conditional agreement must be read with
  that coverage. Overall ARI can be trivially 1.0 when both runs reject all
  points as noise. This does not mean discovered structure is stable.

Future samples, instrument changes, opaque scores, other units, nonlinearity,
outliers, source-order border assignments, and different standardization can
change the conclusions. Neither cultivar-colored plots nor noise categories
are independent validation of a decision outcome. Cluster IDs are arbitrary,
and a noise label is not a judgment about a person.

## Verification and reproduction

[PCA analytic tests](../tests/test_student_pca.py) and
[trusted comparison tests](../tests/test_pca_reference.py) check reconstruction
geometry and variance. [Clustering tests](../tests/test_student_clustering.py)
and [reference tests](../tests/test_clustering_reference.py) cover objective,
reproducibility, neighborhood/core/border behavior, numerical limits, and
arbitrary cluster numbering. [Experiment tests](../tests/test_structure_experiments.py)
check all retained settings, raw-input isolation, exclusion of identifiers and
demographics, baseline reconstruction, sensitivity retention, and all-noise
metric handling.

The [Module 8 Wine notebook](../notebooks/unsupervised/08-wine-pca.ipynb),
[Module 9 K-means notebook](../notebooks/unsupervised/09-mall-kmeans-clustering.ipynb) and
[Module 10 DBSCAN notebook](../notebooks/unsupervised/10-mall-dbscan-clustering.ipynb) are
self-contained case studies using package code. From the root:

```powershell
uv sync --locked
uv run python scripts/setup_project.py
uv run python scripts/download_mall_customers.py
uv run python scripts/run_structure_development.py
```

Then select the project kernel and run each notebook from top to bottom.
Default runner output is ignored under `artifacts/structure-development/`.
Retained copies and [run metadata](structure_run_metadata.json) record the
actual numerical versions, source/data fingerprints, scaler statistics,
settings, assigned labels, and table hashes. The retained run uses Python
3.12.14, NumPy 2.5.4, pandas 3.1.0, and scikit-learn 1.9.1 with one native
numerical thread. Single-run timings are descriptive resource measurements,
not hardware-independent performance benchmarks.

## Promotion decision

Keep these models as educational exploratory evidence. Do not use them for
clinical decisions, concrete certification, wine-quality guarantees, or customer
targeting. Completing algorithm development does not complete the professor's
product rubric: final model selection, sealed-test scoring, artifact promotion,
operational evidence, and a recoverable release are separate milestones.
