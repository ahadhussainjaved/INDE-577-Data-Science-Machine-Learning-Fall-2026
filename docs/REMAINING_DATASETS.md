# Remaining algorithm datasets and investigation boundaries

This record fixes the dataset mapping before we run the remaining development
experiments. Our algorithms are package implementations; source examples supply
dataset choices rather than implementations or performance targets. The earlier
concrete, breast-cancer, and diabetes cards remain authoritative for their data.

## Verified mapping

We inspected the source data-loading code, not only the section descriptions,
at Kashif's upstream revision `810a26170e890d6140c2439d0739a09afbb5ec48`.

| Required method | Dataset | Inputs and role |
|---|---|---|
| Classification tree | Pima diabetes | Existing eight measurements; Outcome is the target |
| Regression tree | Concrete compressive strength | Existing eight mixture/age inputs; strength in MPa is the target |
| Random forest | Concrete compressive strength | Same regression investigation and grouped development boundaries |
| AdaBoost | Breast Cancer Wisconsin Diagnostic | Existing 30 numerical features; is_malignant is the target |
| PCA | Wine recognition from scikit-learn | Thirteen chemical features; cultivar excluded from fitting |
| K-means | Mall Customers CSV | Annual income and spending score |
| DBSCAN | Mall Customers CSV | Age, annual income, and spending score |

The classification-tree source loads the same diabetes CSV already validated
for KNN. The random-forest source loads a CSV copy of the concrete dataset. We
retain our verified UCI spreadsheet and the established mixture-group split,
rather than silently replacing it with a differently serialized mirror.
AdaBoost is our additional ensemble investigation using the breast-cancer data
already used in Kashif's portfolio and in our logistic-regression investigation.

Wine recognition is the 178-observation, 13-feature dataset supplied by
`sklearn.datasets.load_wine`, not the separate red/white Wine Quality datasets.
We will record the installed scikit-learn version and fingerprint the numerical
data used. Cultivar labels may color descriptive plots but never enter PCA fit.

## Mall data identity and access

- Source path: `Unsupervised_Learning/1_k_means_clustering/dataset/Mall_Customers.csv`.
- Pinned source revision: `810a26170e890d6140c2439d0739a09afbb5ec48`.
- SHA-256: `194975e1f84d29ee7a99ca72bc14dcd55af355384f35171ef7e9e053ac7f6612`.
- Exact source file size: 3,780 bytes; 200 records and five columns.
- Local destination: `data/local/mall_customers/Mall_Customers.csv`.
- Acquisition: run `uv run python scripts/download_mall_customers.py` from the
  project root. Existing files are also checksum-verified before acceptance.
- Package loader: `dsm_project.data.mall_customers.load_mall_customers`; it
  verifies exact identity by default and validates schema and measurements.
- Original attribution supplied by the source: [Mall Customer Segmentation Data
  on Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python).
- Pinned CSV: [source data file](https://github.com/kashifliaqat/Data_Science_and_Machine-Learning/blob/810a26170e890d6140c2439d0739a09afbb5ec48/Unsupervised_Learning/1_k_means_clustering/dataset/Mall_Customers.csv).

One row is a supplied customer record. CustomerID is a unique record identifier,
not an input. The source records Gender as Male/Female; this field is preserved
for provenance and excluded from clustering. These categories must not be
interpreted as an exhaustive account of gender. Excluding the field alone does
not establish fair or appropriate downstream use.

| Source field | Meaning and boundary |
|---|---|
| CustomerID | Identifier; excluded from geometry |
| Gender | Recorded source category; excluded from geometry |
| Age | Years, according to source description; DBSCAN input |
| Annual Income (k$) | Income in thousands of dollars, according to the header |
| Spending Score (1-100) | Supplied score; construction and validation unknown |

Sampling dates, selection mechanism, original mall, geographic coverage,
consent, repeated-customer structure, and score construction are not documented
in this mirror. A verified checksum establishes file identity, not population
representativeness, lawful redistribution, or causal meaning. The exact mirror's
license has not been independently established; we do not bundle the raw CSV
into the package or claim unrestricted reuse. Confirm access terms before a
public data redistribution or operational deployment.

## Development boundaries fixed before results

### Supervised methods

Reuse existing dataset adapters, final-test reservations, seeds, and label
semantics. Fit each learned transformation inside each training fold. Diabetes
measurement-zero replacement and median imputation follow the existing declared
columns; tree geometry does not require standardization. Concrete splits must
keep mixture groups intact, including during training-only cross-validation.
Breast-cancer target remains one for malignant and zero for benign.

Every method receives a simple baseline and an explicitly distinguished trusted
reference. Retain losing candidates and fold scores. Record settings, random
seeds, versions, timing, and split identity. Do not change search grids after
viewing validation metrics. Reserved final-test observations remain outside all
learned transformations and scoring until the later project-wide freeze.

### Mall clustering

This is an exploratory description of the supplied 200 records, not a supervised
prediction experiment. Fit StandardScaler to the complete declared exploratory
table and state this transductive scope explicitly. Do not present its silhouette
scores as held-out generalization evidence or claim an objectively correct
number of customer types.

For K-means, retain all `k = 2, 3, 4, 5, 6` candidate results and the one-cluster
inertia baseline. Record initialization seeds, repeated-run variability,
silhouette, inertia, cluster support, and sensitivity to initialization.

For DBSCAN, retain every combination of `eps = 0.3, 0.5, 0.7, 1.0` and
`min_samples = 3, 5, 10` in standardized three-feature space. Report noise
fraction, number of non-noise clusters, and cluster support; do not nominate a
winner by silhouette alone. Compute silhouette only when at least
two valid clusters remain, and identify explicitly whether noise is excluded.
A high silhouette after rejecting most records is not sufficient evidence of a
useful partition. Do not invent a standard out-of-sample `predict` interface for
DBSCAN or apply ordinary supervised cross-validation to its cluster labels.

K-means uses two input features while DBSCAN's source investigation uses three.
Their primary silhouette scores therefore describe different geometries and
must not be ranked as a controlled algorithm comparison. A direct comparison,
if added, must first fix the same observations, scaling, and feature matrix.

### Wine PCA

Use all 178 Wine observations for an explicitly exploratory representation
study. Standardize the thirteen chemical features on that table and fit our
PCA, with cultivar labels excluded from all fitting and component-count
selection. Retain component counts `1, 2, 3, 5, 10, 13`. Record explained
variance and in-sample reconstruction error relative to a mean reconstruction
baseline, clearly identified as descriptive reconstruction rather than held-out
generalization. A trusted PCA comparison must align subspaces rather than
require identical arbitrary component signs. High retained variance alone does
not establish preservation of cultivar information or improved classification.

### Synthetic geometry diagnostics

The source comparison generates these independent controlled datasets:

| Generator | Fixed source settings |
|---|---|
| `make_blobs` | 1,000 samples; three centers; random_state=42 |
| `make_moons` | 500 samples; noise=0.1; random_state=42 |
| `make_circles` | 1,000 samples; factor=0.5; noise=0.05; random_state=42 |

These generated labels support a diagnostic of known geometric assumptions,
not customer categories or evidence about clinical or physical populations.
Record the generator/library version because fixed seeds alone do not guarantee
identical data across library releases. Keep these diagnostics separate from
mall evidence and do not tune on their known labels while claiming discovery.

## Interpretation and release boundary

Use we/our author voice in the case studies, while retaining technical registry
keys and paths. Report uncertainty with its assumptions and state when it is
only descriptive sensitivity. Interpret errors, empty or tiny clusters, noise,
representation loss, and unfavorable comparisons as evidence, not obstacles to
hide. None of these educational investigations authorizes clinical decisions,
customer targeting, concrete certification, or claims about an entire population.

Completing algorithm development does not finish the professor's whole product
rubric. Final selection, sealed-test evaluation, artifact promotion, operational
evidence, and a recoverable release remain separate project milestones.
