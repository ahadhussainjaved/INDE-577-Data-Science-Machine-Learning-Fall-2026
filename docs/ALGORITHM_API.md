# Our algorithm API

Our NumPy estimators have public imports under `dsm_project.linear_models`,
`neural_networks`, `neighbors`, `trees`, `ensembles`, `decomposition`, and
`clustering`. The [repository layout](REPOSITORY_LAYOUT.md) maps all thirteen
exports to their exact original class objects. Evaluated definitions and
registry imports remain under `algorithms/student/` and `algorithms/linear.py`
for frozen-evidence and serialized-model compatibility. Scikit-learn base
classes support cloning/pipelines; trusted estimators remain separate references.

## Construction and common contract

```python
from dsm_project.clustering import NumpyKMeans
from dsm_project.linear_models import ConcreteLinearRegressor
from dsm_project.algorithms import create_student_algorithm

tree = create_student_algorithm("classification_tree", max_depth=2)
tree.fit([[0.0], [1.0], [4.0], [5.0]], [0, 0, 1, 1])
labels = tree.predict([[0.5], [4.5]])
probabilities = tree.predict_proba([[0.5], [4.5]])

pca = create_student_algorithm("pca", n_components=1)
coordinates = pca.fit_transform([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
reconstructed = pca.inverse_transform(coordinates)
```

`fit` returns self; `get_params`/`set_params` expose settings; cloning is supported.
Inputs are finite real matrices `(n_samples, n_features)` with vector targets and
sorted integer class labels. All estimators record `n_features_in_`.
Prediction requires the fitted feature count. Identifiers/targets are excluded.
We validate inputs/settings and reject unfitted prediction. Methods have type
hints and NumPy-style docstrings; fitted quantities have trailing underscores.
Raw inputs are not mutated or retained as mutable references. Changed settings
require refitting; predictions use fitted state. Set `random_state` to reproduce
randomness. Handle missingness and scaling upstream.

## Registry and fitted evidence

| Registry key | Class | Main fitted state |
|---|---|---|
| `batch_linear_regression` | `BatchLinearRegressor` | `coef_`, `intercept_`, `loss_history_` |
| `concrete_linear_regression` | `ConcreteLinearRegressor` | `coef_`, `intercept_`, `loss_history_`, `n_iter_`, `converged_` |
| `logistic_regression` | `BatchLogisticClassifier` | `classes_`, `coef_`, `intercept_`, `loss_history_`, `converged_` |
| `neural_network` | `NumpyMLPClassifier` | `classes_`, `coefs_`, `intercepts_`, `loss_curve_`, `n_iter_` |
| `knn` | `NumpyKNNClassifier` | `classes_`, `training_features_`, `training_targets_`, `n_neighbors_`, `metric_`, `weights_` |
| `classification_tree` | `NumpyDecisionTreeClassifier` | `tree_`, `classes_`, `feature_importances_` |
| `regression_tree` | `NumpyDecisionTreeRegressor` | `tree_`, `feature_importances_` |
| `random_forest_classifier` | `NumpyRandomForestClassifier` | `estimators_`, `classes_`, `estimators_samples_`, `estimator_seeds_` |
| `random_forest_regression` | `NumpyRandomForestRegressor` | `estimators_`, `estimators_samples_`, `estimator_seeds_` |
| `adaboost` | `NumpyAdaBoostClassifier` | `estimators_`, `estimator_weights_`, `estimator_errors_`, `sample_weight_history_` |
| `pca` | `NumpyPCA` | `mean_`, `components_`, `singular_values_`, `explained_variance_ratio_` |
| `kmeans` | `NumpyKMeans` | `cluster_centers_`, `labels_`, `inertia_`, `n_iter_` |
| `dbscan` | `NumpyDBSCAN` | `labels_`, `core_sample_indices_`, `components_` |

## Objectives and supported behavior

**CART trees** ([source](../src/dsm_project/algorithms/student/trees.py)) greedily
reduce weighted Gini impurity for classification and weighted squared error
for regression. Leaves return class proportions or weighted target means.
`fit(X, y, sample_weight=None)` accepts nonnegative finite weights with positive
total mass. Zero-weight rows do not count toward leaf-size constraints.
Controls are `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`,
and `random_state`. `tree_` exposes splits and children. Gain ties prefer the first
feature and smallest threshold within tolerance; class ties prefer the smallest
label. We do not implement pruning or missing-value routing.

**Random forests** ([source](../src/dsm_project/algorithms/student/random_forest.py))
average independent tree predictions; classifiers average leaf probabilities.
`n_estimators`, tree controls, `bootstrap`, and `random_state` govern fitting.
Bootstraps sample positive-weight rows uniformly with replacement; weights affect
impurity, not sampling probability. A feature subset is drawn once per node;
a constant sampled subset can leave an impure leaf.
Our RNG, tie conventions, and sampled rows differ from scikit-learn's forest;
equal seeds alone do not imply identical forests. No out-of-bag score is offered.

**AdaBoost** ([source](../src/dsm_project/algorithms/student/adaboost.py)) implements
binary discrete SAMME with our weighted depth-one CART trees. For stump error
$e_t$, its voting weight is $\alpha_t=\eta\log((1-e_t)/e_t)$; misclassified rows
receive a factor $\exp(\alpha_t)$ before normalization. Controls are
`n_estimators`, `learning_rate`, and `random_state`. Perfect stumps stop early
with finite weight one; an initial stump must beat random guessing. The binary
normalized `decision_function` lies in `[-2, 2]`; `predict_proba` applies its
logistic/softmax transformation. These scores are not calibrated clinical risks.

**PCA** ([source](../src/dsm_project/algorithms/student/decomposition.py)) uses a
centered SVD to minimize rank-k orthogonal reconstruction squared error.
`n_components` is integer or None; scaling is not automatic. `transform` and
`inverse_transform` use fitted directions/mean. Explained variance uses
`n_samples - 1`; constant data receive zero variance ratios. Signs and tied
eigenspace bases are arbitrary, so verification compares subspaces.

**K-means** ([source](../src/dsm_project/algorithms/student/clustering.py)) minimizes
within-cluster squared Euclidean distance with vanilla k-means++/Lloyd updates.
Controls are `n_clusters`, `n_init`, `max_iter`, absolute-distance `tol`, and
`random_state`. We retain the lowest-inertia restart and relocate empty clusters.
Duplicates can yield fewer clusters. `predict` assigns nearest centers;
`transform` returns ordinary Euclidean distances.

**DBSCAN** (same source) expands closed `eps` neighborhoods with at least
`min_samples` observations, including the point itself. Border points do not
connect core regions; ambiguous borders join the first discovered region.
`fit_predict` returns labels, with `-1` for noise. There is no out-of-sample
`predict`. Our batch implementation uses quadratic neighborhood work/storage.

## Verification and completed evidence

Analytic, validation, fitted-state, and trusted-reference checks:
`tests/test_student_{trees,random_forest,adaboost,pca,clustering}.py` and
`tests/test_{tree,random_forest,pca,clustering}_reference.py`. These verify package
implementation, mathematical agreement, reproducibility, and explicit state.
The [public import tests](../tests/test_public_algorithm_packages.py) verify
object identity and preserve the original defining modules. Completed
[notebooks](../notebooks/README.md), the [saved final report](final_evaluation_report.md),
[product model card](PRODUCT_MODEL_CARD.md), and [operations record](OPERATIONS.md)
provide the separate evidence for applied results and the educational product.
