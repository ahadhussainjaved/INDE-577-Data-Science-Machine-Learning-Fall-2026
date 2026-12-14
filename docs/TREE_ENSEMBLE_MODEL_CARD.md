# Model card: tree and ensemble development comparisons

We compare our CART classifiers/regressors, random-forest regression and
binary AdaBoost within our existing educational dataset suite.
The [predeclared protocol](TREE_ENSEMBLE_PROTOCOL.md) fixes candidate grids
and evaluation boundaries before these comparisons.
All supervised final-test sets remain unevaluated. No new estimator is
promoted to the prediction API or a clinical/engineering deployment.

## Questions, data and intended use

| Investigation | Dataset and target | Notebook |
|---|---|---|
| Nonlinear threshold rules with missing measurements | Historical Pima diabetes; Outcome=1 positive | [Classification tree](../notebooks/supervised/05-diabetes-classification-tree.ipynb) |
| Tree partitions and averaging for unseen mixtures | UCI Concrete; strength in MPa | [Regression tree and forest](../notebooks/supervised/06-concrete-trees-and-forests.ipynb) |
| Sequential reweighting as a logistic-model alternative | Wisconsin Diagnostic; is_malignant=1 | [AdaBoost](../notebooks/supervised/07-breast-cancer-adaboost.ipynb) |

These datasets follow Kashif's teaching datasets; our package implementations,
evaluation and narratives are our own. Provenance, observation units,
representativeness and access are recorded in the
[diabetes](DIABETES_DATASET_CARD.md), [concrete](DATASET_CARD.md) and
[breast-cancer](BREAST_CANCER_DATASET_CARD.md) cards. The diabetes mirror's
formal license remains unverified; it is not asserted to be CC0 or MIT.

Intended users are readers investigating modeling assumptions and reproducible
evidence. Results must not diagnose disease, automate treatment/screening,
certify concrete strength, accept engineering work or establish causal effects.

## Implementations and public interfaces

Implementations reside under src/dsm_project/algorithms/student/:

- trees.py: NumpyDecisionTreeClassifier and NumpyDecisionTreeRegressor.
- random_forest.py: classifier and regressor variants; the applied forest
  comparison here uses NumpyRandomForestRegressor.
- adaboost.py: NumpyAdaBoostClassifier, binary discrete SAMME.

All expose compatible constructor parameters, fit/predict, validated numerical
boundaries, type hints and NumPy-style documentation. Classifiers additionally
expose predict_proba; AdaBoost exposes decision_function. Fitted tree nodes,
class order, dimensions, impurity importances, bootstrap positions/seeds and
boosting weights/errors are explicit. Changing constructor settings requires
refitting to change fitted predictions.

CART greedily reduces weighted Gini impurity or squared error. Leaves predict
class proportions or weighted target means. Split ties prefer feature index
then threshold within tolerance; class-vote ties choose the first sorted
class. This is local optimization rather than a global tree search.
The forest averages independently bootstrapped trees with node-level feature
sampling. It has no OOB scoring, pruning or automatic missing-value routing.
A constant sampled feature subset may leave an impure node. Zero-weight
forest rows are omitted from its bootstrap population.

AdaBoost fits weighted Gini stumps, computes alpha as learning_rate times
log((1-error)/error), reweights misclassified rows in log space and aggregates
votes. A perfect stump stops with finite vote one; an initial stump no better
than chance is rejected. Later such rounds stop. Its normalized binary SAMME
margin transformation follows the matched sklearn convention and is not
probability calibration. Multiclass boosting and SAMME.R are outside scope.

## Development and selection boundaries

| Dataset | Training | Validation | Reserved final test | Training-fold design |
|---|---:|---:|---:|---|
| Diabetes | 460 | 154 | 154 | Three stratified shuffled folds, seed 440 |
| Concrete | 597 | 253 | 180 | Three GroupKFold folds by composition |
| Breast cancer | 341 | 114 | 114 | Three stratified shuffled folds, seed 440 |

Existing outer split seeds remain 438/439; estimators use seed 438.
Each candidate/fold clones the complete zero masking, median imputation,
standardization and estimator pipeline. Fold-specific statistics and original
positions are retained for audit. Scaling preserves our shared boundary
although positive affine scaling is unnecessary for tree geometry.
Diabetes masking is limited to five declared measurement columns; legitimate
zero pregnancies are retained.

Eight classification-tree candidates, eight regression-tree candidates,
four forests and four AdaBoost candidates yield 72 retained fold scores.
Selection maximizes unrounded mean balanced accuracy or minimizes mean RMSE.
Exact ties retain the first listed candidate. Fold SD is descriptive and is
not an independent confidence interval.

Validation has already been inspected during earlier investigations, so these
results are development evidence rather than independent confirmation.
No validation-driven grid or decision-threshold changes are made.

## Selected settings and training-CV evidence

| Method | Selected settings | Mean primary score | Fold SD |
|---|---|---:|---:|
| Classification tree | depth 5; minimum leaf 5 | Balanced accuracy 0.682081 | 0.042984 |
| Regression tree | depth 6; minimum leaf 1 | RMSE 10.035413 MPa | 0.419547 MPa |
| Regression forest | 40 trees; depth 8; minimum leaf 3; sqrt features | RMSE 7.965486 MPa | 0.143980 MPa |
| AdaBoost | 25 stumps; learning rate 0.5 | Balanced accuracy 0.964009 | 0.011864 |

The regression-tree runner-up (unlimited depth, leaf 5) scores 10.035540 MPa,
only about 0.00013 MPa worse. This tiny difference does not establish a stable
uniquely optimal depth. All losing candidates remain in the retained tables.

## Validation: diabetes classification tree

| Metric | Training-prior baseline | Our selected tree | Matched sklearn tree |
|---|---:|---:|---:|
| Balanced accuracy | 0.500000 | 0.712778 | 0.712778 |
| Accuracy | 0.649351 | 0.759740 | 0.759740 |
| Positive recall | 0 | 0.555556 | 0.555556 |
| Negative recall | 1 | 0.870000 | 0.870000 |
| Positive precision | 0 by display convention | 0.697674 | 0.697674 |
| ROC AUC | 0.500000 | 0.785926 | 0.781574 |
| Log loss | 0.647865 | 2.481636 | 2.259690 |
| Brier score | 0.227702 | 0.188303 | 0.185885 |

Confusion counts are TN=87, FP=13, FN=24, TP=30. The tree misses 24 of 54
positive outcomes. Six positives receive exact-zero probabilities and three
negatives receive exact-one probabilities. Consequently **log loss is much
worse than the prior baseline** despite better balanced accuracy/Brier score.
Pure-leaf proportions are not reliable clinical risks.

Individual 95% Wilson intervals are approximately 0.4238â€“0.6800 for positive
recall, 0.7902â€“0.9224 for negative recall and 0.5489â€“0.8140 for positive
precision. They assume independent binomial observations conditional on the
fitted classifier and exclude training/selection uncertainty.

## Validation: concrete regression

| Model | RMSE (MPa) | MAE (MPa) | RÂ² |
|---|---:|---:|---:|
| Training-mean baseline | 18.358770 | 14.485301 | -0.020956 |
| Our tree | 9.225419 | 6.993276 | 0.742195 |
| Matched sklearn tree | 9.590689 | 7.270199 | 0.721375 |
| Our forest | 8.346299 | 6.319937 | 0.788988 |
| Matched sklearn forest | 8.868624 | 6.659181 | 0.761750 |

Our earlier linear model recorded RMSE 11.197403 MPa on the same validation
partition. These repeatedly inspected development comparisons do not establish
independent superiority. Legitimate tied rules, float32 thresholds, bootstrap
draws and feature sampling can change real-data reference predictions.

Individual 95% fixed-prediction grouped-bootstrap RMSE intervals are
7.6636â€“10.7884 MPa for our tree and 6.4674â€“10.0443 MPa for our forest.
We resample all 86 validation compositions with replacement, retaining all
their ages, using 2,000 draws and seed 438. These intervals exclude refitting,
selection and population shift and are not paired comparison tests or
individual strength prediction intervals.

Largest absolute errors remain 34.7619/28.7237 MPa. Overall mean residuals
(observed minus predicted) are 2.3211/2.1677 MPa. In the 40 validation
measurements older than 90 days, mean underprediction is about
6.9746/6.6026 MPa. Reduced aggregate error does not eliminate condition-specific
failure. Averaging responses cannot supply a safe extrapolative strength law.

## Validation: breast-cancer AdaBoost

| Metric | Training-prior baseline | Our AdaBoost | Matched sklearn AdaBoost |
|---|---:|---:|---:|
| Balanced accuracy | 0.500000 | 0.904520 | 0.904520 |
| Accuracy | 0.622807 | 0.921053 | 0.921053 |
| Malignant recall | 0 | 0.837209 | 0.837209 |
| Benign recall | 1 | 0.971831 | 0.971831 |
| Malignant precision | 0 by display convention | 0.947368 | 0.947368 |
| ROC AUC | 0.500000 | 0.974288 | 0.974288 |
| Log loss | 0.662722 | 0.318629 | 0.318629 |
| Brier score | 0.234941 | 0.084609 | 0.084609 |

Confusion counts are TN=69, FP=2, FN=7, TP=36. Seven malignant samples are
missed. Individual Wilson intervals are approximately 0.7003â€“0.9188 for
malignant recall, 0.9030â€“0.9922 for benign recall and 0.8271â€“0.9854 for
malignant precision.

Our existing logistic investigation recorded balanced accuracy 0.953488,
malignant recall 0.906977 and log loss 0.103730 on the same split.
**AdaBoost is retained as an alternative that did not improve that prior
development result.** Its CV-to-validation gap is another reason for caution;
we do not tune against validation to erase it.

Normalized binary SAMME bounds probability scores near 0.1192â€“0.8808 even
for unanimous votes. These are algorithmic scores, not calibrated cancer
probabilities. Sparse score bins cannot establish calibration, and intervals
do not quantify individual risk or establish simultaneous coverage.

## Reproducibility, retained evidence and verification

Run **uv run python scripts/run_tree_ensemble_development.py** from the root
after verified diabetes/concrete download steps. Default output is ignored
artifacts/tree-ensemble-development/; the --output-dir option chooses another
destination.

Published aggregate files use docs/tree_ensemble_ followed by the method name
and _cv_results.csv, _cv_summary.csv or _metrics.csv. Per-row clinical validation
outputs are retained locally under ignored artifacts, not in the final source
tree or named release assets; the runner can reproduce development diagnostics.
The shared [run metadata](tree_ensemble_run_metadata.json) records software
versions, data/configuration/code hashes, selected settings, split membership
and every fold's fitted medians/scaling statistics. Source-file hashes identify
the evaluated code even when the recorded commit is a checkpoint base.
Runtime columns are machine-specific and not deterministic.

Tests verify hand-computable objectives, weighted leaves/stumps, analytic
updates, fitting-state independence, reproducible bootstraps, trusted
unambiguous fixtures and reference aggregation on identical sampled rows.
Experiment tests observe preprocessing calls, verify cloned fold statistics
and group separation, and alter reserved features without changing selection
or validation predictions. Notebooks import package estimators and reproduce
calculations from clean kernels.

## Decision and limitations

We retain unfavorable probability behavior and AdaBoost's loss to logistic
regression. No new model is promoted, no final test is scored and no supervised
release claim follows from these studies. Final model selection must be frozen
before a separate final-evaluation step.

Known limitations include observational selection, missing patient grouping,
measurement-code conventions, unverified diabetes-mirror licensing,
within-mixture dependence, small class counts, unstable tree partitions and
model-selection uncertainty excluded from conditional intervals. Predictive
fit and feature importance do not establish causal, fairness, calibration or
safety claims.
