# Supervised Learning

Supervised learning uses labeled observations to learn a relationship between input features and a target. Regression predicts numerical quantities; classification predicts categories or class probabilities.

Our investigations explain their questions, data, mathematics, implementations, evaluation, failures, and limitations. Reusable algorithms live under `src/dsm_project/algorithms/student/` and are imported by the notebooks.

## Algorithm coverage

| Required algorithm | Investigation | Status |
|---|---|---|
| Linear regression | [Concrete compressive strength](01-concrete-linear-regression.ipynb) | Development evaluation and notebook available; final testing pending |
| Logistic regression | [Breast cancer classification](02-breast-cancer-logistic-regression.ipynb) | Development evaluation and notebook available; final testing pending |
| Neural network | [Fashion-MNIST classification](03-fashion-mnist-neural-network.ipynb) | Development evaluation and notebook available; final testing pending |
| K-nearest neighbors | [Pima diabetes classification](04-diabetes-knn.ipynb) | Development evaluation and notebook available; final testing pending |
| Classification tree | [Diabetes rule partitions](05-diabetes-classification-tree.ipynb) | Development available; final testing pending |
| Regression tree | [Concrete tree alternatives](06-concrete-trees-and-forests.ipynb) | Development available; final testing pending |
| Random forest | [Concrete bootstrap averaging](06-concrete-trees-and-forests.ipynb) | Development available; final testing pending |
| AdaBoost | [Breast cancer weighted stumps](07-breast-cancer-adaboost.ipynb) | Additional ensemble developed; final testing pending |

Support vector machines are optional additional scope and do not replace the ensemble requirement.

## Model and dataset documentation

### Concrete regression

- [Dataset card](../../docs/DATASET_CARD.md)
- [Model card](../../docs/MODEL_CARD.md)
- [Algorithm tests](../../tests/test_student_linear_regression.py)
- [Numerical verification](../../tests/test_concrete_verification.py)

### Breast cancer classification

- [Dataset card](../../docs/BREAST_CANCER_DATASET_CARD.md)
- [Model card](../../docs/BREAST_CANCER_MODEL_CARD.md)
- [Algorithm tests](../../tests/test_student_logistic_regression.py)
- [Matched reference tests](../../tests/test_logistic_reference.py)
- [Evaluation tests](../../tests/test_breast_cancer_experiments.py)

### Fashion-MNIST classification

- [Dataset card](../../docs/FASHION_MNIST_DATASET_CARD.md)
- [Model card](../../docs/FASHION_MNIST_MODEL_CARD.md)
- [Development experiments](../../docs/FASHION_MNIST_DEVELOPMENT.md)
- [Mathematical tests](../../tests/test_neural_network_math.py)
- [Estimator tests](../../tests/test_student_neural_network.py)
- [Reference calculations](../../tests/test_neural_network_reference.py)
- [Evaluation tests](../../tests/test_fashion_mnist_experiments.py)

### Diabetes outcome classification

- [Dataset card](../../docs/DIABETES_DATASET_CARD.md)
- [Model card](../../docs/DIABETES_MODEL_CARD.md)
- [Development protocol and results](../../docs/DIABETES_DEVELOPMENT.md)
- [Algorithm tests](../../tests/test_student_knn.py)
- [Matched reference tests](../../tests/test_knn_reference.py)
- [Preprocessing tests](../../tests/test_preprocessing.py)
- [Evaluation implementation](../../src/dsm_project/experiments/diabetes.py)
- [Evaluation tests](../../tests/test_diabetes_experiments.py)
- [Report-writer tests](../../tests/test_diabetes_reporting.py)

Our selection uses five stratified folds within the training partition and fits the complete preprocessing pipeline separately in each fold. Validation supports the comparison and failure audit; reserved final-test features remain untransformed and unscored.

## Evaluation conventions

Our [tree and ensemble protocol](../../docs/TREE_ENSEMBLE_PROTOCOL.md) fixes the candidate grids before evaluation. The [model card](../../docs/TREE_ENSEMBLE_MODEL_CARD.md) reports retained development evidence and limitations. Full pipelines are refitted within each training-only fold; concrete folds keep mixture compositions together.

- Separate training, validation, and final-test roles.
- Fit learned preprocessing on training observations only.
- Match partitioning to dependence, class balance, and the investigation.
- Compare our implementations with simple baselines and trusted references.
- Report appropriate metrics, uncertainty, and important failure patterns.
- Keep final-test scoring reserved until development choices are frozen.

Fixed transformations, such as dividing known pixel encodings by 255, do not estimate dataset statistics.

## Running our investigations

Follow the [root setup instructions](../../README.md).

Select the project environment, restart the kernel, and run all cells in order.

From the repository root, obtain concrete data with:

`uv run python scripts/download_concrete.py`

Obtain Fashion-MNIST training data with:

`uv run python scripts/download_fashion_mnist.py`

The breast cancer dataset is included with scikit-learn and requires no separate download.

Obtain the checksum-verified Pima diabetes CSV with:

`uv run python scripts/download_diabetes.py`

Formal license verification for this exact CSV mirror remains open. See its dataset card for provenance, historical population, and missing-measurement conventions.

Our results support educational investigations. They do not establish clinical, structural-safety, or production suitability.
