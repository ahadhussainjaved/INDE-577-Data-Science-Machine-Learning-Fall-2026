# Supervised Learning

Supervised learning uses labeled observations to learn a relationship between input features and a target. Regression predicts numerical quantities; classification predicts categories or class probabilities.

Our investigations explain their questions, data, mathematics, implementations, evaluation, failures, and limitations. Reusable algorithms live under `src/dsm_project/algorithms/student/` and are imported by the notebooks.

## Algorithm coverage

| Required algorithm | Investigation | Status |
|---|---|---|
| Linear regression | [Concrete compressive strength](01-concrete-linear-regression.ipynb) | Development evaluation and notebook available; final testing pending |
| Logistic regression | [Breast cancer classification](02-breast-cancer-logistic-regression.ipynb) | Development evaluation and notebook available; final testing pending |
| Neural network | [Fashion-MNIST classification](03-fashion-mnist-neural-network.ipynb) | Development evaluation and notebook available; final testing pending |
| K-nearest neighbors | Pima diabetes classification; notebook pending | Classifier implemented and tested; development evaluation pending |
| Classification tree | To be selected | Pending |
| Regression tree | To be selected | Pending |
| Random forest | To be selected | Pending |
| AdaBoost | To be selected | Selected as the additional ensemble; implementation pending |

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

## Evaluation conventions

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

Our results support educational investigations. They do not establish clinical, structural-safety, or production suitability.