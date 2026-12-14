# Start here

This repository contains our completed Machine Learning Investigation
Workbench: tested NumPy algorithms, self-contained case studies, a recorded
final evaluation, and an educational concrete-strength product. Read the
[assignment](ASSIGNMENT.md) for the original course requirements and the
[repository layout](docs/REPOSITORY_LAYOUT.md) for the public package families
and preserved implementation paths.

## Prepare the environment

Open the repository root and run:

```powershell
uv sync --locked
uv run python scripts/setup_project.py
uv run dsm-project verify
```

Setup checks the package and registers the **DSM Project** notebook kernel.
The small example configuration still supports installation and smoke checks;
the completed educational product has its own concrete configuration and API.

## Read the completed investigations

Start with the [notebook catalogue](notebooks/README.md), then select a
supervised or unsupervised case study. The separate Mall K-means and DBSCAN
reports are Modules 9 and 10. Each report imports reusable package code and
explains its mathematics, evidence, failure cases, and limits.

The [final evaluation report](docs/final_evaluation_report.md) and
[final notebook](notebooks/11-final-evaluation-and-product.ipynb) read the saved
aggregate evidence from the one frozen evaluation. Ordinary notebook execution
does not repeat final-test fitting or scoring. Development notebooks retain
the boundaries under which their original evidence was produced.

For fresh development-notebook runs, prepare only their documented data:

```powershell
uv run python scripts/download_concrete.py
uv run python scripts/download_fashion_mnist.py
uv run python scripts/download_diabetes.py
uv run python scripts/download_mall_customers.py
```

The Fashion-MNIST command downloads training files only. Breast cancer and Wine
are supplied with scikit-learn. Consult each dataset card for provenance and
access terms; local data remain ignored under `data/local/`.

## Verify the project

```powershell
uv run ruff check src tests scripts
uv run pytest -q
```

The tests cover algorithm mathematics, public import identity, data boundaries,
artifacts, API behavior, operations, and all retained notebooks. The final
notebook verifies saved aggregate checksums without reopening held-out data.

## Use the package and educational product

Public imports follow algorithm families, for example:

```python
from dsm_project.clustering import NumpyKMeans
from dsm_project.ensembles import NumpyRandomForestRegressor
from dsm_project.linear_models import BatchLogisticClassifier
```

These are the same evaluated classes used by the existing registry and saved
models. See the [algorithm API](docs/ALGORITHM_API.md),
[implementation guide](STUDENT_IMPLEMENTATION_GUIDE.md),
[product contract](docs/PRODUCT_CONTRACT.md), and
[operations guide](docs/OPERATIONS.md).

## Extend the work deliberately

The [guided notebook template](notebooks/00-guided-case-study-template.ipynb)
remains available for a new investigation. Declare its data, mathematics,
preprocessing and evaluation boundaries before fitting. Put reusable behavior
in the package, and test analytical cases and trusted comparisons. Keep the
frozen final procedure and its evidence intact; a changed model needs a new
evaluation design rather than treating the completed final set as unseen.

Use focused branches and reviewed pull requests for future work, following the
original assignment and project checklist.
