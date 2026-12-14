# Student implementation guide

## Completed implementation and extension boundary

Our completed repository combines NumPy algorithms, validated data contracts,
reproducible experiments, saved final evidence, artifact serialization, an
educational prediction API and client, structured logs, tests, containers, and
continuous integration. The [notebook catalogue](notebooks/README.md) maps the
applied investigations; [repository layout](docs/REPOSITORY_LAYOUT.md) maps the
public family packages and compatibility core.

Public imports use `dsm_project.linear_models`, `neural_networks`, `neighbors`,
`trees`, `ensembles`, `decomposition`, and `clustering`. These export the exact
existing evaluated classes. The definitions under `algorithms/student/` and
the original registry remain active so frozen evidence and serialized models
retain their import identities. New layout does not mean copied algorithms.

## What an extension must implement

Our team owns four kinds of implementation:

1. **Scientific code:** algorithms appropriate to the question, with an
   inspectable implementation and a public family import.
2. **Domain code:** ingestion, validation, features, task definitions, and
   leakage-resistant partitions.
3. **Evidence code:** metrics, comparisons, stress tests, and model-selection
   logic that match the actual decision.
4. **Product code:** API, client behavior, monitoring, and failure handling
   needed by the declared user.

Notebooks demonstrate this work; reusable behavior belongs in the package.

## The implementation loop

For a new algorithm or investigation:

1. Write its mathematical contract: inputs, fitted quantities, objective,
   update rule or solver, outputs, assumptions, and failure conditions.
2. Implement a small public interface with `fit` and `predict`, `transform`, or
   another task-appropriate operation.
3. Connect the implementation to an appropriate public family and the registry
   at `src/dsm_project/algorithms/registry.py` when configuration needs it.
4. Test an exactly or analytically checkable case.
5. Test invalid shapes, invalid hyperparameters, use before fitting, and
   reproducibility where randomness is present.
6. Compare with a trusted library when objectives and conventions agree;
   explain expected disagreements.
7. Run the estimator within the declared experiment and data boundaries.
8. Communicate mathematics, figures, evidence, uncertainty, and failure in a
   notebook using the [case-study standard](docs/NOTEBOOK_CASE_STUDY_STANDARD.md).
9. Use a focused pull request and review both the science and software behavior.

## Course-topic implementation map

| Family | Owned mathematical core | Comparison evidence |
|---|---|---|
| Linear models | Prediction, losses, gradients, optimizer, fitted state | Analytic solution, gradient checks, trusted solver |
| Neural networks | Layers, forward pass, backpropagation, updates | Finite-difference gradient and trusted reference |
| Neighbors | Distance, neighbor search, voting | Hand-computable neighborhood and trusted estimator |
| Trees | Split criterion, split search, stopping, traversal | Analytic split and trusted shallow CART |
| Ensembles | Bootstrap logic, averaging, weighted boosting updates | Single-model baseline and trusted ensemble |
| Decomposition | Centering, fitted representation, reconstruction | Variance/reconstruction identity and trusted solver |
| Clustering | Assignment, center updates or density expansion | Hand-computable geometry, sensitivity, trusted method |

The original [assignment](ASSIGNMENT.md) remains authoritative for course
coverage. See the [algorithm API](docs/ALGORITHM_API.md) and existing algorithm
tests for the completed contracts and numerical limitations.

## Trusted references are measuring instruments

Scikit-learn supports visibly separate trusted comparisons. The reference
catalog also supports the retained installation/smoke runtime. Calling
`fit_supervised_candidate(...)` uses that reference path; the registry and
public family packages expose our implementations. Results, plots, logs, and
presentations must preserve this distinction.

## Promotion into the product

The completed educational product uses our NumPy concrete random forest after
the frozen quality gate. The active example API remains a separate smoke path.
Read the [product model card](docs/PRODUCT_MODEL_CARD.md) and
[operations record](docs/OPERATIONS.md) for artifact identity, promotion,
rollback, observed behavior, and limits.

Future promotion requires mathematical, software, integration, and review
evidence appropriate to a new decision. Preserve the completed final receipt,
frozen settings and implementation bytes. A changed model requires a new
evaluation design rather than another silent run on the completed final set.
