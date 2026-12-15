# Course requirements and project guidance

This summary follows the professor's message supplied for this repository. It
distinguishes the graded course requirements from the inherited scaffold and
the project's chosen service, operations and release work. The original
scaffold remains attributed in [package provenance](COURSE_PACKAGE_PROVENANCE.md);
the adapted [assignment guidance](../ASSIGNMENT.md) describes this workbench.

## Grading rubric

| Category | Points | Required evidence |
|---|---:|---|
| Machine-learning package | 30 | Genuine implementations of all ten required algorithm families under `src/`, imported by notebooks; coherent documented APIs, mathematical agreement, input validation, reproducible randomness, NumPy-style docstrings, type hints and explicit fitted state |
| Applied teaching notebooks | 25 | Every required algorithm in at least one polished, coherent case study with a real question, sourced data, explained features/targets, exploration, intuition/mathematics, package imports, preprocessing/splits, appropriate metrics, interpretation, failure modes and conclusions |
| Testing and correctness | 15 | Analytically verifiable examples, core unit tests, invalid-input/unfitted checks, shape/output contracts, determinism and appropriate trusted-library comparisons; tests assess package behavior beyond notebook execution |
| Software engineering and CI | 10 | Automatic push/PR CI, clean installation, passing unit tests, lint/format checks, notebook structure or execution checks, declared/locked dependencies, fresh-clone reproducibility and no committed credentials or machine-specific paths |
| Documentation and repository usability | 10 | README goals, setup, tests, example execution, package organization, notebook-to-algorithm mapping, data sources/licenses/downloads and limitations; useful subpackage documentation |
| Data, evaluation and professional judgment | 5 | Provenance, respected train/validation/test boundaries, no preprocessing leakage, suitable metrics, imbalance/subgroup analysis, appropriate uncertainty/variability and ethical/licensing/privacy/sampling discussion |
| Git and collaboration evidence | 5 | Meaningful branches/PRs, coherent commits, PR descriptions/testing evidence, reviews, documented contributions and a final repository without unresolved conflicts or abandoned generated files |
| **Total** | **100** | |

Students are not graded primarily on achieving the highest accuracy. Important
algorithmic behavior must be implemented by the student, rather than supplied
only through a thin scikit-learn wrapper. Reference-library comparisons remain
useful when clearly identified. Each notebook explains what its code does and
why; the [case-study standard](NOTEBOOK_CASE_STUDY_STANDARD.md) supplies detailed
writing and reproducibility guidance.

## Required algorithms and notebook organization

The professor lists these ten requirements:

1. Linear regression.
2. Logistic regression.
3. At least one neural network.
4. K-nearest neighbors.
5. Classification and regression trees.
6. Random forests.
7. At least one additional ensemble method.
8. PCA.
9. K-means clustering.
10. DBSCAN.

The [root coverage matrix](../README.md#required-algorithm-coverage) maps each
requirement to package code, notebooks and tests. The suggested repository
layout permits different notebook organization and a notebook may compare
several algorithms. Every required algorithm still needs a clear mapping to at
least one notebook, and each notebook must tell a coherent story.

The supplied rubric does not impose a single-dataset restriction. This
individual project's [scope decision](decisions/0001-project-scope.md) uses
multiple educational datasets with shared software and evidence contracts and
one concrete-strength demonstration service. That is the owner's project
choice; no instructor waiver is asserted. Deployment, monitoring, incident and
release evidence are chosen project deliverables, not additional point
categories in the supplied rubric.

## Individual review and submission

The professor explicitly permits a single author to review their own work.
This repository's owner records self-review and contribution evidence; no
additional human peer review is required for that individual arrangement.
[Ownership](TEAM_OWNERSHIP.md) identifies the accountable participant and
assistance.

There is **no oral defense**. The professor says instructions will be provided
to submit the GitHub repository link on the last day of undergraduate finals,
December 15. The [optional self-review guide](DEFENSE_GUIDE.md) is preparation
for inspecting the repository, not a required presentation or evidence that a
presentation occurred.
