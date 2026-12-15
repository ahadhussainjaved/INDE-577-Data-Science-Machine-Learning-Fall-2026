# Project checklist

This audit covers the individual workbench and its chosen concrete service and
release deliverables. The [course requirements](docs/COURSE_REQUIREMENTS.md)
separately record the professor's 100-point rubric, permitted self-review and
repository-link submission. There is no oral defense or required presentation.

## Project scope and ownership

- [x] Use the product identity in the title and description.
- [x] Identify intended users, supported decisions, and prohibited uses.
- [x] Complete the dataset card and product contract.
- [x] Replace the example dataset configuration with project data adapters.
- [x] Define at least one regression, one classification, and one unsupervised
      or representation-learning task when the domain supports them.
- [x] Explain dataset/method incompatibilities while covering every required
      course algorithm in a suitable notebook.
- [x] Define leakage-resistant development and final-evaluation boundaries.
- [x] Record the individual owner's responsibilities, assistance and self-review.

## Required implementation

- [x] Course algorithms are student-authored under
      `src/dsm_project/algorithms/student/` and entered through the registry.
- [x] Each student algorithm is compared against an analytic result, a trusted
      reference implementation, or both; agreement is tested, not assumed.
- [x] Reusable data, feature, experiment, evaluation, and service code is in
      `src/dsm_project/`.
- [x] Every required course algorithm runs through a documented interface.
- [x] Trusted-library references are visibly distinguished from student code
      in source, results, notebooks, and submission documentation.
- [x] Training emits a versioned artifact with configuration and provenance.
- [x] The API validates inputs and reports model identity.
- [x] The user-facing interface answers a defined user need.
- [x] Structured logs and operational metrics support failure diagnosis.

## Required evidence

- [x] Every project notebook tells one coherent, self-contained story about an
      algorithm or justified mixture of algorithms on its identified dataset.
- [x] Every applied notebook supplies domain-specific reasoning, code,
      evidence, and conclusions.
- [x] Student notebooks under `notebooks/` follow the case-study standard and
      call reusable project-package algorithms with documented data loading.
- [x] Each method report includes purposeful exploration, mathematical
      exposition, a baseline or trusted comparison, diagnostics, and limits.
- [x] Unit, property, differential, integration, API, and system tests cover
      relevant risks.
- [x] All eleven applied notebooks restart and run from top to bottom.
- [x] CI passes from a clean clone.
- [x] Model-selection evidence retains losing candidates and baselines.
- [x] Final-test evidence is produced only after selection is frozen.
- [x] Limitations, responsible use, rollback, and incident response are written.
- [x] The final release identifies source, data, configuration, and model versions.

## Algorithm-module audit

All required methods are mapped in the root README and seven public family
packages. Modules 01–10 cover the algorithms and Module 11 is the final report.
New investigations follow the [case-study standard](docs/NOTEBOOK_CASE_STUDY_STANDARD.md).
The duplicate combined Mall notebook,
unused inherited examples and config/
fixture placeholders were removed after dependency checks. Evaluated code and
all 77 frozen source records are unchanged.

The final audit was completed once at `e2d84fb`, after the protocol and settings
were committed. See [final evidence](docs/final_evaluation_report.md),
[product artifact](docs/PRODUCT_MODEL_CARD.md), [browser check](docs/browser_verification.json),
[operations/incident](docs/OPERATIONS.md), [ownership](docs/TEAM_OWNERSHIP.md),
[layout](docs/REPOSITORY_LAYOUT.md) and [release verification](docs/RELEASE.md).
Exact mirror licensing/sampling limits remain disclosed rather than invented;
raw data and clinical artifacts are excluded from named release assets.

The final candidate's seven assets passed independent source/data/config/model
identity, installed-wheel and exact-artifact operations verification. Both
clean-clone quality (789 tests, three known warnings) and container API checks
passed on `8516496`; the final documentation commit is checked again before merge.
The published release/workflow and
[tracking issue](https://github.com/ahadhussainjaved/Data-Science-Machine-Learning-Fall-2026/issues/37)
record actual publication status. No human oral presentation is claimed.

The subsequent documentation audit completed the scaffold provenance record,
documented direct installation of the published bundle and isolated wheel,
listed all thirteen registry entries and confirmed the eleven-report
catalogue. Current full local verification passed 782 tests, Ruff and both
package builds. The release-consumer check served the published artifact
without raw data or fitting. See the [audit checkpoints](docs/RELEASE_PROGRESS.md).
