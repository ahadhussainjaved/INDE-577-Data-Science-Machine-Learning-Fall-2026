# Project assignment guidance

This document adapts the inherited course scaffold to this individual project.
The [course requirements](docs/COURSE_REQUIREMENTS.md) summarize the professor's
supplied 100-point rubric and submission instructions. The concrete service,
monitoring, incident exercise and release process below are additional project
deliverables, rather than separately graded requirements in that rubric.
[Scaffold provenance](docs/COURSE_PACKAGE_PROVENANCE.md) preserves attribution to
Randy Davila's template and its retained license.

## The outcome

Build an educational machine-learning investigation workbench with coherent
case studies across the selected datasets and one traceable concrete-strength
service. The [scope decision](docs/decisions/0001-project-scope.md) records this
project choice. The supplied rubric does not require a single dataset; each
notebook must connect its own question, data, mathematics, implementation,
evaluation and conclusions. All ten required algorithm families must be mapped
to package code and at least one notebook.

The shared project story is learning through tested implementations and
reproducible evidence. Each investigation answers a relevant question, compares
a meaningful baseline, tests a modeling assumption, or reveals structure in its
data. The concrete investigation also connects that evidence to a usable
service and an observable release.

## What you will write

Your work has two connected forms.

### 1. Reusable software

Implement every required course algorithm under
`src/dsm_project/algorithms/student/`. Put reusable ingestion, validation,
feature, evaluation, artifact, service, and monitoring behavior under `src/`
or `scripts/`. Test that behavior under `tests/`.

### 2. Applied case-study notebooks

Write a sequence of self-contained notebooks under `notebooks/`. Each notebook
must use machine learning and data analysis to answer a real scientific,
engineering, social, or operational question. It should read as a technical
case study that a new reader can follow without hearing the lecture that
produced it.

A notebook may use:

- one algorithm in depth to answer the question;
- two or more algorithms whose comparison answers the question; or
- a coherent pipeline, such as representation learning followed by clustering
  or classification.

The applied question—not the algorithm—is the organizing unit. Do not combine
unrelated questions merely to reduce the notebook count, and do not create a
notebook solely to display an algorithm call. If a required method is
scientifically incompatible with one dataset, choose a suitable investigation
on another dataset and explain the choice. Incompatibility with one dataset
does not remove the required algorithm from course coverage.

Follow the [notebook case-study standard](docs/NOTEBOOK_CASE_STUDY_STANDARD.md)
when planning each investigation. Completed reports demonstrate the reasoning
pattern; their questions, data choices, and conclusions should not be copied
with only the dataset name changed.

## The required story in every applied notebook

Every notebook must contain enough explanation, code, and evidence to answer
the following questions in order.

1. **Question and decision.** Who might use the result? What scientific or
   operational question is being asked? What would a useful answer change?
2. **Data contract.** What does one observation represent? Where did the data
   come from? Which information is available at prediction or analysis time?
3. **Exploration with a purpose.** Which summaries and plots test assumptions,
   reveal scale, imbalance, dependence, missingness, or possible leakage?
4. **Mathematical model.** What are the inputs, fitted quantities, objective or
   update rule, outputs, assumptions, and important hyperparameters?
5. **Student implementation.** Which class or function in the project package
   implements the method? What interface and invariants does it promise?
6. **Verification.** Which analytic, hand-computable, property, and trusted-
   library comparisons show that the implementation behaves as intended?
7. **Evaluation design.** Which data are used for fitting, tuning, and final
   evaluation? Why are the metrics and baselines appropriate to the question?
8. **Results and uncertainty.** What did the experiment show, how variable is
   the evidence, and what is the practical—not merely numerical—meaning?
9. **Failure analysis.** Where does the method fail? Examine residuals,
   confusion patterns, subgroups, instability, outliers, cost, or drift risks.
10. **Judgment.** What can be concluded, what cannot, and what should be tried
    or changed next? What is the consequence for this investigation, including
    promotion into the service where applicable?

Each figure must answer a stated question, label variables and units, and be
interpreted in prose. Each displayed metric must have a baseline and context.

## What the notebook must not hide

The notebook orchestrates an experiment and explains its meaning. It must not
be the only place where the estimator, data transformation, metric, API, or
monitoring logic exists. If code is reusable, testable, or needed by the
product, move it into the package and import it.

The notebook must identify student-authored code and trusted-library code
explicitly. Calling a library estimator is useful reference evidence, but it
does not satisfy an implementation requirement.

## Chosen project deliverables

Alongside the graded [course evidence](docs/COURSE_REQUIREMENTS.md), this
project's final repository includes:

- a completed product contract, dataset card, model card, and operations plan;
- documented access and provenance for each dataset and CI-safe test fixtures;
- tested student implementations of all required course algorithms;
- self-contained case-study notebooks that run from clean kernels;
- baselines, retained candidate results, uncertainty, and failure analysis;
- a versioned model artifact and documented promotion decision;
- a tested API and user-facing behavior that serve the declared user;
- structured logs, monitoring evidence, rollback instructions, and an incident
  exercise;
- issues, branches, pull requests, owner self-review, and passing CI that show
  how the individual owner built the project; and
- a tagged final release whose source, configuration, data provenance, and
  model identity can be recovered.

## A useful minimum sequence

The workbench uses the following narrative sequence. Notebook organization may
differ from the professor's example layout, provided every required algorithm
is clearly mapped and each case study remains coherent.

1. Data, question, and baseline.
2. Supervised method case studies that match the available targets.
3. Unsupervised or representation case studies that answer a real structural
   question.
4. Model comparison, selection, and error analysis.
5. Production, monitoring, and release evidence.

Use [`MILESTONES.md`](MILESTONES.md) for timing and
[`PROJECT_CHECKLIST.md`](PROJECT_CHECKLIST.md) for the final audit. The central
standard is coherence: the question, mathematics, implementation, tests,
evidence, product behavior, and claims must agree.

The professor requires submission of the GitHub repository link and explicitly
states that there is no oral defense. The [optional self-review guide](docs/DEFENSE_GUIDE.md)
helps the owner inspect the work; it does not add a presentation requirement.
