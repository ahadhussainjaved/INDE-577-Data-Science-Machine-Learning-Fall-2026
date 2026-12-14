# Evaluated algorithm definitions and registry

This package retains the evaluated class definitions and explicit registry.
Public family imports live one level above it: `dsm_project.linear_models`,
`neural_networks`, `neighbors`, `trees`, `ensembles`, `decomposition`, and
`clustering`. See the [layout record](../../../docs/REPOSITORY_LAYOUT.md).

The public exports are identical class objects. Definitions under `student/`
and `linear.py` retain their original paths so frozen evaluation evidence and
serialized models remain recoverable. They are active implementation and
compatibility code, not unused scaffold.

The scikit-learn estimators under `experiments/` are trusted references. Use
them for differential tests and empirical comparisons; do not relabel them as
student implementations.

Every future estimator needs:

- a mathematical specification;
- typed, documented public behavior;
- ordinary, boundary, and invalid-input tests;
- analytically checkable cases;
- a trusted differential comparison when one exists;
- reproducible randomness;
- numerical and computational limitations; and
- a worked example using the project data boundary.
