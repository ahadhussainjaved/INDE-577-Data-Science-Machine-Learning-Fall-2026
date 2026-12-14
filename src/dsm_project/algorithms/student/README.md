# Evaluated NumPy implementation core

This package contains our completed algorithm definitions, organized by
coherent family. The public packages `dsm_project.linear_models`,
`neural_networks`, `neighbors`, `trees`, `ensembles`, `decomposition`, and
`clustering` re-export these exact classes. The
[layout record](../../../../docs/REPOSITORY_LAYOUT.md) maps the interfaces.

These original module paths remain necessary for the frozen final evaluation,
existing notebooks and registry imports, and serialized estimator compatibility.
The layout cleanup does not copy, move, or redefine the evaluated classes.

Do not paste a complete implementation into a notebook and do not satisfy this
boundary with a thin wrapper around scikit-learn. Trusted libraries belong in
the reference and differential-comparison path.

Every public estimator must document its mathematics and fitted attributes,
validate inputs, reject use before fitting, control randomness, and have tests.
Register it in `../registry.py` only after its minimum contract passes.
