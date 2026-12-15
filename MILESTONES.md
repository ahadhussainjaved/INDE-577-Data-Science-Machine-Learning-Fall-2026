# Project milestones and evidence

These milestones track the chosen educational workbench and concrete service.
The [course requirements](docs/COURSE_REQUIREMENTS.md) distinguish the graded
rubric from the project's additional operations and release deliverables.

| Milestone | Evidence |
|---|---|
| Scope, owner and data | Product contract, six dataset source records, ownership and scope ADR |
| Validated ingestion and splits | Checksummed access, constructed test fixtures, stratified/grouped boundaries |
| Own algorithm package | All ten professor requirements; seven public families and evaluated implementation core |
| Supervised investigations | Seven development notebooks with baselines, references, selection and failures |
| Unsupervised investigations | Module 8 Wine PCA, Module 9 Mall K-means and Module 10 Mall DBSCAN |
| Frozen final evaluation | One completed audit at e2d84fb; receipt, diagnostics, report and final notebook |
| Product and promotion | Versioned concrete artifact, strict passed gate, named-input API, browser and HTTP checks |
| Operations | JSON logs, aggregate counters, alerts, corruption rejection and restart-based rollback |
| Verified release | Tagged source/wheel, model/evidence archives, artifact-bound operations and checksum manifest |

The release milestone's actual publication state is reported by the GitHub
release/workflow and [issue #37](https://github.com/ahadhussainjaved/Data-Science-Machine-Learning-Fall-2026/issues/37),
not inferred from a local build. [The release log](docs/RELEASE_PROGRESS.md)
records checkpoints and recovery instructions. A completed final audit is not
repeated during CI or notebook execution.

The professor requires the GitHub repository link and explicitly states that
there is no oral defense. The owner may use the
[optional self-review guide](docs/DEFENSE_GUIDE.md) to inspect the repository.
A presentation is not required; single-author self-review is explicitly
permitted by the course requirements.
