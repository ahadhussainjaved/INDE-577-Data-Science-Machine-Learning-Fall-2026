# Project milestones and evidence

| Milestone | Evidence |
|---|---|
| Scope, owner and data | Product contract, six dataset source records, ownership and scope ADR |
| Validated ingestion and splits | Checksummed access, constructed test fixtures, stratified/grouped boundaries |
| Own algorithm package | All ten professor requirements; seven public families and evaluated implementation core |
| Supervised investigations | Seven development notebooks with baselines, references, selection and failures |
| Unsupervised investigations | Wine PCA, Mall comparison, standalone K-means Module 9 and DBSCAN Module 10 |
| Frozen final evaluation | One completed audit at e2d84fb; receipt, diagnostics, report and final notebook |
| Product and promotion | Versioned concrete artifact, strict passed gate, named-input API, browser and HTTP checks |
| Operations | JSON logs, aggregate counters, alerts, corruption rejection and restart-based rollback |
| Verified release | Tagged source/wheel, model/evidence archives, artifact-bound operations and checksum manifest |

The release milestone's actual publication state is reported by the GitHub
release/workflow and [issue #37](https://github.com/ahadhussainjaved/Data-Science-Machine-Learning-Fall-2026/issues/37),
not inferred from a local build. [The release log](docs/RELEASE_PROGRESS.md)
records checkpoints and recovery instructions. A completed final audit is not
repeated during CI or notebook execution.

The owner can use [the defense guide](docs/DEFENSE_GUIDE.md) for the course
presentation. It is preparation material, not a claim that an oral defense or
external human review has already occurred.
