# Workbench operations and incident response

## Service and deployment boundary

The Machine Learning Investigation Workbench serves our approved concrete
forest as a local educational demonstration. It does not provide structural
certification, clinical decisions or a publicly authenticated service. The
default host is `127.0.0.1`; Compose also binds the published port to loopback.
Container operation uses a read-only filesystem with a writable temporary
directory. The Python patch and dependencies are pinned. Use the release's
source, locked environment and artifact together; cross-version joblib loading
is not a supported migration strategy.

Only an integrity-valid artifact with every frozen concrete quality condition
passed can be activated or served normally. Explicit development previews are
unready and cannot be promoted. SHA-256 detects corruption; it is not a digital
signature. Load model files only from the trusted local build or our verified
release, never an uploaded or unknown pickle/joblib file.

## Local startup

From the tagged source checkout:

```powershell
uv sync --locked
uv run python scripts/download_concrete.py
uv run dsm-project train-product --output artifacts/concrete-strength --final-report docs/final_evaluation_receipt.json
uv run python scripts/manage_product.py activate --artifact artifacts/concrete-strength
uv run dsm-project serve-product --active-pointer artifacts/active_product.json
```

The reproduction trains on the frozen 850 development observations only. It
reads the completed aggregate final receipt and never rescores final data.
Training requires a new or empty output directory. To use an existing trusted
bundle, skip training and activate that directory directly; use a fresh
directory when creating another artifact.
`/` is the browser form, `/health` reports readiness and artifact identity,
`/model` exposes provenance/feature units, `/predict` accepts 1–100 named
observations, and `/metrics` exposes aggregate operational counters.

Open `http://127.0.0.1:8000` and use the labeled form. A prediction includes MPa,
request ID, artifact ID and source version. Invalid, nonfinite, unknown or
physically disallowed measurements receive bounded validation errors. JSON
requests are limited to 128 KiB. The canonical Docker command is
`docker compose up --build`; see [release verification](RELEASE.md) before
using a downloaded artifact.

## Objectives and observed evidence

These objectives apply to a single local demonstration process, not a claimed
production availability SLA or benchmark across machines.

| Contract | Objective and evidence |
|---|---|
| Readiness | Healthy only after manifest/model integrity and full promotion gate pass; health and predictions identify the same loaded artifact |
| Input/output | Exact eight-feature schema, finite numerical values, bounded body/batch and finite one-result-per-row output |
| Latency | Demonstration p95 histogram upper bound at most 500 ms after 20 requests; startup/training measured separately |
| Errors | Any 5xx is critical; cumulative 4xx fraction at least 10% after 20 requests is a warning |
| Reproducibility | Fixed data/config/source identity and versioned trained pipeline; no refitting on live requests |
| Privacy | No raw observations, targets, invalid input values, exception text or secret marker in request logs |

The [local incident receipt](operations_incident.json) recorded 20 successful
predictions and one health request with no errors. Its conservative p95 bucket
upper bound was 5 ms. This measurement excludes training and does not establish
an internet-facing latency guarantee. Release packaging repeats the exercise
against the exact uploaded bundle and ships `operations-evidence-1.0.0.json`;
its artifact ID is the authoritative match for that platform's release bundle.

## Logs, counters and signals

JSON logs whitelist timestamp, level, logger, event/message, request ID,
artifact/source identity, row count, duration, status and error type. The client
receives a generic failure and request ID; exception text and raw inputs stay
out of logs. Operators correlate request and artifact IDs, not medical or
customer records. Keep logs local with the exercise/release evidence; use
access-controlled storage if extending this demonstration.

Metrics count requests, successful prediction batches, observations, errors,
status codes and cumulative latency buckets (5, 25, 100, 500, 2000 ms, infinity).
Counters reset on process restart. These demonstration alerts use cumulative
process counters, not a rolling production window. No external messages or
automatic retraining are triggered.

| Signal | First check and response | Owner |
|---|---|---|
| Artifact unavailable | Startup integrity/gate failure; inspect pinned manifest digest and trusted source, retain the current pointer, restore a known-good artifact | Repository maintainer |
| Any 5xx | Find the JSON request ID, artifact ID and error type; distinguish invalid model output from runtime failure, then restart/roll back only a validated bundle | Repository maintainer |
| 4xx fraction ≥10%, traffic ≥20 | Check schema/units and client version using status counts; do not log/replay user payloads; correct client schema rather than retrain | Repository maintainer |
| p95 bucket upper bound >500 ms, traffic ≥20 | Inspect batch size, CPU/memory pressure and request concurrency; compare the same artifact and workload before changing capacity | Repository maintainer |
| Standardized batch-mean shift >3 | Compare aggregate means with development-only profiles; investigate source/units and collect external evidence; this is not a statistical or fairness test | Repository maintainer |

The drift helper retains only aggregate shifts. Zero-variance training features
use an epsilon denominator so material change is flagged. A signal does not
prove quality deterioration, and no final-test reuse is justified by an alert.

## Activation and rollback

Keep the known-good artifact directory unchanged while validating a candidate.
Activation pins the manifest SHA and artifact ID in `artifacts/active_product.json`
using an atomic file replacement only after full validation. A corrupt or
unapproved candidate cannot replace the existing pointer. The running process
keeps its in-memory model; activation takes effect only after restart.

To roll back to a retained trusted directory:

```powershell
uv run python scripts/manage_product.py rollback --artifact artifacts/retained-known-good
uv run dsm-project serve-product --active-pointer artifacts/active_product.json
```

Stop the earlier service with Ctrl+C before restarting on the same port. Verify
`/health`, run `uv run python scripts/product_smoke_test.py`, and confirm the
expected artifact ID, a successful prediction, a rejected invalid request and
updated counters. Never delete the old artifact to make a failed candidate fit.
This initial release's exercise reactivates a retained known-good build; it
does not claim that an earlier published concrete release existed.

## Exercised incident

The controlled local exercise completed successfully in 1.616 seconds using
artifact `sha256:917c3ec2cf81adb3cb9a30211c5e17886da1fb8a61bccad43fa0f5ba13f2358a`.
Its timestamped [receipt](operations_incident.json) preserves six observed
events, counters, privacy-safe logs and competing hypotheses:

1. Twenty valid predictions and health succeeded.
2. Four deliberately invalid requests received 422; the 4xx fraction reached
   0.16 and triggered the declared warning.
3. A controlled in-memory inference fault returned a generic 500 and triggered
   the critical error signal without exposing the injected private marker.
4. Appended bytes corrupted a copied candidate's model. Integrity validation
   rejected it and the active pointer remained byte-for-byte unchanged.
5. Explicit rollback and a fresh service instance restored health and prediction
   with the known-good artifact ID.
6. A synthetic aggregate input shift of five development standard deviations
   triggered the descriptive drift warning.

Only candidate bytes changed for the integrity failure; input/preprocessing
changes were not needed to explain it. The known-good artifact's successful
recovery rejected the competing hypothesis that every available build failed.
This is real local API/activation evidence, not a claim about a live outage.

Reproduce without touching final data:

```powershell
uv run python scripts/run_operations_exercise.py --artifact artifacts/concrete-strength --output artifacts/operations-new
```

Each output directory is new and preserves failed attempts. Follow-up controls
include strict shared gate tests, corruption-before-deserialization tests,
pointer-preservation tests, locked releases and HTTP/container smoke checks.
The accountable maintainer is [@ahadhussainjaved](https://github.com/ahadhussainjaved).
