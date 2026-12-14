# Versioned release assets

Version 1.0.0 publishes the educational Machine Learning Investigation Workbench and aggregate project evidence. Its concrete model passed the predeclared independent final gate. Clinical models, individual clinical predictions, raw customer/diabetes CSVs, raw images, and private final-run files are excluded.

The published v1.0.0 evidence is an immutable historical snapshot with twelve applied notebooks plus the guided template. The current main catalogue has eleven applied notebooks and no guided template: Wine PCA is numbered 08, and the redundant combined Mall notebook has been removed while the standalone K-means and DBSCAN studies remain. Verify historical v1.0.0 assets from a checkout of the v1.0.0 tag, whose verifier retains that snapshot's exact allowlist. This navigation cleanup does not rebuild, replace, or republish any release asset or model.

From the trusted tagged checkout, prepare the locked environment and verified concrete data, then run:

```console
uv sync --locked
uv run python scripts/download_concrete.py
uv run python scripts/build_release.py --output dist --require-tag
uv run python scripts/build_release.py --output dist --verify-only --require-tag
```

The builder calls `uv build`, verifies the saved final receipt and its adjacent aggregate reports, checks every receipt-recorded source path against its frozen Git commit, and trains the complete concrete pipeline on the same 850 development rows. The full workbook is loaded and validated to reconstruct the grouped split. Held-out rows are never selected for fitting, preprocessing, profiling, prediction, or scoring by the builder. Windows checkout line endings are normalized when comparing evaluated source. Export-only public family packages added after evaluation preserve the original implementation objects and do not change the recorded mathematics.

The explicit public assets are:

- `dsm_final_project-1.0.0-py3-none-any.whl` and `dsm_final_project-1.0.0.tar.gz`.
- `concrete-strength-1.0.0.zip`, containing only `model.joblib` and `manifest.json`.
- `evaluation-evidence-1.0.0.zip`, containing the allowlisted cards, protocol, aggregate development/final reports/chart/checksums, attribution, defense/milestone/ownership guidance, local browser/incident records, twelve applied notebooks plus the guided template, and supporting configuration/lockfile/scripts/workflows. Stored notebook outputs are removed in the archive. Row-level prediction tables and run metadata containing individual assignments are excluded.
- `operations-evidence-1.0.0.json`, recording a local API/alert/corruption/rollback exercise against the exact uploaded artifact identity. This is local test evidence, not deployed uptime or a service-level guarantee.
- `RELEASE_MANIFEST.json` and `SHA256SUMS`, binding package/model identity, source commits, source/data/configuration/receipt identities, installed-wheel checks, and every public asset's checksum.

The wheel is installed into a fresh environment and checked with shared dependency binaries without processing the development environment's editable import hooks. The probe imports all seven public algorithm families, checks identity with the original implementation classes, loads the approved artifact, and exercises the browser page and prediction endpoint using one constructed mixture.

`--verify-only` verifies asset checksums, archive allowlists, aggregate evidence, source provenance, receipt/model identity, and operations evidence. Non-executable checks precede trusted joblib loading. Checksums detect corruption; they do not authenticate a publisher. Obtain both release assets and the source checkout through a trusted channel. Joblib can execute code, including when its checksum matches.

Staging uses newly generated directories under `artifacts/release-staging/`; previous runs are retained and release model/evidence assets are never silently overwritten. Use a fresh output directory for a new local rehearsal. The manifest records `source_tree_dirty` for local work, and `--require-tag` requires an exact version tag and clean committed checkout. The tag workflow runs the full checks and uploads only the seven named assets, with `gh release create --verify-tag`. Creating a local rehearsal does not create a tag or publish a release.
