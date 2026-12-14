# Versioned release assets

Version 1.0.0 publishes the educational Machine Learning Investigation Workbench and aggregate project evidence. Its concrete model passed the predeclared independent final gate. Clinical models, individual clinical predictions, raw customer/diabetes CSVs, raw images, and private final-run files are excluded.

The published v1.0.0 evidence is an immutable historical snapshot with twelve applied notebooks plus the guided template. The current main catalogue has eleven applied notebooks and no guided template: Wine PCA is numbered 08, and the redundant combined Mall notebook has been removed while the standalone K-means and DBSCAN studies remain. Verify historical v1.0.0 assets from a checkout of the v1.0.0 tag, whose verifier retains that snapshot's exact allowlist. This navigation cleanup does not rebuild, replace, or republish any release asset or model.

## Download, verify, and serve the published bundle

Use Git and uv from PowerShell. Start with a new trusted checkout of
the published tag so its verifier uses the historical asset allowlist:

```powershell
git clone --branch v1.0.0 --single-branch https://github.com/ahadhussainjaved/Data-Science-Machine-Learning-Fall-2026.git workbench-v1.0.0
if ($LASTEXITCODE -ne 0) { throw "Tagged clone failed" }
Set-Location -LiteralPath workbench-v1.0.0 -ErrorAction Stop
uv sync --locked
if ($LASTEXITCODE -ne 0) { throw "Locked environment setup failed" }
$releaseDirectory = "artifacts/release-v1.0.0"
New-Item -ItemType Directory -Path $releaseDirectory -ErrorAction Stop | Out-Null
$releaseBaseUrl = "https://github.com/ahadhussainjaved/Data-Science-Machine-Learning-Fall-2026/releases/download/v1.0.0"
$releaseAssets = @(
    "dsm_final_project-1.0.0-py3-none-any.whl",
    "dsm_final_project-1.0.0.tar.gz",
    "concrete-strength-1.0.0.zip",
    "evaluation-evidence-1.0.0.zip",
    "operations-evidence-1.0.0.json",
    "RELEASE_MANIFEST.json",
    "SHA256SUMS"
)
foreach ($releaseAsset in $releaseAssets) {
    Invoke-WebRequest -Uri "$releaseBaseUrl/$releaseAsset" -OutFile (Join-Path $releaseDirectory $releaseAsset) -UseBasicParsing -ErrorAction Stop
}
uv run python scripts/build_release.py --output artifacts/release-v1.0.0 --verify-only --require-tag
if ($LASTEXITCODE -ne 0) { throw "Release verification failed" }
```

The download contains all seven named assets listed below. Use a fresh download
directory and stop if a command fails. The verifier checks `SHA256SUMS`, archive
allowlists, the manifest, saved aggregate evidence, source identities, the
promotion gate, and artifact-bound operations before trusted model loading.
It does not fit a model or open raw or held-out data. No `train-product` or
`download_concrete.py` step is needed for this consumer path.

After verification succeeds, copy only the bundle's two expected files into a
new artifact directory. The following PowerShell block checks the exact member
names and writes fixed filenames; it does not perform general ZIP extraction:

```powershell
@'
from pathlib import Path
from zipfile import ZipFile

archive = Path("artifacts/release-v1.0.0/concrete-strength-1.0.0.zip")
destination = Path("artifacts/concrete-strength-v1.0.0")
with ZipFile(archive) as bundle:
    names = bundle.namelist()
    if len(names) != 2 or set(names) != {"manifest.json", "model.joblib"}:
        raise ValueError("Unexpected concrete bundle members")
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("manifest.json", "model.joblib"):
        with (destination / name).open("xb") as output:
            output.write(bundle.read(name))
print(destination)
'@ | uv run python -
if ($LASTEXITCODE -ne 0) { throw "Bundle extraction failed" }
uv run dsm-project serve-product --artifact artifacts/concrete-strength-v1.0.0
```

Open `http://127.0.0.1:8000` and stop the server with Ctrl+C. The loaded artifact
comes from the verified release bundle; requests do not retrain it. Use a new
destination name if retaining an earlier extraction.

### Optional isolated wheel runtime

To serve the verified wheel instead of the tagged checkout's editable package,
create a separate ignored environment with the tag's locked runtime
dependencies. Run this from the same tagged checkout after stopping the server:

```powershell
uv export --locked --no-dev --no-emit-project --no-hashes --output-file artifacts/release-runtime-v1.0.0-requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Locked dependency export failed" }
uv venv --python 3.12.14 artifacts/release-runtime-v1.0.0
if ($LASTEXITCODE -ne 0) { throw "Wheel environment creation failed" }
uv pip sync --python artifacts/release-runtime-v1.0.0/Scripts/python.exe artifacts/release-runtime-v1.0.0-requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Runtime dependency installation failed" }
uv pip install --python artifacts/release-runtime-v1.0.0/Scripts/python.exe --no-deps artifacts/release-v1.0.0/dsm_final_project-1.0.0-py3-none-any.whl
if ($LASTEXITCODE -ne 0) { throw "Verified wheel installation failed" }
& .\artifacts\release-runtime-v1.0.0\Scripts\dsm-project.exe serve-product --artifact artifacts/concrete-strength-v1.0.0
```

The last command runs the wheel environment's entry point directly, without
`uv run` selecting the editable project. On Linux or macOS, use `bin/python`
and `bin/dsm-project` instead of the Windows `Scripts` paths. This path uses the
same extracted artifact and requires no dataset download or model fit.

## Rebuild release assets from source

For a source-build reproduction, prepare the trusted tagged checkout's locked
environment and verified concrete data, then run:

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
