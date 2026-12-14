"""Download the diabetes CSV and verify its exact file identity."""

from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.request import urlopen

SOURCE_URL = (
    "https://raw.githubusercontent.com/"
    "kashifliaqat/Data_Science_and_Machine-Learning/"
    "9c4eb19f33316454b3fedc350a14c2e92bd9073c/"
    "Supervised_Learning/6_k_Nearest_Neighbors/dataset/diabetes.csv"
)

EXPECTED_SHA256 = (
    "b78029447fae2743b3218bb2b76ef0d0"
    "4afe8d7e55ce2faf4d1ec82d8f8ae8ac"
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DESTINATION = PROJECT_ROOT / "data" / "local" / "diabetes" / "diabetes.csv"


def verify_checksum(contents: bytes) -> None:
    """Reject files that differ from the verified CSV."""
    actual = hashlib.sha256(contents).hexdigest()
    if actual != EXPECTED_SHA256:
        raise ValueError(
            f"Diabetes checksum mismatch: expected {EXPECTED_SHA256}, "
            f"received {actual}"
        )


def main() -> None:
    """Download the pinned CSV or verify an existing local copy."""
    if DESTINATION.is_file():
        verify_checksum(DESTINATION.read_bytes())
        print("Existing diabetes CSV checksum verified.")
        return

    print("Downloading diabetes CSV...", flush=True)
    with urlopen(SOURCE_URL, timeout=60) as response:
        contents = response.read()

    verify_checksum(contents)
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_bytes(contents)

    print("Diabetes CSV downloaded and checksum verified.")
    print("No preprocessing or model fitting was performed.")


if __name__ == "__main__":
    main()