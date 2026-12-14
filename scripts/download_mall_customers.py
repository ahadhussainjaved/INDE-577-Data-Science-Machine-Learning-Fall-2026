"""Download and verify the pinned mall customer CSV without model fitting."""

from __future__ import annotations

from pathlib import Path
from urllib.request import urlopen

from dsm_project.data.mall_customers import SOURCE_URL, verify_mall_checksum

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DESTINATION = PROJECT_ROOT / "data/local/mall_customers/Mall_Customers.csv"


def main() -> None:
    """Download the source file or validate an existing local copy."""
    if DESTINATION.is_file():
        verify_mall_checksum(DESTINATION.read_bytes())
        print("Existing Mall Customers CSV checksum verified.")
        return
    with urlopen(SOURCE_URL, timeout=60) as response:
        contents = response.read()
    verify_mall_checksum(contents)
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_bytes(contents)
    print("Mall Customers CSV downloaded and checksum verified.")
    print("No representation or clustering model was fitted.")


if __name__ == "__main__":
    main()
