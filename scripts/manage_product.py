"""Activate, inspect or roll back a trusted local product artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dsm_project.monitoring.operations import promote_artifact, resolve_active_artifact


def main() -> None:
    """Manage the validated startup pointer without deleting old artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("activate", "rollback", "inspect"))
    parser.add_argument(
        "--pointer", type=Path, default=Path("artifacts/active_product.json")
    )
    parser.add_argument("--artifact", type=Path)
    args = parser.parse_args()
    if args.action == "inspect":
        print(resolve_active_artifact(args.pointer))
        return
    if args.artifact is None:
        parser.error("--artifact is required for activate and rollback")
    receipt = promote_artifact(args.pointer, args.artifact, action=args.action)
    print(json.dumps(receipt, indent=2))
    print("Restart the local service to load this validated artifact.")


if __name__ == "__main__":
    main()
