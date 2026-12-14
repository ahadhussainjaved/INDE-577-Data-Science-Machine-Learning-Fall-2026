"""Run the explicitly authorized, previously committed final evaluation once."""

from __future__ import annotations

import argparse
import json

from dsm_project.experiments.final_evaluation import ROOT, run_final_evaluation


def main() -> None:
    """Require an operator decision and preserve the immutable run receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-commit", required=True)
    parser.add_argument("--authorize-final-test", action="store_true")
    parser.add_argument("--output", default=str(ROOT / "artifacts/final-evaluation-v1"))
    parser.add_argument("--artifact-test-evidence")
    args = parser.parse_args()
    receipt = run_final_evaluation(
        root=ROOT,
        output=args.output,
        protocol_commit=args.protocol_commit,
        authorized=args.authorize_final_test,
        artifact_test_evidence=args.artifact_test_evidence,
    )
    print(
        json.dumps(
            {"status": receipt["status"], "quality_gate": receipt["quality_gate"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
