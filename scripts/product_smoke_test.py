"""Exercise the owned educational artifact over HTTP without raw-data access."""

from __future__ import annotations

import argparse
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def smoke_test(base_url: str) -> dict[str, object]:
    """Check identity, one plausible query, validation, and live aggregate metrics."""
    base_url = base_url.rstrip("/")

    def get(path: str) -> dict:
        with urlopen(base_url + path, timeout=10) as response:
            return json.load(response)

    health, model = get("/health"), get("/model")
    if not health["ready"] or health["artifact_id"] != model["artifact_id"]:
        raise AssertionError("Health and artifact identity disagree")
    observation = {
        "cement": 350,
        "blast_furnace_slag": 0,
        "fly_ash": 0,
        "water": 175,
        "superplasticizer": 5,
        "coarse_aggregate": 1050,
        "fine_aggregate": 800,
        "age": 28,
    }
    request = Request(
        base_url + "/predict",
        data=json.dumps({"observations": [observation]}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=10) as response:
        prediction = json.load(response)
    if prediction["artifact_id"] != model["artifact_id"] or prediction["unit"] != "MPa":
        raise AssertionError("Prediction identity or units disagree")
    invalid = Request(
        base_url + "/predict",
        data=b'{"observations":[{"cement":-1}]}',
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        urlopen(invalid, timeout=10)
    except HTTPError as error:
        if error.code != 422:
            raise AssertionError("Invalid observations must return 422") from error
    else:
        raise AssertionError("Invalid observation unexpectedly succeeded")
    metrics = get("/metrics")
    if metrics["predictions_total"] < 1 or metrics["status_counts"].get("422", 0) < 1:
        raise AssertionError("Operational counters did not reflect requests")
    return {
        "passed": True,
        "artifact_id": model["artifact_id"],
        "quality_gate": health["quality_gate"],
        "metrics": metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    arguments = parser.parse_args()
    print(json.dumps(smoke_test(arguments.base_url), indent=2, sort_keys=True))
