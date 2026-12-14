"""Bounded educational concrete prediction API with aggregate operational metrics."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from dsm_project.artifacts.product import load_product_bundle
from dsm_project.product import (
    FEATURE_NAMES,
    PRODUCT_NAME,
    PRODUCT_VERSION,
    has_passed_quality_gate,
)

MAX_BODY_BYTES = 128 * 1024
LOGGER = logging.getLogger()


class ConcreteObservation(BaseModel):
    """Eight named finite physical measurements, in kg/m³ and curing days."""

    model_config = ConfigDict(extra="forbid", strict=True)
    cement: float = Field(gt=0, allow_inf_nan=False)
    blast_furnace_slag: float = Field(ge=0, allow_inf_nan=False)
    fly_ash: float = Field(ge=0, allow_inf_nan=False)
    water: float = Field(gt=0, allow_inf_nan=False)
    superplasticizer: float = Field(ge=0, allow_inf_nan=False)
    coarse_aggregate: float = Field(ge=0, allow_inf_nan=False)
    fine_aggregate: float = Field(ge=0, allow_inf_nan=False)
    age: float = Field(ge=1, le=365, allow_inf_nan=False)

    @field_validator("*", mode="before")
    @classmethod
    def finite_number(cls, value: Any) -> Any:
        """Accept JSON numbers while rejecting coercion and nonfinite values."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Use a finite JSON number, without quotes")
        try:
            finite = math.isfinite(value)
        except OverflowError as error:
            raise ValueError("Use a finite JSON number") from error
        if not finite:
            raise ValueError("Use a finite JSON number")
        return value


class ProductPredictionRequest(BaseModel):
    """A small batch of complete concrete observations."""

    model_config = ConfigDict(extra="forbid", strict=True)
    observations: list[ConcreteObservation] = Field(min_length=1, max_length=100)


class ProductMetrics:
    """Thread-safe process-lifetime counters and cumulative duration buckets."""

    boundaries = (5, 25, 100, 500, 2000)

    def __init__(self) -> None:
        self._lock = Lock()
        self._requests = self._predictions = self._observations = self._errors = 0
        self._statuses: dict[str, int] = {}
        self._latency_count = 0
        self._latency_sum = 0.0
        self._buckets = dict.fromkeys(
            [str(value) for value in self.boundaries] + ["+Inf"], 0
        )

    def record(self, status: int, duration_ms: float, predicted_rows: int) -> None:
        """Add one completed HTTP request without storing request contents."""
        with self._lock:
            self._requests += 1
            self._errors += int(status >= 400)
            key = str(status)
            self._statuses[key] = self._statuses.get(key, 0) + 1
            self._latency_count += 1
            self._latency_sum += duration_ms
            for boundary in self.boundaries:
                self._buckets[str(boundary)] += int(duration_ms <= boundary)
            self._buckets["+Inf"] += 1
            if predicted_rows:
                self._predictions += 1
                self._observations += predicted_rows

    def snapshot(self) -> dict[str, Any]:
        """Return detached aggregate counters; no raw records are retained."""
        with self._lock:
            return {
                "requests_total": self._requests,
                "predictions_total": self._predictions,
                "observations_total": self._observations,
                "errors_total": self._errors,
                "status_counts": dict(self._statuses),
                "latency_ms": {
                    "count": self._latency_count,
                    "sum": self._latency_sum,
                    "buckets": dict(self._buckets),
                },
            }


class BoundedRequestMiddleware:
    """Read at most 128 KiB of prediction JSON and record request outcomes."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        metrics: ProductMetrics,
        artifact_id: str,
    ) -> None:
        self.app, self.metrics, self.artifact_id = app, metrics, artifact_id

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = perf_counter()
        request_id = str(uuid4())
        state = scope.setdefault("state", {})
        state.update(request_id=request_id, row_count=0, error_type=None)
        status = 500

        async def capture(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message.setdefault("headers", []).append(
                    (b"x-request-id", request_id.encode("ascii"))
                )
            await send(message)

        try:
            if scope["method"] == "POST" and scope["path"] == "/predict":
                chunks: list[bytes] = []
                size = 0
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        status = 499
                        state["error_type"] = "ClientDisconnect"
                        return
                    chunk = message.get("body", b"")
                    size += len(chunk)
                    if size > MAX_BODY_BYTES:
                        state["error_type"] = "RequestTooLarge"
                        response = JSONResponse(
                            {
                                "detail": "Prediction JSON must be at most 128 KiB",
                                "request_id": request_id,
                            },
                            status_code=413,
                        )
                        await response(scope, receive, capture)
                        return
                    chunks.append(chunk)
                    if not message.get("more_body", False):
                        break
                body = b"".join(chunks)
                consumed = False

                async def bounded_receive() -> Message:
                    nonlocal consumed
                    if not consumed:
                        consumed = True
                        return {
                            "type": "http.request",
                            "body": body,
                            "more_body": False,
                        }
                    return await receive()

                await self.app(scope, bounded_receive, capture)
            else:
                await self.app(scope, receive, capture)
        finally:
            duration_ms = (perf_counter() - started) * 1000
            predicted_rows = (
                state["row_count"]
                if status == 200 and scope["path"] == "/predict"
                else 0
            )
            self.metrics.record(status, duration_ms, predicted_rows)
            LOGGER.info(
                "product request completed",
                extra={
                    "event": "prediction" if scope["path"] == "/predict" else "request",
                    "request_id": request_id,
                    "artifact_id": self.artifact_id,
                    "row_count": state["row_count"],
                    "duration_ms": round(duration_ms, 3),
                    "status": status,
                    "error_type": state["error_type"],
                },
            )


def create_product_app(
    artifact_directory: str | Path,
    *,
    allow_unpromoted: bool = False,
) -> FastAPI:
    """Create the educational API from a verified trusted artifact.

    Parameters
    ----------
    artifact_directory
        Local or release-produced artifact; never an untrusted upload.
    allow_unpromoted
        Explicit local test/development preview; normal service startup requires
        a passed independent final quality gate.

    Returns
    -------
    fastapi.FastAPI
        Browser form, health/identity, predictions, and aggregate metrics.
    """
    bundle = load_product_bundle(artifact_directory)
    metadata = bundle.metadata
    promoted = has_passed_quality_gate(metadata)
    if not promoted and not allow_unpromoted:
        raise ValueError(
            "Product serving requires a passed independent final quality gate"
        )
    artifact_id = str(metadata["artifact_id"])
    app = FastAPI(title=PRODUCT_NAME, version=PRODUCT_VERSION)
    app.state.bundle = bundle
    app.state.metrics = ProductMetrics()
    app.add_middleware(
        BoundedRequestMiddleware,
        metrics=app.state.metrics,
        artifact_id=artifact_id,
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error(
        request: Request, error: RequestValidationError
    ) -> JSONResponse:
        request.state.error_type = "RequestValidationError"
        details = [
            {
                "location": list(item["loc"]),
                "message": item["msg"],
                "type": item["type"],
            }
            for item in error.errors()
        ]
        return JSONResponse(
            {"detail": details, "request_id": request.state.request_id},
            status_code=422,
        )

    @app.get("/", response_class=HTMLResponse)
    def client_page() -> str:
        return (Path(__file__).parent / "static" / "product.html").read_text(
            encoding="utf-8"
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "ready": promoted,
            "preview_mode": bool(allow_unpromoted),
            "artifact_id": artifact_id,
            "product_name": PRODUCT_NAME,
            "source_version": metadata["source_version"],
            "quality_gate": metadata["quality_gate"],
        }

    @app.get("/model")
    def model_metadata() -> dict[str, Any]:
        return dict(metadata)

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        return {"artifact_id": artifact_id, **app.state.metrics.snapshot()}

    @app.post("/predict")
    def predict(payload: ProductPredictionRequest, request: Request) -> JSONResponse:
        request.state.row_count = len(payload.observations)
        try:
            frame = pd.DataFrame(
                [item.model_dump() for item in payload.observations],
                columns=list(FEATURE_NAMES),
            )
            values = np.asarray(bundle.estimator.predict(frame), dtype=float)
            if values.shape != (len(frame),) or not np.isfinite(values).all():
                raise ValueError("Invalid model output")
        except Exception as error:
            request.state.error_type = type(error).__name__
            return JSONResponse(
                {
                    "detail": (
                        "Prediction failed. Contact the workbench maintainer "
                        "with this request ID."
                    ),
                    "request_id": request.state.request_id,
                    "artifact_id": artifact_id,
                },
                status_code=500,
            )
        return JSONResponse(
            {
                "request_id": request.state.request_id,
                "artifact_id": artifact_id,
                "source_version": metadata["source_version"],
                "unit": "MPa",
                "predictions": values.tolist(),
            }
        )

    return app
