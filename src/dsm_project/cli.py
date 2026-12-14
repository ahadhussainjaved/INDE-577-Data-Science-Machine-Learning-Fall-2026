"""Command-line interface for reproducible project operations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import uvicorn

from dsm_project.artifacts import save_bundle
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.experiments import (
    fit_supervised_candidate,
    run_clustering_example,
    run_pca_example,
)
from dsm_project.monitoring import configure_logging
from dsm_project.service import create_app


def verify(config_path: str) -> dict[str, object]:
    """Exercise data, supervised, and unsupervised paths without deployment."""

    config = load_config(config_path)
    dataset = load_project_dataset(config)
    regression = fit_supervised_candidate(
        dataset,
        config,
        task_name="regression",
        model_name="linear_regression",
    )
    classification = fit_supervised_candidate(
        dataset,
        config,
        task_name="classification",
        model_name="logistic_regression",
    )
    clustering = run_clustering_example(dataset, config)
    representation = run_pca_example(dataset)
    return {
        "dataset": dataset.provenance.name,
        "rows": len(dataset.observations),
        "regression_rmse": regression.metric_value,
        "classification_balanced_accuracy": classification.metric_value,
        "clustering_silhouette": clustering.silhouette,
        "pca_retained_variance": float(representation.explained_variance_ratio.sum()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dsm-project")
    parser.add_argument("--config", default=None)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="verify the complete reference path")
    train = commands.add_parser("train-example", help="write an example model bundle")
    train.add_argument("--model", default="logistic_regression")
    train.add_argument("--output", default="artifacts/example-classifier")
    serve = commands.add_parser("serve", help="serve an approved model bundle")
    serve.add_argument("--artifact", default="artifacts/example-classifier")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    product_train = commands.add_parser(
        "train-product",
        help="train the fixed educational concrete artifact",
    )
    product_train.add_argument("--output", default="artifacts/concrete-strength")
    product_train.add_argument("--final-report", default=None)
    product_serve = commands.add_parser(
        "serve-product",
        help="serve the educational investigation workbench",
    )
    artifact_source = product_serve.add_mutually_exclusive_group()
    artifact_source.add_argument("--artifact", default=None)
    artifact_source.add_argument("--active-pointer", default=None)
    product_serve.add_argument("--host", default="127.0.0.1")
    product_serve.add_argument("--port", type=int, default=8000)
    return parser


def main() -> None:
    """Execute one explicit project operation."""

    arguments = build_parser().parse_args()
    configure_logging()
    if arguments.command == "verify":
        print(
            json.dumps(
                verify(arguments.config or "configs/example.toml"),
                indent=2,
                sort_keys=True,
            )
        )
        return
    if arguments.command == "train-example":
        config = load_config(arguments.config or "configs/example.toml")
        dataset = load_project_dataset(config)
        result = fit_supervised_candidate(
            dataset,
            config,
            task_name="classification",
            model_name=arguments.model,
        )
        output = save_bundle(result, dataset, config, Path(arguments.output))
        print(f"Saved model bundle: {output}")
        return
    if arguments.command == "train-product":
        from dsm_project.product import train_product_bundle

        output = train_product_bundle(
            arguments.config or "configs/product.toml",
            arguments.output,
            final_report=arguments.final_report,
        )
        print(f"Saved educational product bundle: {output}")
        return
    if arguments.command == "serve-product":
        from dsm_project.service.product import create_product_app

        artifact = arguments.artifact or "artifacts/concrete-strength"
        if arguments.active_pointer is not None:
            from dsm_project.monitoring.operations import resolve_active_artifact

            artifact = resolve_active_artifact(arguments.active_pointer)
        app = create_product_app(artifact)
        uvicorn.run(app, host=arguments.host, port=arguments.port)
        return
    app = create_app(arguments.artifact)
    uvicorn.run(app, host=arguments.host, port=arguments.port)


if __name__ == "__main__":
    main()
