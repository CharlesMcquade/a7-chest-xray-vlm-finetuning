#!/usr/bin/env python3
"""Log aggregate-only evaluation records to the assignment W&B project."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import wandb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--entity", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--job-type", required=True)
    parser.add_argument("--notes", required=True)
    parser.add_argument(
        "--source-json",
        action="append",
        default=[],
        help="Repeated PREFIX=/path/to/aggregate.json value",
    )
    parser.add_argument(
        "--artifact-file",
        action="append",
        type=Path,
        default=[],
    )
    parser.add_argument("--artifact-name", required=True)
    parser.add_argument("--artifact-description", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    return parser.parse_args()


def parse_sources(values: list[str]) -> list[tuple[str, Path]]:
    sources = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"Source must be PREFIX=PATH: {value}")
        prefix, path = value.split("=", 1)
        sources.append((prefix, Path(path)))
    return sources


def flatten_numeric(prefix: str, value, output: dict[str, float]) -> None:
    if isinstance(value, bool):
        output[prefix] = int(value)
    elif isinstance(value, (int, float)):
        output[prefix] = value
    elif isinstance(value, dict):
        for key, child in value.items():
            child_prefix = f"{prefix}/{key}" if prefix else key
            flatten_numeric(child_prefix, child, output)


def main() -> None:
    args = parse_args()
    if not os.environ.get("WANDB_API_KEY"):
        raise RuntimeError("WANDB_API_KEY is required")
    sources = parse_sources(args.source_json)
    for _, path in sources:
        if not path.is_file():
            raise FileNotFoundError(path)
    for path in args.artifact_file:
        if not path.is_file():
            raise FileNotFoundError(path)

    run = wandb.init(
        entity=args.entity,
        project=args.project,
        name=args.run_name,
        job_type=args.job_type,
        tags=[
            "ai-w380h",
            "radiology-vlm",
            "nih-chestxray14",
            "public-data",
            "aggregate-only",
        ],
        notes=args.notes,
        config={
            "assignment": "AI W380H high-risk project",
            "dataset": "NIH ChestX-ray14",
            "dataset_scope": "public data only",
            "clinical_use": False,
            "aggregate_only": True,
        },
    )
    metrics = {}
    for prefix, path in sources:
        flatten_numeric(
            prefix,
            json.loads(path.read_text(encoding="utf-8")),
            metrics,
        )
    run.summary.update(metrics)

    artifact = wandb.Artifact(
        name=args.artifact_name,
        type="evaluation-results",
        description=args.artifact_description,
        metadata={
            "contains_patient_data": False,
            "dataset": "NIH ChestX-ray14",
            "aggregate_only": True,
        },
    )
    basenames = [path.name for path in args.artifact_file]
    for path in args.artifact_file:
        artifact_name = (
            f"{path.parent.name}/{path.name}"
            if basenames.count(path.name) > 1
            else path.name
        )
        artifact.add_file(str(path), name=artifact_name)
    run.log_artifact(artifact)
    receipt = {
        "entity": run.entity,
        "project": run.project,
        "project_url": f"https://wandb.ai/{run.entity}/{run.project}",
        "run_id": run.id,
        "run_name": run.name,
        "run_url": run.url,
        "job_type": args.job_type,
        "summary_metric_count": len(metrics),
        "artifact_name": args.artifact_name,
        "artifact_files": [str(path) for path in args.artifact_file],
    }
    run.finish()
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
