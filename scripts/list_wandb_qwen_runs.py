#!/usr/bin/env python3
"""Export metadata and URLs for Qwen runs in the assignment W&B project."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import wandb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-path", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api = wandb.Api()
    runs = []
    for run in api.runs(args.project_path):
        if "qwen" not in run.name.lower():
            continue
        runs.append(
            {
                "name": run.name,
                "id": run.id,
                "state": run.state,
                "url": run.url,
                "created_at": str(run.created_at),
                "job_type": run.job_type,
            }
        )
    runs.sort(key=lambda item: item["created_at"], reverse=True)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project_path": args.project_path,
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
