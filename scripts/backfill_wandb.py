#!/usr/bin/env python3
"""Backfill the completed public NIH experiment into Weights & Biases."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import wandb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--entity")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    return parser.parse_args()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def require_secret() -> None:
    if not os.environ.get("WANDB_API_KEY"):
        raise RuntimeError("WANDB_API_KEY is required")


def config_from_summary(summary: dict) -> dict:
    return {
        "assignment": "AI W380H high-risk project",
        "dataset": "NIH ChestX-ray14",
        "dataset_scope": "public data only",
        "task": "five-finding structured multi-label recognition",
        "model": "google/medgemma-27b-it",
        "base_model_revision": summary["base_model_revision"],
        "adaptation": "4-bit QLoRA",
        "train_manifest": summary["train_manifest"],
        "validation_manifest": summary["validation_manifest"],
        "train_examples": summary["train_examples_available"],
        "validation_examples": summary["validation_examples"],
        "max_steps": summary["max_steps"],
        "per_device_train_batch_size": summary[
            "per_device_train_batch_size"
        ],
        "gradient_accumulation_steps": summary[
            "gradient_accumulation_steps"
        ],
        "learning_rate": summary["learning_rate"],
        "seed": summary["seed"],
        "trainable_parameters": summary["trainable_parameters"],
        "environment": summary["environment"],
        "clinical_use": False,
        "formal_test_split_used": False,
    }


def log_history(run: wandb.sdk.wandb_run.Run, history_path: Path) -> None:
    run.define_metric("optimizer_step")
    for namespace in ("train", "validation"):
        run.define_metric(f"{namespace}/*", step_metric="optimizer_step")

    with history_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            step = int(row["step"])
            if row["split"] == "train":
                payload = {
                    "optimizer_step": step,
                    "train/loss": row["train_loss"],
                    "train/answer_token_accuracy": row[
                        "train_token_accuracy"
                    ],
                    "train/gradient_norm": row["gradient_norm"],
                    "train/learning_rate": row["learning_rate"],
                    "train/entropy": row["entropy"],
                    "train/num_tokens": row["num_tokens"],
                }
            else:
                payload = {
                    "optimizer_step": step,
                    "validation/loss": row["validation_loss"],
                    "validation/answer_token_accuracy": row[
                        "validation_token_accuracy"
                    ],
                    "validation/entropy": row["validation_entropy"],
                    "validation/num_tokens": row["validation_num_tokens"],
                }
            run.log(payload)


def log_checkpoint_table(run: wandb.sdk.wandb_run.Run, path: Path) -> None:
    rows = read_csv(path)
    columns = [
        "name",
        "step",
        "strict_valid_rate",
        "macro_auroc",
        "macro_auprc",
        "macro_f1_at_0_5",
        "exact_set_match_at_0_5",
        "mean_latency_seconds",
        "results_sha256",
    ]
    table = wandb.Table(
        columns=columns,
        data=[[row[column] for column in columns] for row in rows],
    )
    run.log({"checkpoint_comparison": table})


def add_result_artifact(
    run: wandb.sdk.wandb_run.Run,
    results_dir: Path,
) -> None:
    artifact = wandb.Artifact(
        name="medgemma-qlora-full-v2-results",
        type="experiment-results",
        description=(
            "Aggregate public NIH ChestX-ray14 training curves, checkpoint "
            "metrics, selection record, and report figure. Adapter weights "
            "and raw predictions remain on the project PVC."
        ),
        metadata={
            "contains_patient_data": False,
            "dataset": "NIH ChestX-ray14",
            "formal_test_split_used": False,
        },
    )
    for path in sorted(results_dir.iterdir()):
        if path.is_file():
            artifact.add_file(str(path), name=path.name)
    run.log_artifact(artifact)


def main() -> None:
    args = parse_args()
    require_secret()
    summary = read_json(args.results_dir / "training_summary.json")
    selection = read_json(args.results_dir / "checkpoint_selection.json")

    run = wandb.init(
        entity=args.entity,
        project=args.project,
        name=args.run_name,
        job_type="historical-backfill",
        tags=[
            "ai-w380h",
            "radiology-vlm",
            "nih-chestxray14",
            "medgemma-27b",
            "qlora",
            "public-data",
        ],
        notes=(
            "Backfilled from the PVC-authoritative run record. Development "
            "smoke-set metrics only; the official NIH test split is untouched."
        ),
        config=config_from_summary(summary),
    )
    log_history(run, args.results_dir / "training_history.jsonl")
    log_checkpoint_table(run, args.results_dir / "checkpoint_comparison.csv")
    add_result_artifact(run, args.results_dir)

    selected = selection["selected_checkpoint"]
    run.summary.update(
        {
            "selected_checkpoint_step": selected["step"],
            "selected_strict_valid_rate": selected["strict_valid_rate"],
            "selected_macro_auroc": selected["macro_auroc"],
            "selected_macro_auprc": selected["macro_auprc"],
            "selected_macro_f1": selected["macro_f1_at_0_5"],
            "selected_exact_set_match": selected[
                "exact_set_match_at_0_5"
            ],
            "delta_macro_auroc_from_zero_shot": selection[
                "delta_from_zero_shot"
            ]["macro_auroc"],
            "delta_macro_auprc_from_zero_shot": selection[
                "delta_from_zero_shot"
            ]["macro_auprc"],
            "delta_macro_f1_from_zero_shot": selection[
                "delta_from_zero_shot"
            ]["macro_f1_at_0_5"],
            "formal_test_split_used": False,
        }
    )
    run_url = run.url
    entity = run.entity
    project = run.project
    run.finish()
    print(
        json.dumps(
            {
                "entity": entity,
                "project": project,
                "project_url": f"https://wandb.ai/{entity}/{project}",
                "run_url": run_url,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
