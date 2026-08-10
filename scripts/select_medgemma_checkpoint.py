#!/usr/bin/env python3
"""Select a MedGemma checkpoint and export report-ready experiment records."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--baseline-results", type=Path, required=True)
    parser.add_argument("--checkpoint-steps", type=int, nargs="+", required=True)
    parser.add_argument("--minimum-strict-valid-rate", type=float, default=0.95)
    return parser.parse_args()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)


def metric_row(name: str, step: int | None, result: dict) -> dict:
    metrics = result["metrics"]
    return {
        "name": name,
        "step": step,
        "adapter_path": result.get("adapter_path"),
        "examples": metrics["examples"],
        "strict_valid_rate": metrics["strict_valid_rate"],
        "salvage_valid_rate": metrics["salvage_valid_rate"],
        "macro_auroc": metrics["macro_auroc"],
        "macro_auprc": metrics["macro_auprc"],
        "macro_f1_at_0_5": metrics["macro_f1_at_0_5"],
        "exact_set_match_at_0_5": metrics["exact_set_match_at_0_5"],
        "mean_latency_seconds": metrics["mean_latency_seconds"],
        "results_sha256": None,
    }


def export_training_history(run_dir: Path, summary: dict) -> tuple[list[dict], list[dict]]:
    training_rows = []
    validation_rows = []
    latest_train = {}
    for item in summary["log_history"]:
        if "loss" in item:
            latest_train = {
                "step": item["step"],
                "epoch": item.get("epoch"),
                "train_loss": item["loss"],
                "train_token_accuracy": item.get("mean_token_accuracy"),
                "gradient_norm": item.get("grad_norm"),
                "learning_rate": item.get("learning_rate"),
                "entropy": item.get("entropy"),
                "num_tokens": item.get("num_tokens"),
            }
            training_rows.append(latest_train)
        if "eval_loss" in item:
            validation_rows.append(
                {
                    "step": item["step"],
                    "epoch": item.get("epoch"),
                    "validation_loss": item["eval_loss"],
                    "validation_token_accuracy": item.get(
                        "eval_mean_token_accuracy"
                    ),
                    "validation_entropy": item.get("eval_entropy"),
                    "validation_num_tokens": item.get("eval_num_tokens"),
                    "train_loss_at_or_before_step": latest_train.get("train_loss"),
                    "train_token_accuracy_at_or_before_step": latest_train.get(
                        "train_token_accuracy"
                    ),
                }
            )

    write_csv(
        run_dir / "training_curve.csv",
        training_rows,
        [
            "step",
            "epoch",
            "train_loss",
            "train_token_accuracy",
            "gradient_norm",
            "learning_rate",
            "entropy",
            "num_tokens",
        ],
    )
    write_csv(
        run_dir / "validation_curve.csv",
        validation_rows,
        [
            "step",
            "epoch",
            "validation_loss",
            "validation_token_accuracy",
            "validation_entropy",
            "validation_num_tokens",
            "train_loss_at_or_before_step",
            "train_token_accuracy_at_or_before_step",
        ],
    )
    with (run_dir / "training_history.jsonl").open("w", encoding="utf-8") as output:
        for row in training_rows:
            output.write(json.dumps({"split": "train", **row}, sort_keys=True) + "\n")
        for row in validation_rows:
            output.write(
                json.dumps({"split": "validation", **row}, sort_keys=True) + "\n"
            )
    return training_rows, validation_rows


def main() -> None:
    args = parse_args()
    if not (args.run_dir / "COMPLETE").is_file():
        raise FileNotFoundError(f"Training is not complete: {args.run_dir}")

    training_summary_path = args.run_dir / "training_summary.json"
    training_summary = read_json(training_summary_path)
    training_rows, validation_rows = export_training_history(
        args.run_dir,
        training_summary,
    )

    baseline = read_json(args.baseline_results)
    rows = [metric_row("zero_shot", None, baseline)]
    rows[0]["results_sha256"] = sha256(args.baseline_results)
    checkpoint_results = {}
    for step in args.checkpoint_steps:
        path = args.run_dir / "checkpoint-eval" / f"step-{step}" / "results.json"
        result = read_json(path)
        row = metric_row(f"checkpoint_{step}", step, result)
        row["results_sha256"] = sha256(path)
        rows.append(row)
        checkpoint_results[step] = result

    eligible = [
        row
        for row in rows[1:]
        if row["strict_valid_rate"] >= args.minimum_strict_valid_rate
    ]
    if not eligible:
        raise ValueError("No checkpoint passed the strict-output validity guardrail")

    selected = max(
        eligible,
        key=lambda row: (
            row["macro_auprc"],
            row["macro_auroc"],
            -row["step"],
        ),
    )
    baseline_row = rows[0]
    deltas = {
        metric: selected[metric] - baseline_row[metric]
        for metric in (
            "macro_auroc",
            "macro_auprc",
            "macro_f1_at_0_5",
            "exact_set_match_at_0_5",
            "strict_valid_rate",
        )
    }

    selection = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "selection_rule": {
            "guardrail": (
                f"strict_valid_rate >= {args.minimum_strict_valid_rate:.2f}"
            ),
            "primary": "maximum macro_auprc",
            "tiebreakers": ["maximum macro_auroc", "earliest checkpoint"],
        },
        "selected_checkpoint": selected,
        "delta_from_zero_shot": deltas,
        "training_summary_path": str(training_summary_path),
        "training_summary_sha256": sha256(training_summary_path),
        "baseline_results_path": str(args.baseline_results),
        "training_points": len(training_rows),
        "validation_points": len(validation_rows),
        "comparison": rows,
    }
    selection_path = args.run_dir / "checkpoint_selection.json"
    selection_path.write_text(
        json.dumps(selection, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_csv(
        args.run_dir / "checkpoint_comparison.csv",
        rows,
        [
            "name",
            "step",
            "adapter_path",
            "examples",
            "strict_valid_rate",
            "salvage_valid_rate",
            "macro_auroc",
            "macro_auprc",
            "macro_f1_at_0_5",
            "exact_set_match_at_0_5",
            "mean_latency_seconds",
            "results_sha256",
        ],
    )

    lines = [
        "# MedGemma Full-Run Checkpoint Selection",
        "",
        "## Predeclared rule",
        "",
        (
            f"Require strict JSON validity of at least "
            f"{args.minimum_strict_valid_rate:.0%}; among passing checkpoints, "
            "maximize macro-AUPRC, then macro-AUROC, then prefer the earlier step."
        ),
        "",
        "## Comparison on the held-out 50-image generation set",
        "",
        "| Model | Strict JSON | Macro-AUROC | Macro-AUPRC | Macro-F1 | Exact set |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['strict_valid_rate']:.3f} | "
            f"{row['macro_auroc']:.3f} | {row['macro_auprc']:.3f} | "
            f"{row['macro_f1_at_0_5']:.3f} | "
            f"{row['exact_set_match_at_0_5']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Selected checkpoint",
            "",
            f"`checkpoint-{selected['step']}`",
            "",
            (
                "Selection uses generated labels on patient-disjoint held-out images. "
                "Teacher-forced token accuracy is retained as optimization telemetry, "
                "not interpreted as clinical or label accuracy."
            ),
            "",
        ]
    )
    (args.run_dir / "checkpoint_selection.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    print(json.dumps(selection, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
