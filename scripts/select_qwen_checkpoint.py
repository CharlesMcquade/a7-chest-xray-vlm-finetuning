#!/usr/bin/env python3
"""Select the frozen Qwen full-run checkpoint from validation metrics."""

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
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint-steps", type=int, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-max-steps", type=int, default=500)
    return parser.parse_args()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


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
        writer.writerows(
            {field: row.get(field) for field in fields}
            for row in rows
        )


def export_training_curves(output_dir: Path, summary: dict) -> None:
    training_rows = []
    validation_rows = []
    for item in summary["log_history"]:
        if "loss" in item:
            training_rows.append(
                {
                    "step": item["step"],
                    "epoch": item.get("epoch"),
                    "loss": item["loss"],
                    "mean_token_accuracy": item.get("mean_token_accuracy"),
                    "grad_norm": item.get("grad_norm"),
                    "learning_rate": item.get("learning_rate"),
                    "entropy": item.get("entropy"),
                    "num_tokens": item.get("num_tokens"),
                }
            )
        if "eval_loss" in item:
            validation_rows.append(
                {
                    "step": item["step"],
                    "epoch": item.get("epoch"),
                    "eval_loss": item["eval_loss"],
                    "eval_mean_token_accuracy": item.get(
                        "eval_mean_token_accuracy"
                    ),
                    "eval_entropy": item.get("eval_entropy"),
                    "eval_num_tokens": item.get("eval_num_tokens"),
                }
            )
    write_csv(
        output_dir / "qwen_training_curve.csv",
        training_rows,
        [
            "step",
            "epoch",
            "loss",
            "mean_token_accuracy",
            "grad_norm",
            "learning_rate",
            "entropy",
            "num_tokens",
        ],
    )
    write_csv(
        output_dir / "qwen_teacher_forced_validation_curve.csv",
        validation_rows,
        [
            "step",
            "epoch",
            "eval_loss",
            "eval_mean_token_accuracy",
            "eval_entropy",
            "eval_num_tokens",
        ],
    )


def main() -> None:
    args = parse_args()
    if not (args.run_dir / "COMPLETE").is_file():
        raise FileNotFoundError("Qwen full training is incomplete")
    manifest = read_jsonl(args.validation_manifest)
    expected = {row["image_index"] for row in manifest}
    if len(manifest) != len(expected):
        raise ValueError("Validation manifest contains duplicate images")

    training_summary_path = args.run_dir / "training_summary.json"
    training_summary = read_json(training_summary_path)
    if int(training_summary["max_steps"]) != args.expected_max_steps:
        raise ValueError(
            "Qwen full run did not use "
            f"{args.expected_max_steps} optimizer steps"
        )

    rows = []
    for step in args.checkpoint_steps:
        evaluation_dir = args.evaluation_root / f"step-{step}"
        if not (evaluation_dir / "COMPLETE").is_file():
            raise FileNotFoundError(f"Incomplete checkpoint evaluation: {step}")
        results_path = evaluation_dir / "results.json"
        predictions_path = evaluation_dir / "predictions.jsonl"
        results = read_json(results_path)
        predictions = read_jsonl(predictions_path)
        observed = [row["image_index"] for row in predictions]
        if (
            len(observed) != len(set(observed))
            or len(observed) != len(manifest)
            or set(observed) != expected
        ):
            raise ValueError(f"Checkpoint {step} has incorrect validation coverage")
        expected_adapter = str(
            args.run_dir / "checkpoints" / f"checkpoint-{step}"
        )
        if results["adapter_path"] != expected_adapter:
            raise ValueError(f"Checkpoint {step} adapter path mismatch")
        metrics = results["metrics"]
        rows.append(
            {
                "step": step,
                "adapter_path": results["adapter_path"],
                "examples": metrics["examples"],
                "macro_auroc": metrics["macro_auroc"],
                "macro_auprc": metrics["macro_auprc"],
                "macro_f1_at_0_5": metrics["macro_f1_at_0_5"],
                "mean_brier": metrics["mean_brier"],
                "mean_ece_10_bin": metrics["mean_ece_10_bin"],
                "mean_yes_no_pair_mass": metrics["mean_yes_no_pair_mass"],
                "results_sha256": sha256(results_path),
                "predictions_sha256": sha256(predictions_path),
            }
        )

    selected = max(
        rows,
        key=lambda row: (
            row["macro_auprc"],
            row["macro_auroc"],
            -row["mean_brier"],
            -row["step"],
        ),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    export_training_curves(args.output_dir, training_summary)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "selection_rule": {
            "primary": "maximum validation macro_auprc",
            "tiebreakers": [
                "maximum validation macro_auroc",
                "minimum validation mean_brier",
                "prefer earlier checkpoint",
            ],
        },
        "validation_manifest": str(args.validation_manifest),
        "validation_manifest_sha256": sha256(args.validation_manifest),
        "validation_examples": len(manifest),
        "training_summary": str(training_summary_path),
        "training_summary_sha256": sha256(training_summary_path),
        "selected_checkpoint": selected,
        "comparison": rows,
    }
    (args.output_dir / "qwen_checkpoint_selection.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_csv(
        args.output_dir / "qwen_checkpoint_comparison.csv",
        rows,
        list(rows[0]),
    )
    lines = [
        "# Qwen Full-Run Checkpoint Selection",
        "",
        "| Step | Macro-AUROC | Macro-AUPRC | F1 at 0.5 |",
        "|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['step']} | {row['macro_auroc']:.3f} | "
            f"{row['macro_auprc']:.3f} | {row['macro_f1_at_0_5']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"Selected: `checkpoint-{selected['step']}`.",
            "",
            (
                "Selection used only the "
                f"{len(manifest):,}-image patient-disjoint validation set."
            ),
            "",
        ]
    )
    (args.output_dir / "qwen_checkpoint_selection.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    (args.output_dir / "COMPLETE").write_text(
        report["generated_at"] + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
