#!/usr/bin/env python3
"""Select the frozen Qwen pilot recipe from full-validation metrics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


CANDIDATES = [
    ("language-5e-5", "language", 0.00005),
    ("language-1e-4", "language", 0.0001),
    ("language-merger-5e-5", "language_merger", 0.00005),
    ("language-merger-1e-4", "language_merger", 0.0001),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-root", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-max-steps", type=int, default=100)
    parser.add_argument("--expected-objective")
    return parser.parse_args()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_indexes(path: Path) -> list[str]:
    indexes = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                indexes.append(json.loads(line)["image_index"])
    if not indexes or len(indexes) != len(set(indexes)):
        raise ValueError("Validation manifest is empty or has duplicate images")
    return indexes


def prediction_indexes(path: Path) -> list[str]:
    indexes = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                indexes.append(json.loads(line)["image_index"])
    return indexes


def main() -> None:
    args = parse_args()
    expected_indexes = manifest_indexes(args.validation_manifest)
    expected_set = set(expected_indexes)
    rows = []
    for name, scope, learning_rate in CANDIDATES:
        pilot_dir = args.pilot_root / name
        evaluation_dir = args.evaluation_root / name
        for complete in (pilot_dir / "COMPLETE", evaluation_dir / "COMPLETE"):
            if not complete.is_file():
                raise FileNotFoundError(f"Missing completion marker: {complete}")

        training_path = pilot_dir / "training_summary.json"
        results_path = evaluation_dir / "results.json"
        predictions_path = evaluation_dir / "predictions.jsonl"
        training = read_json(training_path)
        results = read_json(results_path)
        indexes = prediction_indexes(predictions_path)
        if len(indexes) != len(set(indexes)):
            raise ValueError(f"{name} contains duplicate validation predictions")
        if set(indexes) != expected_set or len(indexes) != len(expected_indexes):
            raise ValueError(f"{name} does not exactly cover validation")
        if training["adaptation_scope"] != scope:
            raise ValueError(f"{name} scope does not match frozen protocol")
        if abs(float(training["learning_rate"]) - learning_rate) > 1e-12:
            raise ValueError(f"{name} learning rate does not match protocol")
        if int(training["max_steps"]) != args.expected_max_steps:
            raise ValueError(
                f"{name} was not trained for "
                f"{args.expected_max_steps} steps"
            )
        if (
            args.expected_objective
            and training.get("objective") != args.expected_objective
        ):
            raise ValueError(f"{name} objective does not match protocol")

        metrics = results["metrics"]
        if int(metrics["examples"]) != len(expected_indexes):
            raise ValueError(f"{name} metrics have incorrect example count")
        rows.append(
            {
                "name": name,
                "scope": scope,
                "learning_rate": learning_rate,
                "macro_auprc": float(metrics["macro_auprc"]),
                "macro_auroc": float(metrics["macro_auroc"]),
                "macro_f1_at_0_5": float(metrics["macro_f1_at_0_5"]),
                "mean_brier": float(metrics["mean_brier"]),
                "mean_ece_10_bin": float(metrics["mean_ece_10_bin"]),
                "mean_yes_no_pair_mass": float(
                    metrics["mean_yes_no_pair_mass"]
                ),
                "training_summary_sha256": sha256(training_path),
                "results_sha256": sha256(results_path),
                "predictions_sha256": sha256(predictions_path),
            }
        )

    selected = max(
        rows,
        key=lambda row: (
            row["macro_auprc"],
            row["macro_auroc"],
            row["scope"] == "language",
            -row["learning_rate"],
        ),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "selection_rule": {
            "primary": "maximum validation macro_auprc",
            "tiebreakers": [
                "maximum validation macro_auroc",
                "prefer language-only adaptation",
                "prefer lower learning rate",
            ],
        },
        "validation_manifest": str(args.validation_manifest),
        "validation_manifest_sha256": sha256(args.validation_manifest),
        "validation_examples": len(expected_indexes),
        "selected_recipe": selected,
        "comparison": rows,
    }
    (args.output_dir / "qwen_pilot_selection.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (args.output_dir / "qwen_pilot_comparison.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Qwen Pilot Recipe Selection",
        "",
        "| Recipe | Scope | LR | Macro-AUROC | Macro-AUPRC |",
        "|---|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['scope']} | "
            f"{row['learning_rate']:.5f} | {row['macro_auroc']:.3f} | "
            f"{row['macro_auprc']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"Selected: `{selected['name']}`.",
            "",
            "Selection used only the 500-image patient-disjoint validation set.",
            "",
        ]
    )
    (args.output_dir / "qwen_pilot_selection.md").write_text(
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
