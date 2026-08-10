#!/usr/bin/env python3
"""Select the pre-registered Qwen follow-up pilot recipe."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


CANDIDATES = [
    ("language-control", "language", 0.00005),
    ("language-merger", "language_merger", 0.00005),
    ("vision4-low", "language_merger_vision4", 0.00002),
    ("vision4-standard", "language_merger_vision4", 0.00005),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-root", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-max-steps", type=int, default=1000)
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


def main() -> None:
    args = parse_args()
    manifest = read_jsonl(args.validation_manifest)
    expected = {row["image_index"] for row in manifest}
    if len(manifest) != len(expected):
        raise ValueError("Pilot validation manifest has duplicate images")

    rows = []
    for name, scope, learning_rate in CANDIDATES:
        pilot_dir = args.pilot_root / name
        evaluation_dir = args.evaluation_root / name
        for marker in (pilot_dir / "COMPLETE", evaluation_dir / "COMPLETE"):
            if not marker.is_file():
                raise FileNotFoundError(marker)
        training_path = pilot_dir / "training_summary.json"
        results_path = evaluation_dir / "results.json"
        predictions_path = evaluation_dir / "predictions.jsonl"
        training = read_json(training_path)
        results = read_json(results_path)
        predictions = read_jsonl(predictions_path)
        observed = [row["image_index"] for row in predictions]
        if (
            len(observed) != len(set(observed))
            or len(observed) != len(manifest)
            or set(observed) != expected
        ):
            raise ValueError(f"{name} has incorrect validation coverage")
        if training["objective"] != "binary":
            raise ValueError(f"{name} used the wrong objective")
        if training["adaptation_scope"] != scope:
            raise ValueError(f"{name} used the wrong adaptation scope")
        if int(training["max_steps"]) != args.expected_max_steps:
            raise ValueError(f"{name} used the wrong training duration")
        if abs(float(training["learning_rate"]) - learning_rate) > 1e-12:
            raise ValueError(f"{name} used the wrong learning rate")
        metrics = results["metrics"]
        rows.append(
            {
                "name": name,
                "scope": scope,
                "learning_rate": learning_rate,
                "macro_auprc": float(metrics["macro_auprc"]),
                "macro_auroc": float(metrics["macro_auroc"]),
                "mean_brier": float(metrics["mean_brier"]),
                "mean_ece_10_bin": float(metrics["mean_ece_10_bin"]),
                "macro_f1_at_0_5": float(metrics["macro_f1_at_0_5"]),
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
            -row["mean_brier"],
            row["name"],
        ),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": "qwen-followup-v1",
        "selection_rule": {
            "primary": "maximum pilot-validation macro AUPRC",
            "tiebreakers": [
                "maximum macro AUROC",
                "minimum mean Brier score",
                "lexicographic recipe name",
            ],
        },
        "validation_manifest": str(args.validation_manifest),
        "validation_manifest_sha256": sha256(args.validation_manifest),
        "validation_examples": len(manifest),
        "selected_recipe": selected,
        "comparison": rows,
    }
    output_json = args.output_dir / "qwen_followup_recipe_selection.json"
    output_json.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (args.output_dir / "qwen_followup_recipe_comparison.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Qwen follow-up pilot selection",
        "",
        "| Recipe | Scope | LR | Macro AUPRC | Macro AUROC | Brier |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['scope']} | "
            f"{row['learning_rate']:.5f} | {row['macro_auprc']:.3f} | "
            f"{row['macro_auroc']:.3f} | {row['mean_brier']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"Selected: `{selected['name']}`.",
            "",
            (
                "Selection used only the frozen pilot-validation subset; "
                "calibration and confirmation were not inspected."
            ),
            "",
        ]
    )
    (args.output_dir / "qwen_followup_recipe_selection.md").write_text(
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
