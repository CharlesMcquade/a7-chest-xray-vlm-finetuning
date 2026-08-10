#!/usr/bin/env python3
"""Verify batched Qwen scoring matches the prior single-image implementation."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


FINDINGS = [
    "atelectasis",
    "cardiomegaly",
    "effusion",
    "mass",
    "pneumothorax",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=0.0001)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    args = parse_args()
    reference = {
        row["image_index"]: row
        for row in read_jsonl(args.reference)
    }
    candidate = read_jsonl(args.candidate)
    if not candidate:
        raise ValueError("Candidate predictions are empty")
    if len(candidate) != len({row["image_index"] for row in candidate}):
        raise ValueError("Candidate predictions contain duplicates")
    missing = [
        row["image_index"]
        for row in candidate
        if row["image_index"] not in reference
    ]
    if missing:
        raise ValueError(f"Candidate images absent from reference: {missing}")

    score_differences = []
    pair_mass_differences = []
    for row in candidate:
        baseline = reference[row["image_index"]]
        if row["target_findings"] != baseline["target_findings"]:
            raise ValueError(f"Target mismatch: {row['image_index']}")
        for finding in FINDINGS:
            score_differences.append(
                abs(row["scores"][finding] - baseline["scores"][finding])
            )
            pair_mass_differences.append(
                abs(
                    row["yes_no_pair_mass"][finding]
                    - baseline["yes_no_pair_mass"][finding]
                )
            )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "examples": len(candidate),
        "comparisons": len(score_differences),
        "tolerance": args.tolerance,
        "maximum_score_absolute_difference": max(score_differences),
        "maximum_pair_mass_absolute_difference": max(
            pair_mass_differences
        ),
        "passed": (
            max(score_differences) <= args.tolerance
            and max(pair_mass_differences) <= args.tolerance
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "batch_equivalence.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if report["passed"]:
        (args.output_dir / "COMPLETE").write_text(
            report["generated_at"] + "\n",
            encoding="utf-8",
        )
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise SystemExit("Batched scoring is not numerically equivalent")


if __name__ == "__main__":
    main()
