#!/usr/bin/env python3
"""Audit NIH ChestX-ray14 and create deterministic public-data manifests.

This script intentionally uses only the Python standard library. It is designed
to run in the project Kubernetes namespace against the public NIH data on the
workspace PVC. It does not read or depend on MIMIC data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence


NO_FINDING = "No Finding"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--findings",
        nargs="+",
        default=["Atelectasis", "Cardiomegaly", "Effusion", "Mass", "Pneumothorax"],
    )
    parser.add_argument("--seed", type=int, default=380)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--smoke-size", type=int, default=50)
    parser.add_argument("--validation-sample-size", type=int, default=500)
    parser.add_argument("--initial-train-size", type=int, default=2000)
    parser.add_argument("--min-positive-training-examples", type=int, default=500)
    return parser.parse_args()


def read_nonempty_lines(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def stable_key(seed: int, namespace: str, value: str) -> str:
    payload = f"{seed}:{namespace}:{value}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def image_record(row: dict[str, str], image_path: str, selected: Sequence[str], split: str) -> dict:
    all_findings = sorted(row["_findings"])
    selected_findings = [finding for finding in selected if finding in row["_findings"]]
    prompt = (
        "Review this frontal chest X-ray for only these findings: "
        + ", ".join(finding.lower() for finding in selected)
        + '. Return JSON only as {"findings": ["finding"], "no_finding": false}. '
        "Use an empty findings list and no_finding=true when none are present."
    )
    return {
        "image_index": row["Image Index"],
        "image_path": image_path,
        "patient_id": row["Patient ID"],
        "official_split": row["_official_split"],
        "derived_split": split,
        "selected_findings": [finding.lower() for finding in selected_findings],
        "all_dataset_findings": all_findings,
        "target": {
            "findings": [finding.lower() for finding in selected_findings],
            "no_finding": len(selected_findings) == 0,
        },
        "prompt": prompt,
    }


def write_jsonl(path: Path, records: Iterable[dict]) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            count += 1
    return count


def label_counts(rows: Iterable[dict[str, str]]) -> Counter:
    counts: Counter = Counter()
    for row in rows:
        counts.update(row["_findings"])
    return counts


def choose_balanced(
    rows: Sequence[dict[str, str]],
    selected: Sequence[str],
    size: int,
    seed: int,
    namespace: str,
    per_label_goal: int,
    no_finding_goal: int,
) -> list[dict[str, str]]:
    ordered = sorted(
        rows,
        key=lambda row: stable_key(seed, namespace, row["Image Index"]),
    )
    chosen: list[dict[str, str]] = []
    chosen_names: set[str] = set()

    def add_candidates(candidates: Iterable[dict[str, str]], goal: int) -> None:
        added = 0
        for row in candidates:
            name = row["Image Index"]
            if name in chosen_names:
                continue
            chosen.append(row)
            chosen_names.add(name)
            added += 1
            if len(chosen) >= size or added >= goal:
                break

    for finding in selected:
        add_candidates(
            (row for row in ordered if finding in row["_findings"]),
            per_label_goal,
        )
        if len(chosen) >= size:
            break

    if len(chosen) < size:
        add_candidates(
            (row for row in ordered if row["_findings"] == {NO_FINDING}),
            no_finding_goal,
        )

    if len(chosen) < size:
        add_candidates(ordered, size - len(chosen))

    return chosen[:size]


def markdown_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("--validation-fraction must be between 0 and 1")

    metadata_path = args.metadata_dir / "Data_Entry_2017.csv"
    train_val_path = args.metadata_dir / "train_val_list.txt"
    test_path = args.metadata_dir / "test_list.txt"
    for required in (metadata_path, train_val_path, test_path):
        if not required.is_file():
            raise FileNotFoundError(required)

    with metadata_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required_columns = {"Image Index", "Finding Labels", "Patient ID", "View Position"}
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"Missing metadata columns: {sorted(missing_columns)}")
        rows = list(reader)

    image_names = [row["Image Index"] for row in rows]
    if len(image_names) != len(set(image_names)):
        raise ValueError("Metadata contains duplicate Image Index values")

    train_val_names = read_nonempty_lines(train_val_path)
    test_names = read_nonempty_lines(test_path)
    train_val_set = set(train_val_names)
    test_set = set(test_names)
    metadata_set = set(image_names)
    if len(train_val_names) != len(train_val_set):
        raise ValueError("Official train/validation list contains duplicates")
    if len(test_names) != len(test_set):
        raise ValueError("Official test list contains duplicates")
    if train_val_set & test_set:
        raise ValueError("Official train/validation and test image lists overlap")
    if train_val_set | test_set != metadata_set:
        raise ValueError("Official split union does not exactly match metadata image names")

    image_paths: dict[str, str] = {}
    duplicate_image_paths: list[str] = []
    for root, _, files in os.walk(args.images_root):
        for filename in files:
            if not filename.lower().endswith(".png"):
                continue
            full_path = str(Path(root) / filename)
            if filename in image_paths:
                duplicate_image_paths.append(filename)
            else:
                image_paths[filename] = full_path
    if duplicate_image_paths:
        raise ValueError(
            f"Duplicate PNG basenames found: {sorted(duplicate_image_paths)[:10]}"
        )
    if set(image_paths) != metadata_set:
        missing_images = sorted(metadata_set - set(image_paths))
        extra_images = sorted(set(image_paths) - metadata_set)
        raise ValueError(
            f"Image linkage failed: missing={missing_images[:10]} extra={extra_images[:10]}"
        )

    for row in rows:
        row["_findings"] = set(row["Finding Labels"].split("|"))
        row["_official_split"] = (
            "train_val" if row["Image Index"] in train_val_set else "test"
        )

    metadata_by_name = {row["Image Index"]: row for row in rows}
    train_val_rows = [metadata_by_name[name] for name in train_val_names]
    test_rows = [metadata_by_name[name] for name in test_names]
    train_val_patients = {row["Patient ID"] for row in train_val_rows}
    test_patients = {row["Patient ID"] for row in test_rows}
    patient_leakage = train_val_patients & test_patients
    if patient_leakage:
        raise ValueError(
            f"Official patient leakage detected: {sorted(patient_leakage)[:10]}"
        )

    patient_order = sorted(
        train_val_patients,
        key=lambda patient_id: stable_key(args.seed, "validation-patient", patient_id),
    )
    validation_patient_count = max(
        1, round(len(patient_order) * args.validation_fraction)
    )
    validation_patients = set(patient_order[:validation_patient_count])
    derived_train_rows = [
        row for row in train_val_rows if row["Patient ID"] not in validation_patients
    ]
    validation_rows = [
        row for row in train_val_rows if row["Patient ID"] in validation_patients
    ]

    selected = list(args.findings)
    all_known_labels = sorted({label for row in rows for label in row["_findings"]})
    unknown_selected = sorted(set(selected) - set(all_known_labels))
    if unknown_selected:
        raise ValueError(f"Unknown selected findings: {unknown_selected}")

    split_rows = {
        "all": rows,
        "official_train_val": train_val_rows,
        "derived_train": derived_train_rows,
        "derived_validation": validation_rows,
        "official_test": test_rows,
    }
    counts_by_split = {
        split: label_counts(split_data) for split, split_data in split_rows.items()
    }
    lock_failures = {
        finding: counts_by_split["derived_train"][finding]
        for finding in selected
        if counts_by_split["derived_train"][finding]
        < args.min_positive_training_examples
    }
    if lock_failures:
        raise ValueError(
            "Selected findings do not pass the training prevalence gate: "
            + json.dumps(lock_failures, sort_keys=True)
        )

    smoke_per_label = max(1, math.floor(args.smoke_size * 0.16))
    smoke_no_finding = max(1, math.floor(args.smoke_size * 0.20))
    smoke_rows = choose_balanced(
        validation_rows,
        selected,
        args.smoke_size,
        args.seed,
        "smoke",
        smoke_per_label,
        smoke_no_finding,
    )
    smoke_names = {row["Image Index"] for row in smoke_rows}
    validation_sample_pool = [
        row for row in validation_rows if row["Image Index"] not in smoke_names
    ]
    validation_sample_rows = choose_balanced(
        validation_sample_pool,
        selected,
        args.validation_sample_size,
        args.seed,
        "validation-balanced",
        max(1, args.validation_sample_size // (len(selected) + 2)),
        max(1, args.validation_sample_size // 5),
    )

    natural_train_rows = sorted(
        derived_train_rows,
        key=lambda row: stable_key(args.seed, "natural-train", row["Image Index"]),
    )[: args.initial_train_size]
    balanced_train_rows = choose_balanced(
        derived_train_rows,
        selected,
        args.initial_train_size,
        args.seed,
        "balanced-train",
        max(1, args.initial_train_size // (len(selected) * 2)),
        max(1, args.initial_train_size // 5),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifests = {
        "smoke_50.jsonl": (
            smoke_rows,
            "validation",
        ),
        "train_natural_2000.jsonl": (
            natural_train_rows,
            "train",
        ),
        "train_balanced_2000.jsonl": (
            balanced_train_rows,
            "train",
        ),
        "validation.jsonl": (
            sorted(validation_rows, key=lambda row: row["Image Index"]),
            "validation",
        ),
        "validation_balanced_500.jsonl": (
            validation_sample_rows,
            "validation",
        ),
    }
    manifest_counts: dict[str, int] = {}
    for filename, (manifest_rows, split) in manifests.items():
        manifest_counts[filename] = write_jsonl(
            args.output_dir / filename,
            (
                image_record(
                    row,
                    image_paths[row["Image Index"]],
                    selected,
                    split,
                )
                for row in manifest_rows
            ),
        )

    split_summary = {}
    for split, split_data in split_rows.items():
        split_summary[split] = {
            "images": len(split_data),
            "patients": len({row["Patient ID"] for row in split_data}),
            "selected_positive_images": {
                finding: counts_by_split[split][finding] for finding in selected
            },
            "no_finding_images": counts_by_split[split][NO_FINDING],
        }

    smoke_counts = label_counts(smoke_rows)
    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "NIH ChestX-ray14",
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "linkage": {
            "metadata_rows": len(rows),
            "unique_pngs": len(image_paths),
            "missing_images": 0,
            "extra_images": 0,
            "duplicate_image_basenames": 0,
        },
        "official_split": {
            "image_overlap": 0,
            "patient_overlap": 0,
            "union_matches_metadata": True,
        },
        "derived_split": {
            "patient_overlap": 0,
            "validation_patients": len(validation_patients),
            "train_patients": len(train_val_patients - validation_patients),
        },
        "locked_findings": selected,
        "lock_rule": {
            "min_positive_training_examples": args.min_positive_training_examples,
            "passed": True,
        },
        "split_summary": split_summary,
        "all_label_counts": {
            split: dict(sorted(counts.items()))
            for split, counts in counts_by_split.items()
        },
        "smoke_sample": {
            "images": len(smoke_rows),
            "patients": len({row["Patient ID"] for row in smoke_rows}),
            "selected_positive_images": {
                finding: smoke_counts[finding] for finding in selected
            },
            "no_finding_images": smoke_counts[NO_FINDING],
        },
        "validation_sample": {
            "images": len(validation_sample_rows),
            "overlap_with_smoke": 0,
        },
        "manifests": manifest_counts,
    }
    (args.output_dir / "audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "LOCKED_FINDINGS.txt").write_text(
        "\n".join(finding.lower() for finding in selected) + "\n",
        encoding="utf-8",
    )

    label_rows = []
    for finding in [*selected, NO_FINDING]:
        label_rows.append(
            [
                finding,
                counts_by_split["derived_train"][finding],
                counts_by_split["derived_validation"][finding],
                counts_by_split["official_test"][finding],
                smoke_counts[finding],
            ]
        )
    report = f"""# NIH ChestX-ray14 data audit

Generated: {audit["generated_at"]}

## Decision

The five-label scope is locked:
{", ".join(f"`{finding.lower()}`" for finding in selected)}.
Every selected finding exceeds the minimum of
{args.min_positive_training_examples:,} positive images in the derived training
partition.

## Integrity checks

- Metadata rows: {len(rows):,}
- Linked PNGs: {len(image_paths):,}
- Missing or extra PNGs: 0
- Official train/test image overlap: 0
- Official train/test patient overlap: 0
- Derived train/validation patient overlap: 0
- Official test images used in smoke sampling: 0

## Split and label counts

{markdown_table(
    ["Finding", "Derived train", "Validation", "Official test", "Smoke 50"],
    label_rows,
)}

## Generated manifests

{markdown_table(
    ["Manifest", "Rows"],
    [[name, count] for name, count in sorted(manifest_counts.items())],
)}

The official test split remains reserved for formal evaluation. Dataset labels
are report-mined reference labels, so later metrics measure agreement with NIH
labels rather than diagnostic accuracy.
"""
    (args.output_dir / "audit.md").write_text(report, encoding="utf-8")

    checksum_lines = []
    for path in sorted(args.output_dir.iterdir()):
        if not path.is_file() or path.name == "MANIFEST_SHA256SUMS.txt":
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        checksum_lines.append(f"{digest}  {path.name}")
    (args.output_dir / "MANIFEST_SHA256SUMS.txt").write_text(
        "\n".join(checksum_lines) + "\n",
        encoding="utf-8",
    )

    print(report)
    print("Manifest SHA-256 checksums:")
    print("\n".join(checksum_lines))


if __name__ == "__main__":
    main()
