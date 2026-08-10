#!/usr/bin/env python3
"""Create the frozen, patient-disjoint NIH Qwen follow-up cohorts.

This script runs only against the public NIH ChestX-ray14 copy on the project
PVC. Cohort membership depends on patient IDs and fixed targets, never labels.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


FINDINGS = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Mass",
    "Pneumothorax",
]
SEED = 380
NAMESPACE = "qwen-followup-v1"
TARGETS = [
    ("confirmation", 5000),
    ("calibration", 2000),
    ("validation", 2000),
    ("train", 10000),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--old-train-manifest", type=Path, required=True)
    parser.add_argument("--old-validation-manifest", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def read_lines(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def read_manifest_patients(path: Path) -> set[str]:
    patients: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                patients.add(str(json.loads(line)["patient_id"]))
    if not patients:
        raise ValueError(f"No patient IDs found in {path}")
    return patients


def patient_key(patient_id: str) -> str:
    value = f"{SEED}:{NAMESPACE}:{patient_id}".encode()
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def image_record(row: dict[str, str], image_path: str, cohort: str) -> dict:
    labels = set(row["Finding Labels"].split("|"))
    selected = [finding.lower() for finding in FINDINGS if finding in labels]
    prompt = (
        "Review this frontal chest X-ray for only these findings: "
        + ", ".join(finding.lower() for finding in FINDINGS)
        + '. Return JSON only as {"findings": ["finding"], '
        '"no_finding": false}. Use an empty findings list and '
        "no_finding=true when none are present."
    )
    return {
        "image_index": row["Image Index"],
        "image_path": image_path,
        "patient_id": str(row["Patient ID"]),
        "official_split": "train_val",
        "derived_split": f"followup_{cohort}",
        "selected_findings": selected,
        "all_dataset_findings": sorted(labels),
        "target": {
            "findings": selected,
            "no_finding": not selected,
        },
        "prompt": prompt,
    }


def write_manifest(
    path: Path,
    rows: Iterable[dict[str, str]],
    image_paths: dict[str, str],
    cohort: str,
) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            record = image_record(
                row,
                image_paths[row["Image Index"]],
                cohort,
            )
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            count += 1
    return count


def main() -> None:
    args = parse_args()
    required = [
        args.metadata_dir / "Data_Entry_2017.csv",
        args.metadata_dir / "train_val_list.txt",
        args.metadata_dir / "test_list.txt",
        args.old_train_manifest,
        args.old_validation_manifest,
        args.protocol,
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    protocol_sha = sha256_file(args.protocol)
    with (args.metadata_dir / "Data_Entry_2017.csv").open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        rows = list(csv.DictReader(handle))
    by_name = {row["Image Index"]: row for row in rows}
    if len(by_name) != len(rows):
        raise ValueError("Metadata image names are not unique")

    train_names = read_lines(args.metadata_dir / "train_val_list.txt")
    test_names = set(read_lines(args.metadata_dir / "test_list.txt"))
    if set(train_names) & test_names:
        raise ValueError("Official train and test images overlap")
    if set(train_names) | test_names != set(by_name):
        raise ValueError("Official lists do not partition metadata")

    image_paths: dict[str, str] = {}
    for path in args.images_root.rglob("*.png"):
        if path.name in image_paths:
            raise ValueError(f"Duplicate image basename: {path.name}")
        image_paths[path.name] = str(path)
    if set(image_paths) != set(by_name):
        raise ValueError("Extracted images do not exactly match metadata")

    old_train_patients = read_manifest_patients(args.old_train_manifest)
    old_validation_patients = read_manifest_patients(
        args.old_validation_manifest
    )
    excluded_patients = old_train_patients | old_validation_patients

    rows_by_patient: dict[str, list[dict[str, str]]] = defaultdict(list)
    for name in train_names:
        row = by_name[name]
        patient_id = str(row["Patient ID"])
        if patient_id not in excluded_patients:
            rows_by_patient[patient_id].append(row)
    for patient_rows in rows_by_patient.values():
        patient_rows.sort(key=lambda row: row["Image Index"])

    ordered_patients = sorted(rows_by_patient, key=patient_key)
    assignments: dict[str, list[str]] = {}
    cursor = 0
    for cohort, target_images in TARGETS:
        selected: list[str] = []
        count = 0
        while cursor < len(ordered_patients) and count < target_images:
            patient_id = ordered_patients[cursor]
            cursor += 1
            selected.append(patient_id)
            count += len(rows_by_patient[patient_id])
        if count < target_images:
            raise ValueError(
                f"Insufficient eligible images for {cohort}: {count}"
            )
        assignments[cohort] = selected

    patient_sets = {
        cohort: set(patients) for cohort, patients in assignments.items()
    }
    names = list(patient_sets)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            overlap = patient_sets[left] & patient_sets[right]
            if overlap:
                raise ValueError(
                    f"Patient overlap between {left} and {right}: "
                    f"{sorted(overlap)[:5]}"
                )
    if excluded_patients & set().union(*patient_sets.values()):
        raise ValueError("Earlier development patients leaked into follow-up")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_paths: dict[str, Path] = {}
    cohort_rows: dict[str, list[dict[str, str]]] = {}
    for cohort, patients in assignments.items():
        selected_rows = [
            row
            for patient_id in patients
            for row in rows_by_patient[patient_id]
        ]
        cohort_rows[cohort] = selected_rows
        path = args.output_dir / f"{cohort}_natural.jsonl"
        write_manifest(path, selected_rows, image_paths, cohort)
        manifest_paths[cohort] = path

    pilot_patients: list[str] = []
    pilot_count = 0
    for patient_id in assignments["validation"]:
        if pilot_count >= 1000:
            break
        pilot_patients.append(patient_id)
        pilot_count += len(rows_by_patient[patient_id])
    pilot_rows = [
        row
        for patient_id in pilot_patients
        for row in rows_by_patient[patient_id]
    ]
    pilot_path = args.output_dir / "pilot_validation_natural.jsonl"
    write_manifest(pilot_path, pilot_rows, image_paths, "pilot_validation")

    def cohort_summary(cohort: str) -> dict:
        selected_rows = cohort_rows[cohort]
        counts = Counter()
        for row in selected_rows:
            counts.update(row["Finding Labels"].split("|"))
        return {
            "images": len(selected_rows),
            "target_images": dict(TARGETS)[cohort],
            "patients": len(assignments[cohort]),
            "selected_positive_images": {
                finding.lower(): counts[finding] for finding in FINDINGS
            },
        }

    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "NIH ChestX-ray14",
        "seed": SEED,
        "namespace": NAMESPACE,
        "assignment_rule": (
            "whole eligible patients ordered only by seeded SHA-256; "
            "confirmation, calibration, validation, train"
        ),
        "protocol_sha256": protocol_sha,
        "official_test_images_used": 0,
        "old_development_patients_excluded": len(excluded_patients),
        "old_train_patients": len(old_train_patients),
        "old_validation_patients": len(old_validation_patients),
        "cohorts": {
            cohort: cohort_summary(cohort)
            for cohort, _ in TARGETS
        },
        "pilot_validation": {
            "images": len(pilot_rows),
            "patients": len(pilot_patients),
            "is_subset_of_validation": True,
        },
        "checks": {
            "cohorts_patient_disjoint": True,
            "old_development_patient_overlap": 0,
            "official_partition": "train_val only",
            "membership_uses_labels": False,
        },
    }
    audit_path = args.output_dir / "audit.json"
    audit_path.write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    checksum_paths = [
        *manifest_paths.values(),
        pilot_path,
        audit_path,
        args.protocol,
        args.metadata_dir / "Data_Entry_2017.csv",
        args.metadata_dir / "train_val_list.txt",
        args.metadata_dir / "test_list.txt",
    ]
    checksum_path = args.output_dir / "SHA256SUMS.txt"
    with checksum_path.open("w", encoding="utf-8") as handle:
        for path in checksum_paths:
            handle.write(f"{sha256_file(path)}  {path}\n")

    lock = {
        "locked_at": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": protocol_sha,
        "manifest_sha256": {
            path.name: sha256_file(path)
            for path in [*manifest_paths.values(), pilot_path]
        },
        "confirmation_predictions_generated": False,
        "confirmation_look_count": 0,
    }
    (args.output_dir / "SPLIT_LOCK.json").write_text(
        json.dumps(lock, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "READY").write_text(
        audit["generated_at"] + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
