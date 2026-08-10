#!/usr/bin/env python3
"""Create the official NIH test manifest only after the formal lock passes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock-file", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    lock = json.loads(args.lock_file.read_text(encoding="utf-8"))
    if not lock.get("formal_test_authorized"):
        raise ValueError("Formal test manifest cannot be created without a passing lock")
    findings = lock["scoring_contract"]["findings"]

    metadata_path = args.metadata_dir / "Data_Entry_2017.csv"
    test_list_path = args.metadata_dir / "test_list.txt"
    with metadata_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = {
            row["Image Index"]: row
            for row in csv.DictReader(handle)
        }
    with test_list_path.open(encoding="utf-8") as handle:
        test_names = [line.strip() for line in handle if line.strip()]
    if len(test_names) != 25_596 or len(test_names) != len(set(test_names)):
        raise ValueError("Unexpected official NIH test-list cardinality")
    if not set(test_names) <= set(rows):
        raise ValueError("Official test list contains images absent from metadata")

    image_paths = {}
    for root, _, files in os.walk(args.images_root):
        for filename in files:
            if filename in rows:
                if filename in image_paths:
                    raise ValueError(f"Duplicate image basename: {filename}")
                image_paths[filename] = str(Path(root) / filename)
    missing = set(test_names) - set(image_paths)
    if missing:
        raise ValueError(f"Missing official test images: {sorted(missing)[:10]}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "official_test.jsonl"
    patients = set()
    counts = {finding: 0 for finding in findings}
    with manifest_path.open("w", encoding="utf-8") as output:
        for name in test_names:
            row = rows[name]
            labels = set(row["Finding Labels"].split("|"))
            selected = [finding for finding in findings if finding.title() in labels]
            patients.add(row["Patient ID"])
            for finding in selected:
                counts[finding] += 1
            record = {
                "image_index": name,
                "image_path": image_paths[name],
                "patient_id": row["Patient ID"],
                "official_split": "test",
                "derived_split": "test",
                "selected_findings": selected,
                "all_dataset_findings": sorted(labels),
                "target": {
                    "findings": selected,
                    "no_finding": len(selected) == 0,
                },
            }
            output.write(json.dumps(record, sort_keys=True) + "\n")

    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "formal_lock_path": str(args.lock_file),
        "formal_lock_sha256": sha256(args.lock_file),
        "official_test_images": len(test_names),
        "official_test_patients": len(patients),
        "selected_positive_images": counts,
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
    }
    (args.output_dir / "official_test_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "READY").write_text(
        audit["generated_at"] + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
