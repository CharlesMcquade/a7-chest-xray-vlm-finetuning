#!/usr/bin/env python3
"""Atomically record the single authorized Qwen follow-up confirmation look."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation-lock", type=Path, required=True)
    parser.add_argument("--locked-marker", type=Path, required=True)
    parser.add_argument("--split-lock", type=Path, required=True)
    parser.add_argument("--confirmation-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    for path in (
        args.evaluation_lock,
        args.locked_marker,
        args.split_lock,
        args.confirmation_manifest,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    evaluation_lock = json.loads(
        args.evaluation_lock.read_text(encoding="utf-8")
    )
    split_lock = json.loads(args.split_lock.read_text(encoding="utf-8"))
    if not evaluation_lock.get("confirmation_authorized"):
        raise ValueError("Confirmation evaluation is not authorized")
    if split_lock.get("confirmation_predictions_generated"):
        raise ValueError("Frozen split records prior confirmation predictions")
    if int(split_lock.get("confirmation_look_count", -1)) != 0:
        raise ValueError("Frozen split records a prior confirmation look")
    manifest_sha = sha256(args.confirmation_manifest)
    if (
        manifest_sha
        != split_lock["manifest_sha256"]["confirmation_natural.jsonl"]
    ):
        raise ValueError("Confirmation manifest hash mismatch")
    if manifest_sha != evaluation_lock["confirmation_manifest_sha256"]:
        raise ValueError("Confirmation manifest does not match evaluation lock")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    opened_path = args.output_dir / "OPENED.json"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(opened_path, flags, 0o444)
    record = {
        "opened_at": datetime.now(timezone.utc).isoformat(),
        "look_number": 1,
        "purpose": "qwen-followup-v1 confirmation",
        "confirmation_manifest": str(args.confirmation_manifest),
        "confirmation_manifest_sha256": manifest_sha,
        "evaluation_lock": str(args.evaluation_lock),
        "evaluation_lock_sha256": sha256(args.evaluation_lock),
        "split_lock": str(args.split_lock),
        "split_lock_sha256": sha256(args.split_lock),
    }
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write("\n")
    (args.output_dir / "OPENED").write_text(
        record["opened_at"] + "\n",
        encoding="utf-8",
    )
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
