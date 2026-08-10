#!/usr/bin/env python3
"""Paired patient-block comparison of new and old Qwen on the new holdout."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


FINDINGS = [
    "atelectasis",
    "cardiomegaly",
    "effusion",
    "mass",
    "pneumothorax",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--new-root", type=Path, required=True)
    parser.add_argument("--old-root", type=Path, required=True)
    parser.add_argument("--open-record", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=380)
    return parser.parse_args()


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
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_shards(root: Path, count: int) -> tuple[list[dict], dict]:
    rows = []
    hashes = {}
    for shard in range(count):
        shard_dir = root / f"shard-{shard}"
        if not (shard_dir / "COMPLETE").is_file():
            raise FileNotFoundError(f"Incomplete shard {shard} in {root}")
        path = shard_dir / "predictions.jsonl"
        rows.extend(read_jsonl(path))
        hashes[str(shard)] = sha256(path)
    return rows, hashes


def metric_bundle(truth: np.ndarray, score: np.ndarray) -> dict:
    per_finding = {}
    for index, finding in enumerate(FINDINGS):
        per_finding[finding] = {
            "auroc": float(roc_auc_score(truth[:, index], score[:, index])),
            "auprc": float(
                average_precision_score(truth[:, index], score[:, index])
            ),
        }
    return {
        "macro_auroc": mean(
            row["auroc"] for row in per_finding.values()
        ),
        "macro_auprc": mean(
            row["auprc"] for row in per_finding.values()
        ),
        "per_finding": per_finding,
    }


def interval(values: list[float]) -> dict:
    return {
        "lower_95": float(np.percentile(values, 2.5)),
        "median": float(np.percentile(values, 50.0)),
        "upper_95": float(np.percentile(values, 97.5)),
    }


def main() -> None:
    args = parse_args()
    if not args.open_record.is_file():
        raise FileNotFoundError(args.open_record)
    manifest = read_jsonl(args.manifest)
    expected = [row["image_index"] for row in manifest]
    if len(expected) != len(set(expected)):
        raise ValueError("Confirmation manifest has duplicate images")
    old_rows, old_hashes = load_shards(args.old_root, args.num_shards)
    new_rows, new_hashes = load_shards(args.new_root, args.num_shards)

    def align(rows: list[dict], name: str) -> list[dict]:
        by_name = {row["image_index"]: row for row in rows}
        if len(rows) != len(by_name) or set(by_name) != set(expected):
            raise ValueError(f"{name} predictions do not cover confirmation")
        return [by_name[image_index] for image_index in expected]

    old = align(old_rows, "old")
    new = align(new_rows, "new")
    for manifest_row, old_row, new_row in zip(manifest, old, new):
        target = manifest_row["target"]["findings"]
        if (
            old_row["target_findings"] != target
            or new_row["target_findings"] != target
        ):
            raise ValueError(
                f"Target mismatch at {manifest_row['image_index']}"
            )

    truth = np.asarray(
        [
            [
                int(finding in row["target"]["findings"])
                for finding in FINDINGS
            ]
            for row in manifest
        ],
        dtype=int,
    )
    old_score = np.asarray(
        [
            [row["scores"][finding] for finding in FINDINGS]
            for row in old
        ],
        dtype=float,
    )
    new_score = np.asarray(
        [
            [row["scores"][finding] for finding in FINDINGS]
            for row in new
        ],
        dtype=float,
    )
    if not np.isfinite(old_score).all() or not np.isfinite(new_score).all():
        raise ValueError("Non-finite confirmation scores")

    point = {
        "old_qwen": metric_bundle(truth, old_score),
        "new_qwen": metric_bundle(truth, new_score),
    }
    point_difference = {
        metric: (
            point["new_qwen"][metric] - point["old_qwen"][metric]
        )
        for metric in ("macro_auroc", "macro_auprc")
    }
    point_per_finding = {
        finding: {
            metric: (
                point["new_qwen"]["per_finding"][finding][metric]
                - point["old_qwen"]["per_finding"][finding][metric]
            )
            for metric in ("auroc", "auprc")
        }
        for finding in FINDINGS
    }

    patients = np.asarray(
        [str(row["patient_id"]) for row in manifest],
        dtype=np.str_,
    )
    unique_patients = np.unique(patients)
    patient_indices = {
        patient: np.flatnonzero(patients == patient)
        for patient in unique_patients
    }
    rng = np.random.default_rng(args.seed)
    macro_samples = {"macro_auroc": [], "macro_auprc": []}
    finding_samples = {
        finding: {"auroc": [], "auprc": []}
        for finding in FINDINGS
    }
    for _ in range(args.bootstrap_replicates):
        sampled_patients = rng.choice(
            unique_patients,
            size=len(unique_patients),
            replace=True,
        )
        indexes = np.concatenate(
            [patient_indices[patient] for patient in sampled_patients]
        )
        replicate_old = metric_bundle(truth[indexes], old_score[indexes])
        replicate_new = metric_bundle(truth[indexes], new_score[indexes])
        for metric in macro_samples:
            macro_samples[metric].append(
                replicate_new[metric] - replicate_old[metric]
            )
        for finding in FINDINGS:
            for metric in ("auroc", "auprc"):
                finding_samples[finding][metric].append(
                    replicate_new["per_finding"][finding][metric]
                    - replicate_old["per_finding"][finding][metric]
                )

    intervals = {
        "global": {
            metric: interval(values)
            for metric, values in macro_samples.items()
        },
        "per_finding": {
            finding: {
                metric: interval(values)
                for metric, values in metrics.items()
            }
            for finding, metrics in finding_samples.items()
        },
    }
    improved = intervals["global"]["macro_auprc"]["lower_95"] > 0.0
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "NIH ChestX-ray14",
        "evaluation_split": "qwen-followup-v1 confirmation",
        "examples": len(manifest),
        "patients": len(unique_patients),
        "models": point,
        "new_minus_old_point_difference": {
            "global": point_difference,
            "per_finding": point_per_finding,
        },
        "paired_patient_block_bootstrap_95_ci": {
            "replicates": args.bootstrap_replicates,
            "seed": args.seed,
            **intervals,
        },
        "pre_registered_decision": {
            "criterion": (
                "lower 95% paired patient-block CI for new minus old "
                "macro AUPRC is above zero"
            ),
            "passed": improved,
        },
        "manifest_sha256": sha256(args.manifest),
        "open_record_sha256": sha256(args.open_record),
        "prediction_shard_sha256": {
            "old_qwen": old_hashes,
            "new_qwen": new_hashes,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "qwen_followup_comparison.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "COMPLETE").write_text(
        report["generated_at"] + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
