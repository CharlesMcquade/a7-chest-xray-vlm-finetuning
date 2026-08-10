#!/usr/bin/env python3
"""Paired ranking comparison for Qwen and specialist chest-X-ray models."""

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
    parser.add_argument("--new-qwen-root", type=Path, required=True)
    parser.add_argument("--old-qwen-root", type=Path, required=True)
    parser.add_argument("--medgemma-root", type=Path, required=True)
    parser.add_argument("--medsiglip-predictions", type=Path, required=True)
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
        path = root / f"shard-{shard}" / "predictions.jsonl"
        if not (path.parent / "COMPLETE").is_file():
            raise FileNotFoundError(path.parent / "COMPLETE")
        rows.extend(read_jsonl(path))
        hashes[str(shard)] = sha256(path)
    return rows, hashes


def align(
    rows: list[dict],
    image_order: list[str],
    name: str,
) -> list[dict]:
    by_name = {row["image_index"]: row for row in rows}
    if len(rows) != len(by_name) or set(by_name) != set(image_order):
        raise ValueError(f"{name} predictions do not cover confirmation")
    return [by_name[image_index] for image_index in image_order]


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
    manifest = read_jsonl(args.manifest)
    image_order = [row["image_index"] for row in manifest]
    if len(image_order) != len(set(image_order)):
        raise ValueError("Confirmation manifest has duplicate images")

    new_rows, new_hashes = load_shards(
        args.new_qwen_root,
        args.num_shards,
    )
    old_rows, old_hashes = load_shards(
        args.old_qwen_root,
        args.num_shards,
    )
    medgemma_rows, medgemma_hashes = load_shards(
        args.medgemma_root,
        args.num_shards,
    )
    medsiglip_rows = read_jsonl(args.medsiglip_predictions)
    aligned = {
        "qwen_followup": align(new_rows, image_order, "new Qwen"),
        "qwen_prior": align(old_rows, image_order, "old Qwen"),
        "medgemma": align(
            medgemma_rows,
            image_order,
            "MedGemma",
        ),
        "medsiglip": align(
            medsiglip_rows,
            image_order,
            "MedSigLIP",
        ),
    }
    for index, manifest_row in enumerate(manifest):
        expected_target = manifest_row["target"]["findings"]
        for name, rows in aligned.items():
            if rows[index]["target_findings"] != expected_target:
                raise ValueError(
                    f"{name} target mismatch at "
                    f"{manifest_row['image_index']}"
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
    scores = {
        name: np.asarray(
            [
                [row["scores"][finding] for finding in FINDINGS]
                for row in rows
            ],
            dtype=float,
        )
        for name, rows in aligned.items()
    }
    if any(not np.isfinite(score).all() for score in scores.values()):
        raise ValueError("Non-finite scores in specialist comparison")
    point = {
        name: metric_bundle(truth, score)
        for name, score in scores.items()
    }
    pairs = [
        ("qwen_followup", "qwen_prior"),
        ("qwen_followup", "medgemma"),
        ("qwen_followup", "medsiglip"),
    ]
    point_differences = {
        f"{left}_minus_{right}": {
            metric: point[left][metric] - point[right][metric]
            for metric in ("macro_auroc", "macro_auprc")
        }
        for left, right in pairs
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
    samples = {
        f"{left}_minus_{right}": {
            "macro_auroc": [],
            "macro_auprc": [],
        }
        for left, right in pairs
    }
    rng = np.random.default_rng(args.seed)
    for _ in range(args.bootstrap_replicates):
        sampled_patients = rng.choice(
            unique_patients,
            size=len(unique_patients),
            replace=True,
        )
        indexes = np.concatenate(
            [patient_indices[patient] for patient in sampled_patients]
        )
        replicate = {
            name: metric_bundle(truth[indexes], score[indexes])
            for name, score in scores.items()
        }
        for left, right in pairs:
            pair = f"{left}_minus_{right}"
            for metric in ("macro_auroc", "macro_auprc"):
                samples[pair][metric].append(
                    replicate[left][metric] - replicate[right][metric]
                )

    bootstrap = {
        pair: {
            metric: interval(values)
            for metric, values in metrics.items()
        }
        for pair, metrics in samples.items()
    }
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "NIH ChestX-ray14",
        "evaluation_split": "qwen-followup-v1 confirmation",
        "examples": len(manifest),
        "patients": len(unique_patients),
        "models": point,
        "point_differences": point_differences,
        "paired_patient_block_bootstrap_95_ci": {
            "replicates": args.bootstrap_replicates,
            "seed": args.seed,
            "pairs": bootstrap,
        },
        "pre_registered_qwen_improvement": {
            "passed": (
                bootstrap[
                    "qwen_followup_minus_qwen_prior"
                ]["macro_auprc"]["lower_95"]
                > 0.0
            )
        },
        "manifest_sha256": sha256(args.manifest),
        "prediction_hashes": {
            "qwen_followup": new_hashes,
            "qwen_prior": old_hashes,
            "medgemma": medgemma_hashes,
            "medsiglip": sha256(args.medsiglip_predictions),
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "followup_specialist_comparison.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Qwen follow-up specialist comparison",
        "",
        "| Model | Macro AUROC | Macro AUPRC |",
        "| --- | ---: | ---: |",
    ]
    for name in (
        "qwen_followup",
        "qwen_prior",
        "medgemma",
        "medsiglip",
    ):
        lines.append(
            f"| {name} | {point[name]['macro_auroc']:.3f} | "
            f"{point[name]['macro_auprc']:.3f} |"
        )
    lines.extend(["", "## Paired new-Qwen differences", ""])
    for pair, values in point_differences.items():
        ci = bootstrap[pair]
        lines.append(
            f"- {pair}: AUROC {values['macro_auroc']:+.3f} "
            f"[{ci['macro_auroc']['lower_95']:+.3f}, "
            f"{ci['macro_auroc']['upper_95']:+.3f}]; AUPRC "
            f"{values['macro_auprc']:+.3f} "
            f"[{ci['macro_auprc']['lower_95']:+.3f}, "
            f"{ci['macro_auprc']['upper_95']:+.3f}]"
        )
    lines.append("")
    (args.output_dir / "followup_specialist_comparison.md").write_text(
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
