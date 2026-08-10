#!/usr/bin/env python3
"""Aggregate sharded formal-test predictions with patient-block bootstrap CIs."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


FINDINGS = [
    "atelectasis",
    "cardiomegaly",
    "effusion",
    "mass",
    "pneumothorax",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--lock-file", type=Path, required=True)
    parser.add_argument("--authorization-file", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--expected-examples", type=int, default=25_596)
    parser.add_argument(
        "--authorization-key",
        default="formal_test_authorized",
    )
    parser.add_argument(
        "--evaluation-split",
        default="official_test",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=380)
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


def expected_calibration_error(
    truth: np.ndarray,
    score: np.ndarray,
    bins: int = 10,
) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    value = 0.0
    for index in range(bins):
        upper = score <= edges[index + 1] if index == bins - 1 else score < edges[index + 1]
        mask = (score >= edges[index]) & upper
        if mask.any():
            value += (
                mask.mean()
                * abs(float(truth[mask].mean()) - float(score[mask].mean()))
            )
    return float(value)


def continuous_metrics(truth: np.ndarray, score: np.ndarray) -> dict:
    return {
        "auroc": float(roc_auc_score(truth, score)),
        "auprc": float(average_precision_score(truth, score)),
        "brier": float(brier_score_loss(truth, score)),
        "ece_10_bin": expected_calibration_error(truth, score),
    }


def threshold_metrics(
    truth: np.ndarray,
    score: np.ndarray,
    threshold: float,
) -> dict:
    predicted = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        truth,
        predicted,
        labels=[0, 1],
    ).ravel()
    return {
        "threshold": threshold,
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "precision": float(
            precision_score(truth, predicted, zero_division=0)
        ),
        "sensitivity": float(recall_score(truth, predicted, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "true_positive": int(tp),
        "false_positive": int(fp),
        "true_negative": int(tn),
        "false_negative": int(fn),
    }


def percentile_interval(values: list[float]) -> dict:
    return {
        "lower_95": float(np.percentile(values, 2.5)),
        "median": float(np.percentile(values, 50.0)),
        "upper_95": float(np.percentile(values, 97.5)),
    }


def bootstrap_intervals(
    truth: np.ndarray,
    score: np.ndarray,
    patient_ids: list[str],
    replicates: int,
    seed: int,
) -> dict:
    patient_to_indices = {}
    for index, patient_id in enumerate(patient_ids):
        patient_to_indices.setdefault(patient_id, []).append(index)
    patients = sorted(patient_to_indices)
    rng = np.random.default_rng(seed)
    macro_aurocs = []
    macro_auprcs = []
    per_finding = {
        finding: {"auroc": [], "auprc": []}
        for finding in FINDINGS
    }
    for _ in range(replicates):
        sampled = rng.choice(patients, size=len(patients), replace=True)
        indices = np.fromiter(
            (
                index
                for patient_id in sampled
                for index in patient_to_indices[patient_id]
            ),
            dtype=int,
        )
        replicate_aurocs = []
        replicate_auprcs = []
        for finding_index, finding in enumerate(FINDINGS):
            sampled_truth = truth[indices, finding_index]
            sampled_score = score[indices, finding_index]
            if len(np.unique(sampled_truth)) < 2:
                continue
            auroc = float(roc_auc_score(sampled_truth, sampled_score))
            auprc = float(average_precision_score(sampled_truth, sampled_score))
            per_finding[finding]["auroc"].append(auroc)
            per_finding[finding]["auprc"].append(auprc)
            replicate_aurocs.append(auroc)
            replicate_auprcs.append(auprc)
        macro_aurocs.append(mean(replicate_aurocs))
        macro_auprcs.append(mean(replicate_auprcs))
    return {
        "method": "patient-block percentile bootstrap",
        "replicates": replicates,
        "seed": seed,
        "macro_auroc": percentile_interval(macro_aurocs),
        "macro_auprc": percentile_interval(macro_auprcs),
        "per_finding": {
            finding: {
                metric: percentile_interval(values)
                for metric, values in metrics.items()
            }
            for finding, metrics in per_finding.items()
        },
    }


def main() -> None:
    args = parse_args()
    lock = read_json(args.lock_file)
    authorization_path = args.authorization_file or args.lock_file
    authorization = read_json(authorization_path)
    if not authorization.get(args.authorization_key):
        raise ValueError(
            f"Evaluation authorization did not pass: "
            f"{args.authorization_key}"
        )
    thresholds = lock["scoring_contract"]["thresholds"]
    manifest_rows = read_jsonl(args.manifest)
    manifest_by_name = {row["image_index"]: row for row in manifest_rows}
    if (
        len(manifest_rows) != args.expected_examples
        or len(manifest_by_name) != len(manifest_rows)
    ):
        raise ValueError(
            "Evaluation manifest must contain "
            f"{args.expected_examples:,} unique images"
        )

    predictions = []
    shard_hashes = {}
    for shard in range(args.num_shards):
        shard_dir = args.input_root / f"shard-{shard}"
        if not (shard_dir / "COMPLETE").is_file():
            raise FileNotFoundError(f"Incomplete shard: {shard}")
        path = shard_dir / "predictions.jsonl"
        predictions.extend(read_jsonl(path))
        shard_hashes[str(shard)] = sha256(path)
    prediction_by_name = {row["image_index"]: row for row in predictions}
    if (
        len(predictions) != args.expected_examples
        or set(prediction_by_name) != set(manifest_by_name)
    ):
        raise ValueError(
            "Sharded predictions do not exactly match the evaluation manifest"
        )

    ordered = [prediction_by_name[row["image_index"]] for row in manifest_rows]
    for manifest, prediction in zip(manifest_rows, ordered):
        if manifest["target"]["findings"] != prediction["target_findings"]:
            raise ValueError(f"Target mismatch for {manifest['image_index']}")

    truth = np.array(
        [
            [
                int(finding in prediction["target_findings"])
                for finding in FINDINGS
            ]
            for prediction in ordered
        ],
        dtype=int,
    )
    score = np.array(
        [
            [prediction["scores"][finding] for finding in FINDINGS]
            for prediction in ordered
        ],
        dtype=float,
    )
    if not np.isfinite(score).all():
        raise ValueError("Formal predictions contain non-finite scores")
    predicted = np.column_stack(
        [
            (score[:, index] >= thresholds[finding]).astype(int)
            for index, finding in enumerate(FINDINGS)
        ]
    )
    per_finding = {}
    for index, finding in enumerate(FINDINGS):
        per_finding[finding] = {
            "positives": int(truth[:, index].sum()),
            "prevalence": float(truth[:, index].mean()),
            **continuous_metrics(truth[:, index], score[:, index]),
            **threshold_metrics(
                truth[:, index],
                score[:, index],
                thresholds[finding],
            ),
        }

    bootstrap = bootstrap_intervals(
        truth,
        score,
        [row["patient_id"] for row in ordered],
        args.bootstrap_replicates,
        args.seed,
    )
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_name": args.model_name,
        "dataset": "NIH ChestX-ray14",
        "evaluation_split": args.evaluation_split,
        "official_test_split_used": args.evaluation_split == "official_test",
        "examples": len(ordered),
        "patients": len({row["patient_id"] for row in ordered}),
        "macro_auroc": mean(item["auroc"] for item in per_finding.values()),
        "macro_auprc": mean(item["auprc"] for item in per_finding.values()),
        "macro_f1": mean(item["f1"] for item in per_finding.values()),
        "exact_set_match": float(np.all(truth == predicted, axis=1).mean()),
        "mean_brier": mean(item["brier"] for item in per_finding.values()),
        "mean_ece_10_bin": mean(
            item["ece_10_bin"] for item in per_finding.values()
        ),
        "thresholds": thresholds,
        "per_finding": per_finding,
        "bootstrap_95_ci": bootstrap,
        "formal_lock_path": str(args.lock_file),
        "formal_lock_sha256": sha256(args.lock_file),
        "authorization_path": str(authorization_path),
        "authorization_sha256": sha256(authorization_path),
        "authorization_key": args.authorization_key,
        "manifest_path": str(args.manifest),
        "manifest_sha256": sha256(args.manifest),
        "prediction_shard_sha256": shard_hashes,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    errors = []
    for index, finding in enumerate(FINDINGS):
        threshold = thresholds[finding]
        finding_rows = []
        for row_index, prediction in enumerate(ordered):
            finding_rows.append(
                {
                    "finding": finding,
                    "image_index": prediction["image_index"],
                    "patient_id": prediction["patient_id"],
                    "score": float(score[row_index, index]),
                    "threshold": threshold,
                    "truth": int(truth[row_index, index]),
                    "predicted": int(predicted[row_index, index]),
                    "target_findings": prediction["target_findings"],
                }
            )
        false_positives = sorted(
            (
                row
                for row in finding_rows
                if row["truth"] == 0 and row["predicted"] == 1
            ),
            key=lambda row: row["score"],
            reverse=True,
        )[:25]
        false_negatives = sorted(
            (
                row
                for row in finding_rows
                if row["truth"] == 1 and row["predicted"] == 0
            ),
            key=lambda row: row["score"],
        )[:25]
        errors.extend(
            {"error_type": "false_positive", **row}
            for row in false_positives
        )
        errors.extend(
            {"error_type": "false_negative", **row}
            for row in false_negatives
        )
    with (args.output_dir / "error_cases.jsonl").open(
        "w",
        encoding="utf-8",
    ) as output:
        for row in errors:
            output.write(json.dumps(row, sort_keys=True) + "\n")

    lines = [
        f"# Formal NIH Test Results: {args.model_name}",
        "",
        f"- Images: {summary['examples']:,}",
        f"- Patients: {summary['patients']:,}",
        f"- Macro-AUROC: {summary['macro_auroc']:.3f}",
        f"- Macro-AUPRC: {summary['macro_auprc']:.3f}",
        f"- Macro-F1: {summary['macro_f1']:.3f}",
        f"- Exact-set match: {summary['exact_set_match']:.3f}",
        f"- Mean Brier score: {summary['mean_brier']:.3f}",
        f"- Mean 10-bin ECE: {summary['mean_ece_10_bin']:.3f}",
        "",
        "| Finding | AUROC | AUPRC | F1 | Sensitivity | Specificity |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for finding in FINDINGS:
        item = per_finding[finding]
        lines.append(
            f"| {finding} | {item['auroc']:.3f} | {item['auprc']:.3f} | "
            f"{item['f1']:.3f} | {item['sensitivity']:.3f} | "
            f"{item['specificity']:.3f} |"
        )
    lines.extend(
        [
            "",
            "Metrics measure agreement with report-mined NIH labels, not "
            "diagnostic accuracy.",
            "",
        ]
    )
    (args.output_dir / "results.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    (args.output_dir / "COMPLETE").write_text(
        summary["generated_at"] + "\n",
        encoding="utf-8",
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
