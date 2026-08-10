#!/usr/bin/env python3
"""Paired comparison of the two locked NIH ChestX-ray14 formal-test models."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)


FINDINGS = [
    "atelectasis",
    "cardiomegaly",
    "effusion",
    "mass",
    "pneumothorax",
]
MODEL_ORDER = ["medgemma_adapted", "medsiglip_linear_probe"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--medgemma-root", type=Path, required=True)
    parser.add_argument("--medgemma-lock", type=Path, required=True)
    parser.add_argument("--medsiglip-root", type=Path, required=True)
    parser.add_argument("--medsiglip-lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=8)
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
        upper = (
            score <= edges[index + 1]
            if index == bins - 1
            else score < edges[index + 1]
        )
        mask = (score >= edges[index]) & upper
        if mask.any():
            value += (
                mask.mean()
                * abs(float(truth[mask].mean()) - float(score[mask].mean()))
            )
    return float(value)


def load_medgemma(
    root: Path,
    rows: list[dict],
    num_shards: int,
) -> tuple[np.ndarray, dict]:
    predictions = []
    hashes = {}
    for shard in range(num_shards):
        shard_dir = root / f"shard-{shard}"
        if not (shard_dir / "COMPLETE").is_file():
            raise FileNotFoundError(f"Incomplete MedGemma shard: {shard_dir}")
        path = shard_dir / "predictions.jsonl"
        predictions.extend(read_jsonl(path))
        hashes[str(shard)] = sha256(path)
    by_image = {row["image_index"]: row for row in predictions}
    expected = [row["image_index"] for row in rows]
    if len(predictions) != len(rows) or set(by_image) != set(expected):
        raise ValueError("MedGemma predictions do not match the formal manifest")
    ordered = [by_image[image] for image in expected]
    for manifest_row, prediction in zip(rows, ordered):
        if (
            str(manifest_row["patient_id"]) != str(prediction["patient_id"])
            or manifest_row["target"]["findings"]
            != prediction["target_findings"]
        ):
            raise ValueError(
                f"MedGemma row mismatch: {manifest_row['image_index']}"
            )
    score = np.asarray(
        [
            [prediction["scores"][finding] for finding in FINDINGS]
            for prediction in ordered
        ],
        dtype=float,
    )
    if not np.isfinite(score).all():
        raise ValueError("MedGemma scores contain non-finite values")
    return score, hashes


def load_medsiglip_embeddings(
    root: Path,
    rows: list[dict],
    truth: np.ndarray,
    num_shards: int,
) -> tuple[np.ndarray, dict]:
    parts = []
    hashes = {}
    for shard in range(num_shards):
        shard_dir = root / f"shard-{shard}"
        if not (shard_dir / "COMPLETE").is_file():
            raise FileNotFoundError(
                f"Incomplete MedSigLIP shard: {shard_dir}"
            )
        path = shard_dir / "embeddings.npz"
        with np.load(path, allow_pickle=False) as archive:
            parts.append({key: archive[key] for key in archive.files})
        hashes[str(shard)] = sha256(path)
    combined = {
        key: np.concatenate([part[key] for part in parts], axis=0)
        for key in (
            "embeddings",
            "image_index",
            "patient_id",
            "source_index",
            "targets",
        )
    }
    order = np.argsort(combined["source_index"])
    for key in combined:
        combined[key] = combined[key][order]
    if not np.array_equal(
        combined["source_index"],
        np.arange(len(rows)),
    ):
        raise ValueError("MedSigLIP indices do not cover the formal manifest")
    if not np.array_equal(
        combined["image_index"],
        np.asarray([row["image_index"] for row in rows], dtype=np.str_),
    ):
        raise ValueError("MedSigLIP image order does not match the manifest")
    if not np.array_equal(
        combined["patient_id"],
        np.asarray([str(row["patient_id"]) for row in rows], dtype=np.str_),
    ):
        raise ValueError("MedSigLIP patient IDs do not match the manifest")
    if not np.array_equal(combined["targets"], truth):
        raise ValueError("MedSigLIP targets do not match the manifest")
    if not np.isfinite(combined["embeddings"]).all():
        raise ValueError("MedSigLIP embeddings contain non-finite values")
    return combined["embeddings"], hashes


def score_medsiglip(
    embeddings: np.ndarray,
    lock: dict,
) -> tuple[np.ndarray, str]:
    artifact = Path(lock["artifacts"]["linear_probe"])
    if sha256(artifact) != lock["artifacts"]["linear_probe_sha256"]:
        raise ValueError("The locked MedSigLIP probe artifact changed")
    with np.load(artifact, allow_pickle=False) as archive:
        coefficients = archive["coefficients"]
        intercepts = archive["intercepts"]
        findings = archive["findings"].tolist()
    if findings != FINDINGS:
        raise ValueError("The MedSigLIP probe finding order changed")
    score = expit(embeddings @ coefficients.T + intercepts)
    if not np.isfinite(score).all():
        raise ValueError("MedSigLIP scores contain non-finite values")
    return score, sha256(artifact)


def metric_bundle(
    truth: np.ndarray,
    score: np.ndarray,
    thresholds: dict[str, float],
) -> dict:
    predicted = np.column_stack(
        [
            score[:, index] >= thresholds[finding]
            for index, finding in enumerate(FINDINGS)
        ]
    )
    per_finding = {}
    for index, finding in enumerate(FINDINGS):
        target = truth[:, index]
        values = score[:, index]
        per_finding[finding] = {
            "auroc": float(roc_auc_score(target, values)),
            "auprc": float(average_precision_score(target, values)),
            "f1": float(
                f1_score(target, predicted[:, index], zero_division=0)
            ),
            "brier": float(brier_score_loss(target, values)),
            "ece_10_bin": expected_calibration_error(target, values),
        }
    return {
        "macro_auroc": mean(
            item["auroc"] for item in per_finding.values()
        ),
        "macro_auprc": mean(
            item["auprc"] for item in per_finding.values()
        ),
        "macro_f1": mean(item["f1"] for item in per_finding.values()),
        "exact_set_match": float(np.all(truth == predicted, axis=1).mean()),
        "mean_brier": mean(
            item["brier"] for item in per_finding.values()
        ),
        "mean_ece_10_bin": mean(
            item["ece_10_bin"] for item in per_finding.values()
        ),
        "per_finding": per_finding,
    }


def interval(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    return {
        "lower_95": float(np.percentile(array, 2.5)),
        "median": float(np.percentile(array, 50.0)),
        "upper_95": float(np.percentile(array, 97.5)),
        "share_above_zero": float(np.mean(array > 0)),
    }


def paired_bootstrap(
    truth: np.ndarray,
    scores: dict[str, np.ndarray],
    thresholds: dict[str, dict[str, float]],
    patient_ids: np.ndarray,
    replicates: int,
    seed: int,
) -> dict:
    unique_patients = np.unique(patient_ids)
    patient_indices = {
        patient: np.flatnonzero(patient_ids == patient)
        for patient in unique_patients
    }
    global_metrics = [
        "macro_auroc",
        "macro_auprc",
        "macro_f1",
        "exact_set_match",
        "mean_brier",
        "mean_ece_10_bin",
    ]
    finding_metrics = ["auroc", "auprc", "f1", "brier", "ece_10_bin"]
    global_delta = {metric: [] for metric in global_metrics}
    finding_delta = {
        finding: {metric: [] for metric in finding_metrics}
        for finding in FINDINGS
    }
    rng = np.random.default_rng(seed)
    for _ in range(replicates):
        sampled_patients = rng.choice(
            unique_patients,
            size=len(unique_patients),
            replace=True,
        )
        sampled_indices = np.concatenate(
            [patient_indices[patient] for patient in sampled_patients]
        )
        sampled_truth = truth[sampled_indices]
        bundles = {
            model: metric_bundle(
                sampled_truth,
                scores[model][sampled_indices],
                thresholds[model],
            )
            for model in MODEL_ORDER
        }
        for metric in global_metrics:
            global_delta[metric].append(
                bundles["medsiglip_linear_probe"][metric]
                - bundles["medgemma_adapted"][metric]
            )
        for finding in FINDINGS:
            for metric in finding_metrics:
                finding_delta[finding][metric].append(
                    bundles["medsiglip_linear_probe"]["per_finding"][
                        finding
                    ][metric]
                    - bundles["medgemma_adapted"]["per_finding"][finding][
                        metric
                    ]
                )
    return {
        "method": "paired patient-block percentile bootstrap",
        "replicates": replicates,
        "seed": seed,
        "difference_direction": (
            "medsiglip_linear_probe minus medgemma_adapted"
        ),
        "global": {
            metric: interval(values)
            for metric, values in global_delta.items()
        },
        "per_finding": {
            finding: {
                metric: interval(values)
                for metric, values in metrics.items()
            }
            for finding, metrics in finding_delta.items()
        },
    }


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.manifest)
    if len(rows) != 25_596:
        raise ValueError("Formal manifest must contain exactly 25,596 images")
    image_ids = [row["image_index"] for row in rows]
    if len(set(image_ids)) != len(rows):
        raise ValueError("Formal manifest image IDs must be unique")
    truth = np.asarray(
        [
            [
                int(finding in set(row["target"]["findings"]))
                for finding in FINDINGS
            ]
            for row in rows
        ],
        dtype=np.uint8,
    )
    patient_ids = np.asarray(
        [str(row["patient_id"]) for row in rows],
        dtype=np.str_,
    )

    medgemma_lock = read_json(args.medgemma_lock)
    medsiglip_lock = read_json(args.medsiglip_lock)
    if not medgemma_lock.get("formal_test_authorized"):
        raise ValueError("MedGemma formal lock did not pass")
    if not medsiglip_lock.get("formal_test_authorized"):
        raise ValueError("MedSigLIP formal lock did not pass")
    if medsiglip_lock.get("official_test_split_used"):
        raise ValueError("MedSigLIP lock unexpectedly reports prior test use")

    medgemma_score, medgemma_hashes = load_medgemma(
        args.medgemma_root,
        rows,
        args.num_shards,
    )
    embeddings, medsiglip_hashes = load_medsiglip_embeddings(
        args.medsiglip_root,
        rows,
        truth,
        args.num_shards,
    )
    medsiglip_score, probe_hash = score_medsiglip(
        embeddings,
        medsiglip_lock,
    )
    scores = {
        "medgemma_adapted": medgemma_score,
        "medsiglip_linear_probe": medsiglip_score,
    }
    thresholds = {
        "medgemma_adapted": {
            finding: float(
                medgemma_lock["scoring_contract"]["thresholds"][finding]
            )
            for finding in FINDINGS
        },
        "medsiglip_linear_probe": {
            finding: float(medsiglip_lock["thresholds"][finding])
            for finding in FINDINGS
        },
    }
    metrics = {
        model: metric_bundle(truth, score, thresholds[model])
        for model, score in scores.items()
    }
    point_delta = {
        metric: (
            metrics["medsiglip_linear_probe"][metric]
            - metrics["medgemma_adapted"][metric]
        )
        for metric in (
            "macro_auroc",
            "macro_auprc",
            "macro_f1",
            "exact_set_match",
            "mean_brier",
            "mean_ece_10_bin",
        )
    }
    per_finding_delta = {
        finding: {
            metric: (
                metrics["medsiglip_linear_probe"]["per_finding"][finding][
                    metric
                ]
                - metrics["medgemma_adapted"]["per_finding"][finding][metric]
            )
            for metric in ("auroc", "auprc", "f1", "brier", "ece_10_bin")
        }
        for finding in FINDINGS
    }
    correlations = {
        finding: float(
            spearmanr(
                medgemma_score[:, index],
                medsiglip_score[:, index],
            ).statistic
        )
        for index, finding in enumerate(FINDINGS)
    }
    bootstrap = paired_bootstrap(
        truth,
        scores,
        thresholds,
        patient_ids,
        args.bootstrap_replicates,
        args.seed,
    )

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "NIH ChestX-ray14 official test split",
        "examples": len(rows),
        "patients": len(set(patient_ids.tolist())),
        "findings": FINDINGS,
        "models": metrics,
        "point_delta_medsiglip_minus_medgemma": point_delta,
        "per_finding_point_delta_medsiglip_minus_medgemma": (
            per_finding_delta
        ),
        "per_finding_score_spearman": correlations,
        "paired_bootstrap_95_ci": bootstrap,
        "checks": {
            "same_manifest_rows": True,
            "same_targets": True,
            "same_patient_blocks": True,
            "medgemma_formal_lock_passed": True,
            "medsiglip_formal_lock_passed": True,
            "medsiglip_lock_created_without_test_labels": True,
        },
        "artifacts": {
            "manifest": str(args.manifest),
            "manifest_sha256": sha256(args.manifest),
            "medgemma_lock": str(args.medgemma_lock),
            "medgemma_lock_sha256": sha256(args.medgemma_lock),
            "medgemma_prediction_shards": medgemma_hashes,
            "medsiglip_lock": str(args.medsiglip_lock),
            "medsiglip_lock_sha256": sha256(args.medsiglip_lock),
            "medsiglip_probe_sha256": probe_hash,
            "medsiglip_embedding_shards": medsiglip_hashes,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Paired Formal-Test Model Comparison",
        "",
        "All differences are MedSigLIP linear probe minus adapted MedGemma. "
        "Confidence intervals use paired patient-block bootstrap resampling.",
        "",
        "| Metric | MedGemma | MedSigLIP | Difference (95% CI) |",
        "|---|---:|---:|---:|",
    ]
    for metric in (
        "macro_auroc",
        "macro_auprc",
        "macro_f1",
        "exact_set_match",
        "mean_brier",
        "mean_ece_10_bin",
    ):
        ci = bootstrap["global"][metric]
        lines.append(
            f"| {metric} | {metrics['medgemma_adapted'][metric]:.3f} | "
            f"{metrics['medsiglip_linear_probe'][metric]:.3f} | "
            f"{point_delta[metric]:+.3f} "
            f"({ci['lower_95']:+.3f} to {ci['upper_95']:+.3f}) |"
        )
    lines.extend(
        [
            "",
            "## Per-finding discrimination differences",
            "",
            "| Finding | AUROC difference (95% CI) | "
            "AUPRC difference (95% CI) | Score rank correlation |",
            "|---|---:|---:|---:|",
        ]
    )
    for finding in FINDINGS:
        roc_ci = bootstrap["per_finding"][finding]["auroc"]
        pr_ci = bootstrap["per_finding"][finding]["auprc"]
        lines.append(
            f"| {finding} | {per_finding_delta[finding]['auroc']:+.3f} "
            f"({roc_ci['lower_95']:+.3f} to "
            f"{roc_ci['upper_95']:+.3f}) | "
            f"{per_finding_delta[finding]['auprc']:+.3f} "
            f"({pr_ci['lower_95']:+.3f} to "
            f"{pr_ci['upper_95']:+.3f}) | "
            f"{correlations[finding]:.3f} |"
        )
    lines.extend(
        [
            "",
            "Negative Brier/ECE differences favor MedSigLIP. Metrics measure "
            "agreement with report-mined NIH labels, not diagnostic accuracy.",
            "",
        ]
    )
    (args.output_dir / "results.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    (args.output_dir / "COMPLETE").write_text(
        result["generated_at"] + "\n",
        encoding="utf-8",
    )
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
