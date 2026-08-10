#!/usr/bin/env python3
"""Evaluate the locked MedSigLIP linear probe on the official NIH test split."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.special import expit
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
    parser.add_argument("--test-root", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--lock-file", type=Path, required=True)
    parser.add_argument("--authorization-file", type=Path)
    parser.add_argument(
        "--authorization-key",
        default="formal_test_authorized",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--expected-examples", type=int, default=25_596)
    parser.add_argument("--evaluation-split", default="official_test")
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


def load_embeddings(root: Path, num_shards: int) -> tuple[dict, dict]:
    parts = []
    hashes = {}
    for shard in range(num_shards):
        shard_dir = root / f"shard-{shard}"
        if not (shard_dir / "COMPLETE").is_file():
            raise FileNotFoundError(f"Incomplete embedding shard: {shard_dir}")
        path = shard_dir / "embeddings.npz"
        with np.load(path, allow_pickle=False) as archive:
            parts.append({key: archive[key] for key in archive.files})
        hashes[str(shard)] = sha256(path)
    combined = {
        key: np.concatenate([part[key] for part in parts], axis=0)
        for key in ("embeddings", "image_index", "patient_id", "source_index", "targets")
    }
    order = np.argsort(combined["source_index"])
    for key in combined:
        combined[key] = combined[key][order]
    return combined, hashes


def verify_against_manifest(
    data: dict,
    manifest_path: Path,
    expected_examples: int,
) -> list[dict]:
    rows = read_jsonl(manifest_path)
    expected_images = np.asarray(
        [row["image_index"] for row in rows],
        dtype=np.str_,
    )
    expected_patients = np.asarray(
        [str(row["patient_id"]) for row in rows],
        dtype=np.str_,
    )
    expected_targets = np.asarray(
        [
            [
                int(finding in set(row["target"]["findings"]))
                for finding in FINDINGS
            ]
            for row in rows
        ],
        dtype=np.uint8,
    )
    if len(rows) != expected_examples:
        raise ValueError(
            f"Evaluation manifest must contain {expected_examples:,} images"
        )
    if not np.array_equal(data["source_index"], np.arange(len(rows))):
        raise ValueError("Embedding indices do not cover the formal manifest")
    if not np.array_equal(data["image_index"], expected_images):
        raise ValueError("Embedding image order does not match the manifest")
    if not np.array_equal(data["patient_id"], expected_patients):
        raise ValueError("Embedding patient IDs do not match the manifest")
    if not np.array_equal(data["targets"], expected_targets):
        raise ValueError("Embedding targets do not match the manifest")
    if not np.isfinite(data["embeddings"]).all():
        raise ValueError("Embedding matrix contains non-finite values")
    return rows


def expected_calibration_error(
    truth: np.ndarray,
    score: np.ndarray,
    bins: int = 10,
) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    value = 0.0
    for index in range(bins):
        if index == bins - 1:
            upper = score <= edges[index + 1]
        else:
            upper = score < edges[index + 1]
        mask = (score >= edges[index]) & upper
        if mask.any():
            value += (
                mask.mean()
                * abs(float(truth[mask].mean()) - float(score[mask].mean()))
            )
    return float(value)


def finding_metrics(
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
        "auroc": float(roc_auc_score(truth, score)),
        "auprc": float(average_precision_score(truth, score)),
        "brier": float(brier_score_loss(truth, score)),
        "ece_10_bin": expected_calibration_error(truth, score),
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
    patient_ids: np.ndarray,
    replicates: int,
    seed: int,
) -> dict:
    patient_to_indices = {}
    for index, patient_id in enumerate(patient_ids):
        patient_to_indices.setdefault(str(patient_id), []).append(index)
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
            auprc = float(
                average_precision_score(sampled_truth, sampled_score)
            )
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


def select_errors(
    rows: list[dict],
    truth: np.ndarray,
    score: np.ndarray,
    thresholds: dict[str, float],
    limit: int = 25,
) -> list[dict]:
    errors = []
    for finding_index, finding in enumerate(FINDINGS):
        predicted = score[:, finding_index] >= thresholds[finding]
        false_positive = np.flatnonzero(
            (truth[:, finding_index] == 0) & predicted
        )
        false_negative = np.flatnonzero(
            (truth[:, finding_index] == 1) & ~predicted
        )
        false_positive = sorted(
            false_positive,
            key=lambda index: score[index, finding_index],
            reverse=True,
        )[:limit]
        false_negative = sorted(
            false_negative,
            key=lambda index: score[index, finding_index],
        )[:limit]
        for error_type, indices in (
            ("false_positive", false_positive),
            ("false_negative", false_negative),
        ):
            for index in indices:
                errors.append(
                    {
                        "finding": finding,
                        "error_type": error_type,
                        "image_index": rows[index]["image_index"],
                        "patient_id": str(rows[index]["patient_id"]),
                        "score": float(score[index, finding_index]),
                        "threshold": thresholds[finding],
                        "target_findings": rows[index]["target"]["findings"],
                    }
                )
    return errors


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock = read_json(args.lock_file)
    if not lock.get("formal_test_authorized"):
        raise ValueError("MedSigLIP formal evaluation lock did not pass")
    if lock.get("official_test_split_used"):
        raise ValueError("Probe lock unexpectedly reports prior test use")
    authorization_path = args.authorization_file or args.lock_file
    authorization = read_json(authorization_path)
    if not authorization.get(args.authorization_key):
        raise ValueError(
            f"Evaluation authorization did not pass: "
            f"{args.authorization_key}"
        )

    model_path = Path(lock["artifacts"]["linear_probe"])
    if sha256(model_path) != lock["artifacts"]["linear_probe_sha256"]:
        raise ValueError("Locked linear-probe artifact hash changed")
    with np.load(model_path, allow_pickle=False) as archive:
        coefficients = archive["coefficients"]
        intercepts = archive["intercepts"]
        findings = archive["findings"].tolist()
    if findings != FINDINGS:
        raise ValueError("Locked finding order changed")

    test, shard_hashes = load_embeddings(args.test_root, args.num_shards)
    rows = verify_against_manifest(
        test,
        args.test_manifest,
        args.expected_examples,
    )
    scores = expit(test["embeddings"] @ coefficients.T + intercepts)
    if not np.isfinite(scores).all():
        raise ValueError("Probe produced non-finite test scores")
    thresholds = {
        finding: float(lock["thresholds"][finding])
        for finding in FINDINGS
    }
    per_finding = {
        finding: finding_metrics(
            test["targets"][:, index],
            scores[:, index],
            thresholds[finding],
        )
        for index, finding in enumerate(FINDINGS)
    }
    predicted = np.stack(
        [
            scores[:, index] >= thresholds[finding]
            for index, finding in enumerate(FINDINGS)
        ],
        axis=1,
    )
    bootstrap = bootstrap_intervals(
        test["targets"],
        scores,
        test["patient_id"],
        args.bootstrap_replicates,
        args.seed,
    )
    generated_at = datetime.now(timezone.utc).isoformat()
    result = {
        "generated_at": generated_at,
        "dataset": "NIH ChestX-ray14",
        "evaluation_split": args.evaluation_split,
        "examples": len(rows),
        "patients": len(set(test["patient_id"].tolist())),
        "model": lock["model"],
        "official_test_split_used": args.evaluation_split == "official_test",
        "findings": FINDINGS,
        "macro_auroc": mean(
            value["auroc"] for value in per_finding.values()
        ),
        "macro_auprc": mean(
            value["auprc"] for value in per_finding.values()
        ),
        "macro_f1": mean(value["f1"] for value in per_finding.values()),
        "exact_set_match": float(
            np.all(test["targets"] == predicted, axis=1).mean()
        ),
        "mean_brier": mean(
            value["brier"] for value in per_finding.values()
        ),
        "mean_ece_10_bin": mean(
            value["ece_10_bin"] for value in per_finding.values()
        ),
        "per_finding": per_finding,
        "bootstrap_95_ci": bootstrap,
        "artifacts": {
            "probe_lock": str(args.lock_file),
            "probe_lock_sha256": sha256(args.lock_file),
            "authorization_file": str(authorization_path),
            "authorization_sha256": sha256(authorization_path),
            "authorization_key": args.authorization_key,
            "test_manifest": str(args.test_manifest),
            "test_manifest_sha256": sha256(args.test_manifest),
            "test_embedding_shards": shard_hashes,
        },
    }
    result_path = args.output_dir / "results.json"
    result_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (args.output_dir / "predictions.jsonl").open(
        "w",
        encoding="utf-8",
    ) as handle:
        for index, row in enumerate(rows):
            handle.write(
                json.dumps(
                    {
                        "image_index": row["image_index"],
                        "patient_id": str(row["patient_id"]),
                        "target_findings": row["target"]["findings"],
                        "scores": {
                            finding: float(scores[index, finding_index])
                            for finding_index, finding in enumerate(FINDINGS)
                        },
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    errors = select_errors(
        rows,
        test["targets"],
        scores,
        thresholds,
    )
    with (args.output_dir / "error_cases.jsonl").open(
        "w",
        encoding="utf-8",
    ) as handle:
        for row in errors:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    lines = [
        "# MedSigLIP Linear-Probe Formal Test",
        "",
        f"NIH ChestX-ray14 {args.evaluation_split}: "
        f"{len(rows):,} images from {result['patients']:,} patients.",
        "",
        "## Primary metrics",
        "",
        f"- Macro-AUROC: {result['macro_auroc']:.3f} "
        f"(95% CI {bootstrap['macro_auroc']['lower_95']:.3f}-"
        f"{bootstrap['macro_auroc']['upper_95']:.3f})",
        f"- Macro-AUPRC: {result['macro_auprc']:.3f} "
        f"(95% CI {bootstrap['macro_auprc']['lower_95']:.3f}-"
        f"{bootstrap['macro_auprc']['upper_95']:.3f})",
        f"- Macro-F1: {result['macro_f1']:.3f}",
        f"- Exact set match: {result['exact_set_match']:.3f}",
        f"- Mean Brier score: {result['mean_brier']:.3f}",
        f"- Mean 10-bin ECE: {result['mean_ece_10_bin']:.3f}",
        "",
        "## Per-finding results",
        "",
        "| Finding | AUROC | AUPRC | F1 | Sensitivity | Specificity |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for finding in FINDINGS:
        value = per_finding[finding]
        lines.append(
            f"| {finding} | {value['auroc']:.3f} | "
            f"{value['auprc']:.3f} | {value['f1']:.3f} | "
            f"{value['sensitivity']:.3f} | "
            f"{value['specificity']:.3f} |"
        )
    lines.append("")
    (args.output_dir / "results.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    (args.output_dir / "COMPLETE").write_text(
        generated_at + "\n",
        encoding="utf-8",
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
