#!/usr/bin/env python3
"""Paired three-model comparison on the locked NIH formal test split."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import compare_formal_models as base


MODELS = [
    "medgemma_adapted",
    "medsiglip_linear_probe",
    "qwen3_vl_8b_binary_qlora",
]
PAIRS = {
    "medsiglip_minus_medgemma": (
        "medsiglip_linear_probe",
        "medgemma_adapted",
    ),
    "qwen_minus_medgemma": (
        "qwen3_vl_8b_binary_qlora",
        "medgemma_adapted",
    ),
    "qwen_minus_medsiglip": (
        "qwen3_vl_8b_binary_qlora",
        "medsiglip_linear_probe",
    ),
}
GLOBAL_METRICS = [
    "macro_auroc",
    "macro_auprc",
    "macro_f1",
    "exact_set_match",
    "mean_brier",
    "mean_ece_10_bin",
]
FINDING_METRICS = ["auroc", "auprc", "f1", "brier", "ece_10_bin"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--medgemma-root", type=Path, required=True)
    parser.add_argument("--medgemma-lock", type=Path, required=True)
    parser.add_argument("--medsiglip-root", type=Path, required=True)
    parser.add_argument("--medsiglip-lock", type=Path, required=True)
    parser.add_argument("--qwen-root", type=Path, required=True)
    parser.add_argument("--qwen-lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=380)
    return parser.parse_args()


def thresholds_from_lock(lock: dict, path: tuple[str, ...]) -> dict[str, float]:
    value = lock
    for key in path:
        value = value[key]
    return {
        finding: float(value[finding])
        for finding in base.FINDINGS
    }


def difference_bundle(
    first: dict,
    second: dict,
) -> dict:
    return {
        "global": {
            metric: float(first[metric] - second[metric])
            for metric in GLOBAL_METRICS
        },
        "per_finding": {
            finding: {
                metric: float(
                    first["per_finding"][finding][metric]
                    - second["per_finding"][finding][metric]
                )
                for metric in FINDING_METRICS
            }
            for finding in base.FINDINGS
        },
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
    samples = {
        pair: {
            "global": {metric: [] for metric in GLOBAL_METRICS},
            "per_finding": {
                finding: {metric: [] for metric in FINDING_METRICS}
                for finding in base.FINDINGS
            },
        }
        for pair in PAIRS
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
            model: base.metric_bundle(
                sampled_truth,
                scores[model][sampled_indices],
                thresholds[model],
            )
            for model in MODELS
        }
        for pair, (first, second) in PAIRS.items():
            delta = difference_bundle(bundles[first], bundles[second])
            for metric in GLOBAL_METRICS:
                samples[pair]["global"][metric].append(
                    delta["global"][metric]
                )
            for finding in base.FINDINGS:
                for metric in FINDING_METRICS:
                    samples[pair]["per_finding"][finding][metric].append(
                        delta["per_finding"][finding][metric]
                    )
    return {
        "method": "paired patient-block percentile bootstrap",
        "replicates": replicates,
        "seed": seed,
        "pairs": {
            pair: {
                "difference_direction": (
                    f"{PAIRS[pair][0]} minus {PAIRS[pair][1]}"
                ),
                "global": {
                    metric: base.interval(values)
                    for metric, values in sample["global"].items()
                },
                "per_finding": {
                    finding: {
                        metric: base.interval(values)
                        for metric, values in metrics.items()
                    }
                    for finding, metrics in sample[
                        "per_finding"
                    ].items()
                },
            }
            for pair, sample in samples.items()
        },
    }


def main() -> None:
    args = parse_args()
    rows = base.read_jsonl(args.manifest)
    if len(rows) != 25_596:
        raise ValueError("Formal manifest must contain exactly 25,596 images")
    image_ids = [row["image_index"] for row in rows]
    if len(set(image_ids)) != len(rows):
        raise ValueError("Formal manifest image IDs must be unique")
    truth = np.asarray(
        [
            [
                int(finding in set(row["target"]["findings"]))
                for finding in base.FINDINGS
            ]
            for row in rows
        ],
        dtype=np.uint8,
    )
    patient_ids = np.asarray(
        [str(row["patient_id"]) for row in rows],
        dtype=np.str_,
    )

    medgemma_lock = base.read_json(args.medgemma_lock)
    medsiglip_lock = base.read_json(args.medsiglip_lock)
    qwen_lock = base.read_json(args.qwen_lock)
    for name, lock in (
        ("MedGemma", medgemma_lock),
        ("MedSigLIP", medsiglip_lock),
        ("Qwen", qwen_lock),
    ):
        if not lock.get("formal_test_authorized"):
            raise ValueError(f"{name} formal lock did not pass")

    medgemma_score, medgemma_hashes = base.load_medgemma(
        args.medgemma_root,
        rows,
        args.num_shards,
    )
    embeddings, medsiglip_hashes = base.load_medsiglip_embeddings(
        args.medsiglip_root,
        rows,
        truth,
        args.num_shards,
    )
    medsiglip_score, probe_hash = base.score_medsiglip(
        embeddings,
        medsiglip_lock,
    )
    qwen_score, qwen_hashes = base.load_medgemma(
        args.qwen_root,
        rows,
        args.num_shards,
    )
    scores = {
        "medgemma_adapted": medgemma_score,
        "medsiglip_linear_probe": medsiglip_score,
        "qwen3_vl_8b_binary_qlora": qwen_score,
    }
    thresholds = {
        "medgemma_adapted": thresholds_from_lock(
            medgemma_lock,
            ("scoring_contract", "thresholds"),
        ),
        "medsiglip_linear_probe": thresholds_from_lock(
            medsiglip_lock,
            ("thresholds",),
        ),
        "qwen3_vl_8b_binary_qlora": thresholds_from_lock(
            qwen_lock,
            ("scoring_contract", "thresholds"),
        ),
    }
    metrics = {
        model: base.metric_bundle(truth, scores[model], thresholds[model])
        for model in MODELS
    }
    point_differences = {
        pair: difference_bundle(metrics[first], metrics[second])
        for pair, (first, second) in PAIRS.items()
    }
    correlations = {
        pair: {
            finding: float(
                spearmanr(
                    scores[first][:, index],
                    scores[second][:, index],
                ).statistic
            )
            for index, finding in enumerate(base.FINDINGS)
        }
        for pair, (first, second) in PAIRS.items()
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
        "findings": base.FINDINGS,
        "models": metrics,
        "point_differences": point_differences,
        "per_finding_score_spearman": correlations,
        "paired_bootstrap_95_ci": bootstrap,
        "checks": {
            "same_manifest_rows": True,
            "same_targets": True,
            "same_patient_blocks": True,
            "all_formal_locks_passed": True,
        },
        "artifacts": {
            "manifest": str(args.manifest),
            "manifest_sha256": base.sha256(args.manifest),
            "medgemma_lock_sha256": base.sha256(args.medgemma_lock),
            "medgemma_prediction_shards": medgemma_hashes,
            "medsiglip_lock_sha256": base.sha256(args.medsiglip_lock),
            "medsiglip_probe_sha256": probe_hash,
            "medsiglip_embedding_shards": medsiglip_hashes,
            "qwen_lock_sha256": base.sha256(args.qwen_lock),
            "qwen_prediction_shards": qwen_hashes,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    display = {
        "medgemma_adapted": "MedGemma",
        "medsiglip_linear_probe": "MedSigLIP",
        "qwen3_vl_8b_binary_qlora": "Qwen3-VL-8B",
    }
    lines = [
        "# Paired Three-Model Formal-Test Comparison",
        "",
        "All models use the same 25,596 ordered images. Confidence intervals "
        "use the same paired patient-block bootstrap samples.",
        "",
        "| Metric | MedGemma | MedSigLIP | Qwen3-VL-8B |",
        "|---|---:|---:|---:|",
    ]
    for metric in GLOBAL_METRICS:
        lines.append(
            f"| {metric} | {metrics['medgemma_adapted'][metric]:.3f} | "
            f"{metrics['medsiglip_linear_probe'][metric]:.3f} | "
            f"{metrics['qwen3_vl_8b_binary_qlora'][metric]:.3f} |"
        )
    for pair, (first, second) in PAIRS.items():
        lines.extend(
            [
                "",
                f"## {display[first]} minus {display[second]}",
                "",
                "| Metric | Difference | Paired 95% CI |",
                "|---|---:|---:|",
            ]
        )
        for metric in GLOBAL_METRICS:
            point = point_differences[pair]["global"][metric]
            ci = bootstrap["pairs"][pair]["global"][metric]
            lines.append(
                f"| {metric} | {point:+.3f} | "
                f"{ci['lower_95']:+.3f} to {ci['upper_95']:+.3f} |"
            )
        lines.extend(
            [
                "",
                "| Finding | AUROC difference | AUPRC difference |",
                "|---|---:|---:|",
            ]
        )
        for finding in base.FINDINGS:
            roc_point = point_differences[pair]["per_finding"][finding][
                "auroc"
            ]
            pr_point = point_differences[pair]["per_finding"][finding][
                "auprc"
            ]
            roc_ci = bootstrap["pairs"][pair]["per_finding"][finding][
                "auroc"
            ]
            pr_ci = bootstrap["pairs"][pair]["per_finding"][finding][
                "auprc"
            ]
            lines.append(
                f"| {finding} | {roc_point:+.3f} "
                f"({roc_ci['lower_95']:+.3f} to "
                f"{roc_ci['upper_95']:+.3f}) | "
                f"{pr_point:+.3f} "
                f"({pr_ci['lower_95']:+.3f} to "
                f"{pr_ci['upper_95']:+.3f}) |"
            )
    lines.extend(
        [
            "",
            "For Brier score and ECE, negative differences favor the first "
            "model. Metrics measure agreement with report-mined NIH labels, "
            "not diagnostic accuracy.",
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
