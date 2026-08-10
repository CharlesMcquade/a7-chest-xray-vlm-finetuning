#!/usr/bin/env python3
"""Aggregate thresholded error patterns for the three locked formal models."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import compare_formal_models as base
import compare_formal_models_three as three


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
    return parser.parse_args()


def complexity_stratum(row: dict) -> str:
    selected = len(row["target"]["findings"])
    all_findings = set(row["all_dataset_findings"])
    if selected == 0 and all_findings == {"No Finding"}:
        return "original_no_finding"
    if selected == 0:
        return "other_findings_only"
    if selected == 1:
        return "one_target_finding"
    return "multiple_target_findings"


def confusion(target: np.ndarray, predicted: np.ndarray) -> dict:
    tp = int(np.sum((target == 1) & (predicted == 1)))
    fp = int(np.sum((target == 0) & (predicted == 1)))
    fn = int(np.sum((target == 1) & (predicted == 0)))
    tn = int(np.sum((target == 0) & (predicted == 0)))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "predicted_positive": tp + fp,
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "sensitivity": float(tp / (tp + fn)) if tp + fn else 0.0,
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
    }


def main() -> None:
    args = parse_args()
    rows = base.read_jsonl(args.manifest)
    if len(rows) != 25_596:
        raise ValueError("Formal manifest must contain exactly 25,596 images")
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
    medgemma_lock = base.read_json(args.medgemma_lock)
    medsiglip_lock = base.read_json(args.medsiglip_lock)
    qwen_lock = base.read_json(args.qwen_lock)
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
        "medgemma_adapted": three.thresholds_from_lock(
            medgemma_lock,
            ("scoring_contract", "thresholds"),
        ),
        "medsiglip_linear_probe": three.thresholds_from_lock(
            medsiglip_lock,
            ("thresholds",),
        ),
        "qwen3_vl_8b_binary_qlora": three.thresholds_from_lock(
            qwen_lock,
            ("scoring_contract", "thresholds"),
        ),
    }
    predicted = {
        model: np.column_stack(
            [
                score[:, index] >= thresholds[model][finding]
                for index, finding in enumerate(base.FINDINGS)
            ]
        )
        for model, score in scores.items()
    }

    per_finding = {}
    for index, finding in enumerate(base.FINDINGS):
        entry = {
            "label_positive": int(truth[:, index].sum()),
            "models": {
                model: confusion(truth[:, index], values[:, index])
                for model, values in predicted.items()
            },
            "correctness_patterns": {},
        }
        correct = {
            model: values[:, index] == truth[:, index]
            for model, values in predicted.items()
        }
        for mask_value in range(8):
            name = "_".join(
                f"{model}={'correct' if mask_value & (1 << offset) else 'wrong'}"
                for offset, model in enumerate(three.MODELS)
            )
            mask = np.ones(len(rows), dtype=bool)
            for offset, model in enumerate(three.MODELS):
                wanted = bool(mask_value & (1 << offset))
                mask &= correct[model] == wanted
            entry["correctness_patterns"][name] = int(mask.sum())
        per_finding[finding] = entry

    strata = {}
    stratum_values = np.asarray(
        [complexity_stratum(row) for row in rows],
        dtype=np.str_,
    )
    for stratum in sorted(set(stratum_values.tolist())):
        mask = stratum_values == stratum
        strata[stratum] = {
            "examples": int(mask.sum()),
            "models": {
                model: {
                    "exact_set_match": float(
                        np.all(values[mask] == truth[mask], axis=1).mean()
                    ),
                    "hamming_accuracy": float(
                        (values[mask] == truth[mask]).mean()
                    ),
                    "mean_predicted_findings": float(
                        values[mask].sum(axis=1).mean()
                    ),
                }
                for model, values in predicted.items()
            },
        }

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "NIH ChestX-ray14 official test split",
        "examples": len(rows),
        "findings": base.FINDINGS,
        "per_finding": per_finding,
        "complexity_strata": strata,
        "limitations": [
            "Reference labels are report-mined rather than radiologist-adjudicated.",
            "Thresholded metrics depend on validation-selected thresholds.",
            "Counts describe label agreement and are not confirmed diagnostic errors.",
        ],
        "artifacts": {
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
        "qwen3_vl_8b_binary_qlora": "Qwen",
    }
    lines = [
        "# Three-Model Formal-Test Error Patterns",
        "",
        "Counts use validation-selected thresholds and report-mined NIH "
        "labels. They are agreement errors, not confirmed diagnostic errors.",
        "",
        "## Per-finding predicted positives",
        "",
        "| Finding | Label + | MedGemma pred + | MedSigLIP pred + | Qwen pred + |",
        "|---|---:|---:|---:|---:|",
    ]
    for finding, entry in per_finding.items():
        lines.append(
            f"| {finding} | {entry['label_positive']:,} | "
            f"{entry['models']['medgemma_adapted']['predicted_positive']:,} | "
            f"{entry['models']['medsiglip_linear_probe']['predicted_positive']:,} | "
            f"{entry['models']['qwen3_vl_8b_binary_qlora']['predicted_positive']:,} |"
        )
    lines.extend(
        [
            "",
            "## Five-label complexity strata",
            "",
            "| Stratum | N | Model | Exact set match | Hamming accuracy | "
            "Mean predicted findings |",
            "|---|---:|---|---:|---:|---:|",
        ]
    )
    for stratum, entry in strata.items():
        for model in three.MODELS:
            item = entry["models"][model]
            lines.append(
                f"| {stratum} | {entry['examples']:,} | {display[model]} | "
                f"{item['exact_set_match']:.3f} | "
                f"{item['hamming_accuracy']:.3f} | "
                f"{item['mean_predicted_findings']:.3f} |"
            )
    lines.append("")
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
