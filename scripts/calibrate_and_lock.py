#!/usr/bin/env python3
"""Calibrate thresholds, evaluate controls, and freeze the formal test contract."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.metrics import (
    average_precision_score,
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

REQUIRED_RUNS = [
    "adapted-real-standard",
    "adapted-shuffled-standard",
    "adapted-blank-standard",
    "adapted-real-clinical",
    "adapted-real-direct",
    "medgemma-zero-shot-real-standard",
    "qwen-zero-shot-real-standard",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--minimum-control-delta", type=float, default=0.01)
    parser.add_argument("--maximum-prompt-disagreement", type=float, default=0.25)
    parser.add_argument("--minimum-pair-mass", type=float, default=0.90)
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


def manifest_names(path: Path) -> set[str]:
    return {row["image_index"] for row in read_jsonl(path)}


def arrays(rows: list[dict], finding: str) -> tuple[np.ndarray, np.ndarray]:
    truth = np.array(
        [int(finding in row["target_findings"]) for row in rows],
        dtype=int,
    )
    score = np.array([row["scores"][finding] for row in rows], dtype=float)
    if not np.isfinite(score).all():
        raise ValueError(f"Non-finite scores for {finding}")
    return truth, score


def choose_threshold(truth: np.ndarray, score: np.ndarray) -> dict:
    candidates = sorted({0.0, 1.0, *score.tolist()})
    best = None
    for threshold in candidates:
        predicted = (score >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            truth,
            predicted,
            labels=[0, 1],
        ).ravel()
        sensitivity = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        result = {
            "threshold": float(threshold),
            "f1": float(f1_score(truth, predicted, zero_division=0)),
            "sensitivity": float(sensitivity),
            "specificity": float(specificity),
            "precision": float(
                precision_score(truth, predicted, zero_division=0)
            ),
        }
        key = (
            result["f1"],
            result["sensitivity"],
            result["specificity"],
            result["threshold"],
        )
        if best is None or key > best[0]:
            best = (key, result)
    assert best is not None
    return best[1]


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


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    predictions = {}
    input_hashes = {}
    for name in REQUIRED_RUNS:
        run_dir = args.input_root / name
        if not (run_dir / "COMPLETE").is_file():
            raise FileNotFoundError(f"Incomplete validation run: {name}")
        results[name] = read_json(run_dir / "results.json")
        predictions[name] = read_jsonl(run_dir / "predictions.jsonl")
        input_hashes[name] = {
            "results_sha256": sha256(run_dir / "results.json"),
            "predictions_sha256": sha256(run_dir / "predictions.jsonl"),
        }

    expected_names = manifest_names(args.validation_manifest)
    smoke_names = manifest_names(args.smoke_manifest)
    if expected_names & smoke_names:
        raise ValueError("Validation calibration set overlaps checkpoint smoke set")
    for name, rows in predictions.items():
        observed = {row["image_index"] for row in rows}
        if len(rows) != len(expected_names) or observed != expected_names:
            raise ValueError(f"Run {name} does not match the validation manifest")

    standard_rows = predictions["adapted-real-standard"]
    thresholds = {}
    calibrated = {}
    for finding in FINDINGS:
        truth, score = arrays(standard_rows, finding)
        thresholds[finding] = choose_threshold(truth, score)
        calibrated[finding] = {
            "auroc": float(roc_auc_score(truth, score)),
            "auprc": float(average_precision_score(truth, score)),
            **threshold_metrics(
                truth,
                score,
                thresholds[finding]["threshold"],
            ),
        }

    comparison_rows = []
    for name in REQUIRED_RUNS:
        metrics = results[name]["metrics"]
        comparison_rows.append(
            {
                "run": name,
                "examples": metrics["examples"],
                "macro_auroc": metrics["macro_auroc"],
                "macro_auprc": metrics["macro_auprc"],
                "macro_f1_at_0_5": metrics["macro_f1_at_0_5"],
                "mean_brier": metrics["mean_brier"],
                "mean_ece_10_bin": metrics["mean_ece_10_bin"],
                "mean_yes_no_pair_mass": metrics[
                    "mean_yes_no_pair_mass"
                ],
            }
        )

    base_metrics = results["adapted-real-standard"]["metrics"]
    control_deltas = {
        condition: {
            metric: (
                base_metrics[metric]
                - results[f"adapted-{condition}-standard"]["metrics"][metric]
            )
            for metric in ("macro_auroc", "macro_auprc")
        }
        for condition in ("shuffled", "blank")
    }

    by_name = {
        name: {row["image_index"]: row for row in rows}
        for name, rows in predictions.items()
    }
    prompt_rows = []
    for variant in ("clinical", "direct"):
        name = f"adapted-real-{variant}"
        for finding in FINDINGS:
            threshold = thresholds[finding]["threshold"]
            absolute_differences = []
            disagreements = []
            for image_index in sorted(expected_names):
                standard_score = by_name["adapted-real-standard"][image_index][
                    "scores"
                ][finding]
                variant_score = by_name[name][image_index]["scores"][finding]
                absolute_differences.append(abs(standard_score - variant_score))
                disagreements.append(
                    (standard_score >= threshold) != (variant_score >= threshold)
                )
            prompt_rows.append(
                {
                    "variant": variant,
                    "finding": finding,
                    "mean_absolute_score_difference": mean(
                        absolute_differences
                    ),
                    "binary_disagreement_rate": mean(disagreements),
                }
            )
    mean_prompt_disagreement = mean(
        row["binary_disagreement_rate"] for row in prompt_rows
    )

    checks = {
        "all_runs_match_validation_manifest": True,
        "calibration_set_disjoint_from_smoke": True,
        "yes_no_pair_mass": (
            base_metrics["mean_yes_no_pair_mass"] >= args.minimum_pair_mass
        ),
        "real_beats_shuffled_auprc": (
            control_deltas["shuffled"]["macro_auprc"]
            >= args.minimum_control_delta
        ),
        "real_beats_blank_auprc": (
            control_deltas["blank"]["macro_auprc"]
            >= args.minimum_control_delta
        ),
        "prompt_disagreement_within_guardrail": (
            mean_prompt_disagreement <= args.maximum_prompt_disagreement
        ),
    }
    passed = all(checks.values())

    lock = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "decision": "PASS" if passed else "FAIL",
        "formal_test_authorized": passed,
        "dataset": "NIH ChestX-ray14",
        "official_test_split_used": False,
        "selected_model": {
            "model": "google/medgemma-27b-it",
            "model_revision": results["adapted-real-standard"][
                "model_revision"
            ],
            "adapter_path": results["adapted-real-standard"]["adapter_path"],
            "checkpoint_step": 100,
            "quantization": "4-bit NF4 for evaluation",
        },
        "scoring_contract": {
            "method": "normalized next-token probability over exact YES and NO tokens",
            "prompt_variant": "standard",
            "prompt": (
                "Is {finding} present in this chest X-ray? "
                "Answer only YES or NO."
            ),
            "findings": FINDINGS,
            "threshold_rule": (
                "maximize validation F1; ties prefer sensitivity, then "
                "specificity, then the higher threshold"
            ),
            "thresholds": {
                finding: value["threshold"]
                for finding, value in thresholds.items()
            },
        },
        "validation_calibration": calibrated,
        "validation_model_and_control_results": {
            name: results[name]["metrics"] for name in REQUIRED_RUNS
        },
        "control_deltas": control_deltas,
        "prompt_robustness": {
            "mean_binary_disagreement_rate": mean_prompt_disagreement,
            "per_finding": prompt_rows,
        },
        "gates": {
            "minimum_control_delta": args.minimum_control_delta,
            "maximum_prompt_disagreement": args.maximum_prompt_disagreement,
            "minimum_pair_mass": args.minimum_pair_mass,
            "checks": checks,
        },
        "input_hashes": input_hashes,
        "manifests": {
            "smoke": str(args.smoke_manifest),
            "smoke_sha256": sha256(args.smoke_manifest),
            "validation": str(args.validation_manifest),
            "validation_sha256": sha256(args.validation_manifest),
        },
    }
    (args.output_dir / "formal_evaluation_lock.json").write_text(
        json.dumps(lock, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "thresholds.json").write_text(
        json.dumps(lock["scoring_contract"]["thresholds"], indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    write_csv(
        args.output_dir / "validation_comparison.csv",
        comparison_rows,
        [
            "run",
            "examples",
            "macro_auroc",
            "macro_auprc",
            "macro_f1_at_0_5",
            "mean_brier",
            "mean_ece_10_bin",
            "mean_yes_no_pair_mass",
        ],
    )
    write_csv(
        args.output_dir / "prompt_robustness.csv",
        prompt_rows,
        [
            "variant",
            "finding",
            "mean_absolute_score_difference",
            "binary_disagreement_rate",
        ],
    )

    lines = [
        "# Formal Evaluation Lock",
        "",
        f"Decision: **{lock['decision']}**",
        "",
        "The official NIH test split has not been used.",
        "",
        "## Validation comparison",
        "",
        "| Run | Macro-AUROC | Macro-AUPRC | Brier | ECE |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in comparison_rows:
        lines.append(
            f"| {row['run']} | {row['macro_auroc']:.3f} | "
            f"{row['macro_auprc']:.3f} | {row['mean_brier']:.3f} | "
            f"{row['mean_ece_10_bin']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Visual-evidence controls",
            "",
            (
                f"Real minus shuffled macro-AUPRC: "
                f"{control_deltas['shuffled']['macro_auprc']:+.3f}"
            ),
            (
                f"Real minus blank macro-AUPRC: "
                f"{control_deltas['blank']['macro_auprc']:+.3f}"
            ),
            (
                f"Mean thresholded prompt disagreement: "
                f"{mean_prompt_disagreement:.3f}"
            ),
            "",
            "## Locked thresholds",
            "",
        ]
    )
    for finding in FINDINGS:
        lines.append(
            f"- `{finding}`: {thresholds[finding]['threshold']:.6f}"
        )
    lines.extend(["", "## Gates", ""])
    for name, value in checks.items():
        lines.append(f"- {name}: {'PASS' if value else 'FAIL'}")
    lines.append("")
    (args.output_dir / "formal_evaluation_lock.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    if passed:
        (args.output_dir / "LOCKED").write_text(
            lock["generated_at"] + "\n",
            encoding="utf-8",
        )
    print("\n".join(lines))
    if not passed:
        raise SystemExit("Formal evaluation gate failed")


if __name__ == "__main__":
    main()
