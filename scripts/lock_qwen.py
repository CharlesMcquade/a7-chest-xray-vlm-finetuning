#!/usr/bin/env python3
"""Calibrate and lock the selected Qwen checkpoint before official test use."""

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
from sklearn.metrics import confusion_matrix, f1_score, precision_score


FINDINGS = [
    "atelectasis",
    "cardiomegaly",
    "effusion",
    "mass",
    "pneumothorax",
]
CONTROL_RUNS = [
    "shuffled-standard",
    "blank-standard",
    "real-clinical",
    "real-direct",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-selection", type=Path, required=True)
    parser.add_argument("--checkpoint-evaluation-root", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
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


def choose_threshold(truth: np.ndarray, score: np.ndarray) -> dict:
    best = None
    for threshold in sorted({0.0, 1.0, *score.tolist()}):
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


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {field: row.get(field) for field in fields}
            for row in rows
        )


def main() -> None:
    args = parse_args()
    selection = read_json(args.checkpoint_selection)
    selected = selection["selected_checkpoint"]
    step = int(selected["step"])
    run_dirs = {
        "real-standard": args.checkpoint_evaluation_root / f"step-{step}",
        **{
            name: args.control_root / name
            for name in CONTROL_RUNS
        },
    }
    manifest_rows = read_jsonl(args.validation_manifest)
    expected = {row["image_index"] for row in manifest_rows}
    if len(manifest_rows) != len(expected):
        raise ValueError("Validation manifest contains duplicate images")

    results = {}
    predictions = {}
    hashes = {}
    for name, run_dir in run_dirs.items():
        if not (run_dir / "COMPLETE").is_file():
            raise FileNotFoundError(f"Incomplete validation run: {name}")
        results_path = run_dir / "results.json"
        predictions_path = run_dir / "predictions.jsonl"
        results[name] = read_json(results_path)
        predictions[name] = read_jsonl(predictions_path)
        observed = [row["image_index"] for row in predictions[name]]
        if (
            len(observed) != len(set(observed))
            or len(observed) != len(manifest_rows)
            or set(observed) != expected
        ):
            raise ValueError(f"{name} does not exactly cover validation")
        hashes[name] = {
            "results_sha256": sha256(results_path),
            "predictions_sha256": sha256(predictions_path),
        }

    standard = predictions["real-standard"]
    thresholds = {}
    for finding in FINDINGS:
        truth = np.array(
            [int(finding in row["target_findings"]) for row in standard],
            dtype=int,
        )
        score = np.array(
            [row["scores"][finding] for row in standard],
            dtype=float,
        )
        if not np.isfinite(score).all():
            raise ValueError(f"Non-finite real-image scores for {finding}")
        thresholds[finding] = choose_threshold(truth, score)

    base_metrics = results["real-standard"]["metrics"]
    control_deltas = {
        condition: {
            metric: (
                base_metrics[metric]
                - results[f"{condition}-standard"]["metrics"][metric]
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
        for finding in FINDINGS:
            threshold = thresholds[finding]["threshold"]
            absolute_differences = []
            disagreements = []
            for image_index in sorted(expected):
                standard_score = by_name["real-standard"][image_index][
                    "scores"
                ][finding]
                variant_score = by_name[f"real-{variant}"][image_index][
                    "scores"
                ][finding]
                absolute_differences.append(abs(standard_score - variant_score))
                disagreements.append(
                    (standard_score >= threshold)
                    != (variant_score >= threshold)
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
    all_metrics_finite = all(
        math.isfinite(float(results[name]["metrics"][metric]))
        for name in run_dirs
        for metric in (
            "macro_auroc",
            "macro_auprc",
            "mean_yes_no_pair_mass",
        )
    )
    checks = {
        "exact_validation_coverage": True,
        "finite_scores_and_metrics": all_metrics_finite,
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
            "model": "Qwen/Qwen3-VL-8B-Instruct",
            "model_revision": results["real-standard"]["model_revision"],
            "adapter_path": results["real-standard"]["adapter_path"],
            "checkpoint_step": step,
            "quantization": "4-bit NF4 for evaluation",
        },
        "checkpoint_selection": str(args.checkpoint_selection),
        "checkpoint_selection_sha256": sha256(args.checkpoint_selection),
        "scoring_contract": {
            "method": (
                "normalized next-token probability over exact YES and NO tokens"
            ),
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
        "validation_metrics": {
            name: results[name]["metrics"]
            for name in run_dirs
        },
        "threshold_calibration": thresholds,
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
        "input_hashes": hashes,
        "validation_manifest": str(args.validation_manifest),
        "validation_manifest_sha256": sha256(args.validation_manifest),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "qwen_evaluation_lock.json").write_text(
        json.dumps(lock, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "qwen_thresholds.json").write_text(
        json.dumps(lock["scoring_contract"]["thresholds"], indent=2)
        + "\n",
        encoding="utf-8",
    )
    comparison_rows = [
        {
            "run": name,
            **{
                metric: results[name]["metrics"][metric]
                for metric in (
                    "examples",
                    "macro_auroc",
                    "macro_auprc",
                    "macro_f1_at_0_5",
                    "mean_brier",
                    "mean_ece_10_bin",
                    "mean_yes_no_pair_mass",
                )
            },
        }
        for name in run_dirs
    ]
    write_csv(
        args.output_dir / "qwen_validation_comparison.csv",
        comparison_rows,
        list(comparison_rows[0]),
    )
    write_csv(
        args.output_dir / "qwen_prompt_robustness.csv",
        prompt_rows,
        list(prompt_rows[0]),
    )
    lines = [
        "# Qwen Formal Evaluation Lock",
        "",
        f"Decision: **{lock['decision']}**",
        "",
        f"Selected checkpoint: `{step}`",
        "",
        (
            f"Real validation macro-AUROC/AUPRC: "
            f"{base_metrics['macro_auroc']:.3f}/"
            f"{base_metrics['macro_auprc']:.3f}"
        ),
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
        "## Gates",
        "",
    ]
    for name, value in checks.items():
        lines.append(f"- {name}: {'PASS' if value else 'FAIL'}")
    lines.append("")
    (args.output_dir / "qwen_evaluation_lock.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    if passed:
        (args.output_dir / "LOCKED").write_text(
            lock["generated_at"] + "\n",
            encoding="utf-8",
        )
    print(json.dumps(lock, indent=2, sort_keys=True))
    if not passed:
        raise SystemExit("Qwen formal evaluation gate failed")


if __name__ == "__main__":
    main()
