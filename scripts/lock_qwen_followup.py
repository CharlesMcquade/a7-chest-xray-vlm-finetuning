#!/usr/bin/env python3
"""Calibrate and lock the Qwen follow-up before confirmation evaluation."""

from __future__ import annotations

import argparse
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-selection", type=Path, required=True)
    parser.add_argument("--checkpoint-evaluation-root", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--calibration-run", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--confirmation-manifest", type=Path, required=True)
    parser.add_argument("--split-lock", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--minimum-pair-mass", type=float, default=0.99)
    parser.add_argument(
        "--minimum-finding-score-range",
        type=float,
        default=0.01,
    )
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
        while chunk := handle.read(1024 * 1024):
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


def validate_run(
    run_dir: Path,
    manifest_rows: list[dict],
    expected_adapter: str,
) -> tuple[dict, list[dict], dict]:
    for path in (
        run_dir / "COMPLETE",
        run_dir / "results.json",
        run_dir / "predictions.jsonl",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    results_path = run_dir / "results.json"
    predictions_path = run_dir / "predictions.jsonl"
    results = read_json(results_path)
    predictions = read_jsonl(predictions_path)
    expected = {row["image_index"] for row in manifest_rows}
    observed = [row["image_index"] for row in predictions]
    if (
        len(observed) != len(set(observed))
        or len(observed) != len(manifest_rows)
        or set(observed) != expected
    ):
        raise ValueError(f"Incorrect prediction coverage in {run_dir}")
    if results["adapter_path"] != expected_adapter:
        raise ValueError(f"Adapter mismatch in {run_dir}")
    for prediction in predictions:
        for value in prediction["scores"].values():
            if not math.isfinite(float(value)):
                raise ValueError(f"Non-finite score in {run_dir}")
    return (
        results,
        predictions,
        {
            "results_sha256": sha256(results_path),
            "predictions_sha256": sha256(predictions_path),
        },
    )


def main() -> None:
    args = parse_args()
    split_lock = read_json(args.split_lock)
    if split_lock.get("confirmation_predictions_generated"):
        raise ValueError("Confirmation predictions already exist")
    if int(split_lock.get("confirmation_look_count", -1)) != 0:
        raise ValueError("Confirmation look count is not zero")
    if sha256(args.protocol) != split_lock["protocol_sha256"]:
        raise ValueError("Protocol hash does not match the frozen split lock")
    confirmation_hash = sha256(args.confirmation_manifest)
    if (
        confirmation_hash
        != split_lock["manifest_sha256"]["confirmation_natural.jsonl"]
    ):
        raise ValueError("Confirmation manifest hash does not match split lock")

    selection = read_json(args.checkpoint_selection)
    selected = selection["selected_checkpoint"]
    step = int(selected["step"])
    expected_adapter = str(
        Path("/workspace/runs/qwen-followup-full-v1/checkpoints")
        / f"checkpoint-{step}"
    )
    if selected["adapter_path"] != expected_adapter:
        raise ValueError("Selected checkpoint has an unexpected adapter path")

    validation_manifest = read_jsonl(args.validation_manifest)
    calibration_manifest = read_jsonl(args.calibration_manifest)
    real_dir = args.checkpoint_evaluation_root / f"step-{step}"
    run_dirs = {
        "real": (real_dir, validation_manifest),
        "shuffled": (
            args.control_root / "shuffled",
            validation_manifest,
        ),
        "blank": (
            args.control_root / "blank",
            validation_manifest,
        ),
        "calibration": (args.calibration_run, calibration_manifest),
    }
    results = {}
    predictions = {}
    hashes = {}
    for name, (run_dir, manifest) in run_dirs.items():
        results[name], predictions[name], hashes[name] = validate_run(
            run_dir,
            manifest,
            expected_adapter,
        )

    calibration_predictions = predictions["calibration"]
    thresholds = {}
    for finding in FINDINGS:
        truth = np.asarray(
            [
                int(finding in row["target_findings"])
                for row in calibration_predictions
            ],
            dtype=int,
        )
        score = np.asarray(
            [row["scores"][finding] for row in calibration_predictions],
            dtype=float,
        )
        if len(np.unique(truth)) < 2:
            raise ValueError(
                f"Calibration cohort lacks both classes for {finding}"
            )
        thresholds[finding] = choose_threshold(truth, score)

    base_metrics = results["real"]["metrics"]
    control_deltas = {
        condition: {
            metric: (
                float(base_metrics[metric])
                - float(results[condition]["metrics"][metric])
            )
            for metric in ("macro_auroc", "macro_auprc")
        }
        for condition in ("shuffled", "blank")
    }
    finding_score_ranges = [
        max(float(value) for value in row["scores"].values())
        - min(float(value) for value in row["scores"].values())
        for row in predictions["real"]
    ]
    mean_finding_score_range = mean(finding_score_ranges)
    checks = {
        "validation_and_calibration_coverage_exact": True,
        "confirmation_manifest_still_unseen": True,
        "yes_no_pair_mass_at_least_0_99": (
            float(base_metrics["mean_yes_no_pair_mass"])
            >= args.minimum_pair_mass
        ),
        "real_auprc_exceeds_shuffled": (
            control_deltas["shuffled"]["macro_auprc"] > 0.0
        ),
        "real_auprc_exceeds_blank": (
            control_deltas["blank"]["macro_auprc"] > 0.0
        ),
        "finding_conditioning_changes_scores": (
            mean_finding_score_range
            >= args.minimum_finding_score_range
        ),
    }
    passed = all(checks.values())
    lock = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "decision": "PASS" if passed else "FAIL",
        "confirmation_authorized": passed,
        "formal_test_authorized": passed,
        "dataset": "NIH ChestX-ray14",
        "followup_protocol": "qwen-followup-v1",
        "official_test_split_used": False,
        "selected_model": {
            "model": "Qwen/Qwen3-VL-8B-Instruct",
            "model_revision": results["real"]["model_revision"],
            "adapter_path": expected_adapter,
            "checkpoint_step": step,
            "quantization": "4-bit NF4 for evaluation",
        },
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
                "maximize F1 on separate calibration cohort; ties prefer "
                "sensitivity, specificity, then higher threshold"
            ),
            "thresholds": {
                finding: value["threshold"]
                for finding, value in thresholds.items()
            },
        },
        "checkpoint_selection": str(args.checkpoint_selection),
        "checkpoint_selection_sha256": sha256(
            args.checkpoint_selection
        ),
        "validation_metrics": {
            name: results[name]["metrics"]
            for name in ("real", "shuffled", "blank")
        },
        "calibration_metrics": results["calibration"]["metrics"],
        "threshold_calibration": thresholds,
        "control_deltas": control_deltas,
        "finding_conditioning": {
            "mean_within_image_score_range": mean_finding_score_range,
            "minimum_required": args.minimum_finding_score_range,
        },
        "gates": {
            "minimum_pair_mass": args.minimum_pair_mass,
            "checks": checks,
        },
        "input_hashes": hashes,
        "protocol_path": str(args.protocol),
        "protocol_sha256": sha256(args.protocol),
        "split_lock_path": str(args.split_lock),
        "split_lock_sha256": sha256(args.split_lock),
        "validation_manifest": str(args.validation_manifest),
        "validation_manifest_sha256": sha256(args.validation_manifest),
        "calibration_manifest": str(args.calibration_manifest),
        "calibration_manifest_sha256": sha256(args.calibration_manifest),
        "confirmation_manifest": str(args.confirmation_manifest),
        "confirmation_manifest_sha256": confirmation_hash,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = args.output_dir / "qwen_followup_lock.json"
    lock_path.write_text(
        json.dumps(lock, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "qwen_followup_thresholds.json").write_text(
        json.dumps(lock["scoring_contract"]["thresholds"], indent=2)
        + "\n",
        encoding="utf-8",
    )
    if passed:
        (args.output_dir / "LOCKED").write_text(
            lock["generated_at"] + "\n",
            encoding="utf-8",
        )
    print(json.dumps(lock, indent=2, sort_keys=True))
    if not passed:
        raise SystemExit("Qwen follow-up evidence gate failed")


if __name__ == "__main__":
    main()
