#!/usr/bin/env python3
"""Validation-only data-scaling analysis for the locked MedSigLIP probe."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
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
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--validation-root", type=Path, required=True)
    parser.add_argument("--lock-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument(
        "--target-size",
        type=int,
        action="append",
        required=True,
    )
    parser.add_argument(
        "--seed",
        type=int,
        action="append",
        required=True,
    )
    return parser.parse_args()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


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
    return combined, hashes


def patient_group_sample(
    patient_ids: np.ndarray,
    target_size: int,
    seed: int,
) -> np.ndarray:
    if target_size >= len(patient_ids):
        return np.arange(len(patient_ids))
    unique_patients = np.unique(patient_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_patients)
    selected = []
    for patient in unique_patients:
        selected.extend(np.flatnonzero(patient_ids == patient).tolist())
        if len(selected) >= target_size:
            break
    return np.asarray(sorted(selected), dtype=int)


def fit_and_score(
    train: dict,
    validation: dict,
    indices: np.ndarray,
    c_value: float,
    seed: int,
) -> dict:
    score_columns = []
    per_finding = {}
    for finding_index, finding in enumerate(FINDINGS):
        target = train["targets"][indices, finding_index]
        if np.unique(target).size != 2:
            raise ValueError(
                f"Training subset lacks both classes for {finding}"
            )
        model = LogisticRegression(
            C=c_value,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=2_000,
            random_state=seed,
        )
        model.fit(train["embeddings"][indices], target)
        score = expit(
            validation["embeddings"] @ model.coef_[0] + model.intercept_[0]
        )
        validation_target = validation["targets"][:, finding_index]
        item = {
            "auroc": float(roc_auc_score(validation_target, score)),
            "auprc": float(
                average_precision_score(validation_target, score)
            ),
        }
        per_finding[finding] = item
        score_columns.append(score)
    return {
        "macro_auroc": mean(
            item["auroc"] for item in per_finding.values()
        ),
        "macro_auprc": mean(
            item["auprc"] for item in per_finding.values()
        ),
        "per_finding": per_finding,
        "scores_finite": bool(
            np.isfinite(np.column_stack(score_columns)).all()
        ),
    }


def summarize(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(array)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
    }


def main() -> None:
    args = parse_args()
    train, train_hashes = load_embeddings(
        args.train_root,
        args.num_shards,
    )
    validation, validation_hashes = load_embeddings(
        args.validation_root,
        args.num_shards,
    )
    if set(train["patient_id"]) & set(validation["patient_id"]):
        raise ValueError("Train and validation patient sets overlap")
    lock = read_json(args.lock_file)
    if not lock.get("formal_test_authorized"):
        raise ValueError("MedSigLIP probe lock did not pass")
    c_value = float(lock["model"]["selected_C"])

    repeats = []
    for target_size in sorted(set(args.target_size)):
        for seed in sorted(set(args.seed)):
            indices = patient_group_sample(
                train["patient_id"],
                target_size,
                seed,
            )
            metrics = fit_and_score(
                train,
                validation,
                indices,
                c_value,
                seed,
            )
            repeats.append(
                {
                    "target_images": target_size,
                    "actual_images": int(len(indices)),
                    "patients": int(
                        len(set(train["patient_id"][indices].tolist()))
                    ),
                    "seed": seed,
                    **metrics,
                }
            )

    summary = {}
    for target_size in sorted(set(args.target_size)):
        rows = [
            row for row in repeats
            if row["target_images"] == target_size
        ]
        summary[str(target_size)] = {
            "target_images": target_size,
            "actual_images": summarize(
                [row["actual_images"] for row in rows]
            ),
            "patients": summarize([row["patients"] for row in rows]),
            "macro_auroc": summarize(
                [row["macro_auroc"] for row in rows]
            ),
            "macro_auprc": summarize(
                [row["macro_auprc"] for row in rows]
            ),
            "per_finding": {
                finding: {
                    metric: summarize(
                        [
                            row["per_finding"][finding][metric]
                            for row in rows
                        ]
                    )
                    for metric in ("auroc", "auprc")
                }
                for finding in FINDINGS
            },
        }

    generated_at = datetime.now(timezone.utc).isoformat()
    result = {
        "generated_at": generated_at,
        "analysis": "validation-only MedSigLIP data-scaling sensitivity",
        "official_test_split_used": False,
        "locked_c": c_value,
        "sampling": (
            "whole-patient groups sampled without replacement within each "
            "repeat; all images from a selected patient are retained"
        ),
        "seeds": sorted(set(args.seed)),
        "findings": FINDINGS,
        "train_examples": int(len(train["image_index"])),
        "validation_examples": int(len(validation["image_index"])),
        "train_patients": int(len(set(train["patient_id"].tolist()))),
        "validation_patients": int(
            len(set(validation["patient_id"].tolist()))
        ),
        "repeats": repeats,
        "summary": summary,
        "checks": {
            "train_validation_patients_disjoint": True,
            "test_labels_used": False,
            "locked_c_reused_without_retuning": True,
            "all_scores_finite": all(
                row["scores_finite"] for row in repeats
            ),
        },
        "artifacts": {
            "lock_file": str(args.lock_file),
            "lock_sha256": sha256(args.lock_file),
            "train_embedding_shards": train_hashes,
            "validation_embedding_shards": validation_hashes,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# MedSigLIP Validation Data-Scaling Sensitivity",
        "",
        f"Locked C: `{c_value}`. Official test labels were not used.",
        "",
        "| Target training images | Actual images, median | Patients, median | "
        "Macro-AUROC, median (range) | Macro-AUPRC, median (range) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for target_size in sorted(set(args.target_size)):
        item = summary[str(target_size)]
        lines.append(
            f"| {target_size:,} | "
            f"{item['actual_images']['median']:.0f} | "
            f"{item['patients']['median']:.0f} | "
            f"{item['macro_auroc']['median']:.3f} "
            f"({item['macro_auroc']['minimum']:.3f}-"
            f"{item['macro_auroc']['maximum']:.3f}) | "
            f"{item['macro_auprc']['median']:.3f} "
            f"({item['macro_auprc']['minimum']:.3f}-"
            f"{item['macro_auprc']['maximum']:.3f}) |"
        )
    lines.extend(
        [
            "",
            "This is an exploratory validation sensitivity analysis. It does "
            "not alter the locked formal-test result.",
            "",
        ]
    )
    (args.output_dir / "results.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    (args.output_dir / "COMPLETE").write_text(
        generated_at + "\n",
        encoding="utf-8",
    )
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
