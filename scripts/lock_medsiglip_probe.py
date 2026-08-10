#!/usr/bin/env python3
"""Fit and lock a frozen MedSigLIP linear probe using train and validation only."""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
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
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--validation-root", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument(
        "--c-grid",
        type=float,
        nargs="+",
        default=[0.01, 0.1, 1.0, 10.0],
    )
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
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_embeddings(root: Path, num_shards: int) -> tuple[dict, dict]:
    parts = []
    hashes = {}
    metadata = []
    for shard in range(num_shards):
        shard_dir = root / f"shard-{shard}"
        if not (shard_dir / "COMPLETE").is_file():
            raise FileNotFoundError(f"Incomplete embedding shard: {shard_dir}")
        path = shard_dir / "embeddings.npz"
        with np.load(path, allow_pickle=False) as archive:
            parts.append({key: archive[key] for key in archive.files})
        hashes[str(shard)] = sha256(path)
        metadata.append(
            json.loads(
                (shard_dir / "metadata.json").read_text(encoding="utf-8")
            )
        )
    dimensions = {item["embedding_dimension"] for item in metadata}
    revisions = {item["model_revision"] for item in metadata}
    if len(dimensions) != 1 or len(revisions) != 1:
        raise ValueError("Embedding shards disagree on model or dimension")

    combined = {
        key: np.concatenate([part[key] for part in parts], axis=0)
        for key in ("embeddings", "image_index", "patient_id", "source_index", "targets")
    }
    order = np.argsort(combined["source_index"])
    for key in combined:
        combined[key] = combined[key][order]
    details = {
        "hashes": hashes,
        "model_revision": revisions.pop(),
        "embedding_dimension": dimensions.pop(),
    }
    return combined, details


def verify_against_manifest(data: dict, manifest_path: Path) -> list[dict]:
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
    if not np.array_equal(data["source_index"], np.arange(len(rows))):
        raise ValueError(f"Source indices do not cover {manifest_path}")
    if not np.array_equal(data["image_index"], expected_images):
        raise ValueError(f"Image order does not match {manifest_path}")
    if not np.array_equal(data["patient_id"], expected_patients):
        raise ValueError(f"Patient IDs do not match {manifest_path}")
    if not np.array_equal(data["targets"], expected_targets):
        raise ValueError(f"Targets do not match {manifest_path}")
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
            "precision": float(
                precision_score(truth, predicted, zero_division=0)
            ),
            "sensitivity": float(sensitivity),
            "specificity": float(specificity),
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


def fit_models(
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    c_value: float,
    seed: int,
) -> tuple[list[LogisticRegression], np.ndarray]:
    models = []
    scores = []
    for finding_index in range(len(FINDINGS)):
        model = LogisticRegression(
            C=c_value,
            class_weight="balanced",
            max_iter=2000,
            random_state=seed,
            solver="lbfgs",
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=ConvergenceWarning)
            model.fit(train_x, train_y[:, finding_index])
        models.append(model)
        scores.append(model.predict_proba(validation_x)[:, 1])
    return models, np.stack(scores, axis=1)


def summarize_validation(truth: np.ndarray, scores: np.ndarray) -> dict:
    per_finding = {}
    thresholds = {}
    for index, finding in enumerate(FINDINGS):
        threshold = choose_threshold(truth[:, index], scores[:, index])
        thresholds[finding] = threshold["threshold"]
        per_finding[finding] = {
            "auroc": float(roc_auc_score(truth[:, index], scores[:, index])),
            "auprc": float(
                average_precision_score(truth[:, index], scores[:, index])
            ),
            "brier": float(
                brier_score_loss(truth[:, index], scores[:, index])
            ),
            "ece_10_bin": expected_calibration_error(
                truth[:, index],
                scores[:, index],
            ),
            **threshold,
        }
    return {
        "macro_auroc": mean(value["auroc"] for value in per_finding.values()),
        "macro_auprc": mean(value["auprc"] for value in per_finding.values()),
        "macro_f1": mean(value["f1"] for value in per_finding.values()),
        "mean_brier": mean(value["brier"] for value in per_finding.values()),
        "mean_ece_10_bin": mean(
            value["ece_10_bin"] for value in per_finding.values()
        ),
        "thresholds": thresholds,
        "per_finding": per_finding,
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train, train_details = load_embeddings(args.train_root, args.num_shards)
    validation, validation_details = load_embeddings(
        args.validation_root,
        args.num_shards,
    )
    train_rows = verify_against_manifest(train, args.train_manifest)
    validation_rows = verify_against_manifest(
        validation,
        args.validation_manifest,
    )

    train_patients = {str(row["patient_id"]) for row in train_rows}
    validation_patients = {
        str(row["patient_id"]) for row in validation_rows
    }
    patient_overlap = train_patients & validation_patients
    if patient_overlap:
        raise ValueError("Train and validation patients overlap")
    if train_details["model_revision"] != validation_details["model_revision"]:
        raise ValueError("Train and validation model revisions differ")

    grid_results = []
    candidates = {}
    for c_value in args.c_grid:
        models, scores = fit_models(
            train["embeddings"],
            train["targets"],
            validation["embeddings"],
            c_value,
            args.seed,
        )
        metrics = summarize_validation(validation["targets"], scores)
        candidates[c_value] = (models, scores, metrics)
        grid_results.append(
            {
                "C": c_value,
                "macro_auroc": metrics["macro_auroc"],
                "macro_auprc": metrics["macro_auprc"],
                "macro_f1": metrics["macro_f1"],
            }
        )
    selected = max(
        grid_results,
        key=lambda row: (
            row["macro_auprc"],
            row["macro_auroc"],
            -row["C"],
        ),
    )
    models, _, metrics = candidates[selected["C"]]
    coefficients = np.concatenate([model.coef_ for model in models], axis=0)
    intercepts = np.asarray(
        [float(model.intercept_[0]) for model in models],
        dtype=np.float64,
    )
    model_path = args.output_dir / "linear_probe.npz"
    np.savez_compressed(
        model_path,
        coefficients=coefficients.astype(np.float64),
        intercepts=intercepts,
        findings=np.asarray(FINDINGS, dtype=np.str_),
    )

    checks = {
        "train_and_validation_manifests_verified": True,
        "patient_splits_disjoint": True,
        "model_revision_consistent": True,
        "all_validation_labels_have_two_classes": all(
            len(np.unique(validation["targets"][:, index])) == 2
            for index in range(len(FINDINGS))
        ),
        "scores_finite": all(
            np.isfinite(value)
            for finding_metrics in metrics["per_finding"].values()
            for key, value in finding_metrics.items()
            if key != "threshold"
        ),
    }
    passed = all(checks.values())
    generated_at = datetime.now(timezone.utc).isoformat()
    lock = {
        "generated_at": generated_at,
        "decision": "PASS" if passed else "FAIL",
        "formal_test_authorized": passed,
        "official_test_split_used": False,
        "model": {
            "encoder": "google/medsiglip-448",
            "model_revision": train_details["model_revision"],
            "encoder_frozen": True,
            "embedding_l2_normalized": True,
            "classifier": "one logistic regression per finding",
            "class_weight": "balanced",
            "solver": "lbfgs",
            "max_iter": 2000,
            "selected_C": selected["C"],
        },
        "selection_rule": (
            "maximize validation macro-AUPRC, then macro-AUROC, "
            "then prefer smaller C"
        ),
        "threshold_rule": (
            "maximize validation F1; ties prefer sensitivity, then "
            "specificity, then the higher threshold"
        ),
        "findings": FINDINGS,
        "c_grid_results": grid_results,
        "validation_metrics": metrics,
        "thresholds": metrics["thresholds"],
        "checks": checks,
        "artifacts": {
            "linear_probe": str(model_path),
            "linear_probe_sha256": sha256(model_path),
            "train_manifest": str(args.train_manifest),
            "train_manifest_sha256": sha256(args.train_manifest),
            "validation_manifest": str(args.validation_manifest),
            "validation_manifest_sha256": sha256(
                args.validation_manifest
            ),
            "train_embedding_shards": train_details["hashes"],
            "validation_embedding_shards": validation_details["hashes"],
        },
    }
    lock_path = args.output_dir / "formal_evaluation_lock.json"
    lock_path.write_text(
        json.dumps(lock, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# MedSigLIP Linear-Probe Lock",
        "",
        f"Decision: **{lock['decision']}**",
        "",
        "The official test labels were not used to fit or select the probe.",
        "",
        f"Selected C: `{selected['C']}`",
        "",
        "## Validation metrics",
        "",
        f"- Macro-AUROC: {metrics['macro_auroc']:.3f}",
        f"- Macro-AUPRC: {metrics['macro_auprc']:.3f}",
        f"- Macro-F1: {metrics['macro_f1']:.3f}",
        "",
        "## Gates",
        "",
    ]
    for name, value in checks.items():
        lines.append(f"- {name}: {'PASS' if value else 'FAIL'}")
    lines.append("")
    (args.output_dir / "formal_evaluation_lock.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    if passed:
        (args.output_dir / "LOCKED").write_text(
            generated_at + "\n",
            encoding="utf-8",
        )
    print("\n".join(lines))
    if not passed:
        raise SystemExit("MedSigLIP probe lock failed")


if __name__ == "__main__":
    main()
