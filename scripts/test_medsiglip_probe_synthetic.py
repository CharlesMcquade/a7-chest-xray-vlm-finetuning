#!/usr/bin/env python3
"""End-to-end synthetic test for the MedSigLIP linear-probe pipeline."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


FINDINGS = [
    "atelectasis",
    "cardiomegaly",
    "effusion",
    "mass",
    "pneumothorax",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def make_split(
    root: Path,
    split: str,
    examples: int,
    patient_prefix: str,
    rng: np.random.Generator,
    weights: np.ndarray,
    num_shards: int,
) -> Path:
    embeddings = rng.normal(size=(examples, weights.shape[1]))
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    logits = embeddings @ weights.T
    targets = (logits + rng.normal(scale=0.2, size=logits.shape) > 0).astype(
        np.uint8
    )
    image_index = np.asarray(
        [f"{split}-{index:06d}.png" for index in range(examples)],
        dtype=np.str_,
    )
    patient_id = np.asarray(
        [f"{patient_prefix}-{index // 3:06d}" for index in range(examples)],
        dtype=np.str_,
    )
    manifest = root / f"{split}.jsonl"
    with manifest.open("w", encoding="utf-8") as handle:
        for index in range(examples):
            handle.write(
                json.dumps(
                    {
                        "image_index": str(image_index[index]),
                        "patient_id": str(patient_id[index]),
                        "target": {
                            "findings": [
                                finding
                                for finding_index, finding in enumerate(FINDINGS)
                                if targets[index, finding_index]
                            ]
                        },
                    },
                    sort_keys=True,
                )
                + "\n"
            )

    split_root = root / "embeddings" / split
    for shard in range(num_shards):
        indices = np.flatnonzero(np.arange(examples) % num_shards == shard)
        shard_dir = split_root / f"shard-{shard}"
        shard_dir.mkdir(parents=True)
        embedding_path = shard_dir / "embeddings.npz"
        np.savez_compressed(
            embedding_path,
            embeddings=embeddings[indices].astype(np.float32),
            image_index=image_index[indices],
            patient_id=patient_id[indices],
            source_index=indices.astype(np.int64),
            targets=targets[indices],
        )
        (shard_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "embedding_dimension": weights.shape[1],
                    "model_revision": "synthetic-test",
                    "embeddings_sha256": sha256(embedding_path),
                },
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        (shard_dir / "COMPLETE").write_text("synthetic\n", encoding="utf-8")
    return manifest


def main() -> None:
    code_root = Path(__file__).parent
    with tempfile.TemporaryDirectory(prefix="a7-probe-test-") as temp:
        root = Path(temp)
        rng = np.random.default_rng(380)
        weights = rng.normal(size=(len(FINDINGS), 32))
        train_manifest = make_split(
            root,
            "train",
            2_000,
            "train-patient",
            rng,
            weights,
            8,
        )
        validation_manifest = make_split(
            root,
            "validation",
            500,
            "validation-patient",
            rng,
            weights,
            8,
        )
        test_manifest = make_split(
            root,
            "test",
            25_596,
            "test-patient",
            rng,
            weights,
            8,
        )
        lock_dir = root / "lock"
        subprocess.run(
            [
                sys.executable,
                str(code_root / "lock_medsiglip_probe.py"),
                "--train-root",
                str(root / "embeddings" / "train"),
                "--validation-root",
                str(root / "embeddings" / "validation"),
                "--train-manifest",
                str(train_manifest),
                "--validation-manifest",
                str(validation_manifest),
                "--output-dir",
                str(lock_dir),
                "--num-shards",
                "8",
                "--c-grid",
                "0.1",
                "1.0",
                "--seed",
                "380",
            ],
            check=True,
        )
        output_dir = root / "evaluation"
        subprocess.run(
            [
                sys.executable,
                str(code_root / "evaluate_medsiglip_probe.py"),
                "--test-root",
                str(root / "embeddings" / "test"),
                "--test-manifest",
                str(test_manifest),
                "--lock-file",
                str(lock_dir / "formal_evaluation_lock.json"),
                "--output-dir",
                str(output_dir),
                "--num-shards",
                "8",
                "--bootstrap-replicates",
                "10",
                "--seed",
                "380",
            ],
            check=True,
        )
        result = json.loads(
            (output_dir / "results.json").read_text(encoding="utf-8")
        )
        if result["examples"] != 25_596 or result["macro_auroc"] < 0.8:
            raise AssertionError(result)
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "examples": result["examples"],
                    "macro_auroc": result["macro_auroc"],
                },
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
