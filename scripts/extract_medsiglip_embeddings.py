#!/usr/bin/env python3
"""Extract frozen MedSigLIP image embeddings for one or more manifest shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image
from transformers import AutoModel, AutoProcessor


FINDINGS = [
    "atelectasis",
    "cardiomegaly",
    "effusion",
    "mass",
    "pneumothorax",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        help="Repeated SPLIT=/path/to/manifest.jsonl value",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def parse_datasets(values: list[str]) -> list[tuple[str, Path]]:
    datasets = []
    seen = set()
    for value in values:
        if "=" not in value:
            raise ValueError(f"Dataset must be SPLIT=PATH: {value}")
        split, path = value.split("=", 1)
        if not split or split in seen:
            raise ValueError(f"Invalid or duplicate split: {split}")
        seen.add(split)
        datasets.append((split, Path(path)))
    return datasets


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def target_vector(row: dict) -> list[int]:
    targets = set(row["target"]["findings"])
    return [int(finding in targets) for finding in FINDINGS]


@torch.inference_mode()
def encode_batch(processor, model, records: list[dict]) -> np.ndarray:
    images = []
    try:
        for record in records:
            with Image.open(record["image_path"]) as source:
                images.append(source.convert("RGB"))
        inputs = processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(
            device="cuda",
            dtype=torch.bfloat16,
            non_blocking=True,
        )
        features = model.get_image_features(pixel_values=pixel_values)
        if not isinstance(features, torch.Tensor):
            features = features.pooler_output
        features = functional.normalize(features.float(), dim=-1)
        return features.cpu().numpy()
    finally:
        for image in images:
            image.close()


def extract_split(
    split: str,
    manifest: Path,
    output_root: Path,
    shard_index: int,
    num_shards: int,
    batch_size: int,
    processor,
    model,
    revision: str,
) -> None:
    all_rows = read_jsonl(manifest)
    indexed_rows = [
        (index, row)
        for index, row in enumerate(all_rows)
        if index % num_shards == shard_index
    ]
    if not indexed_rows:
        raise ValueError(f"No {split} rows assigned to shard {shard_index}")

    output_dir = output_root / split / f"shard-{shard_index}"
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    feature_batches = []
    for start in range(0, len(indexed_rows), batch_size):
        batch = indexed_rows[start : start + batch_size]
        feature_batches.append(
            encode_batch(processor, model, [row for _, row in batch])
        )
        completed = min(start + batch_size, len(indexed_rows))
        print(
            json.dumps(
                {
                    "split": split,
                    "shard": shard_index,
                    "progress": f"{completed}/{len(indexed_rows)}",
                },
                sort_keys=True,
            ),
            flush=True,
        )

    embeddings = np.concatenate(feature_batches, axis=0).astype(np.float32)
    image_indices = np.asarray(
        [row["image_index"] for _, row in indexed_rows],
        dtype=np.str_,
    )
    patient_ids = np.asarray(
        [str(row["patient_id"]) for _, row in indexed_rows],
        dtype=np.str_,
    )
    source_indices = np.asarray(
        [index for index, _ in indexed_rows],
        dtype=np.int64,
    )
    targets = np.asarray(
        [target_vector(row) for _, row in indexed_rows],
        dtype=np.uint8,
    )
    if embeddings.shape[0] != len(indexed_rows):
        raise ValueError("Embedding count does not match the assigned rows")
    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite embedding values")

    embedding_path = output_dir / "embeddings.npz"
    np.savez_compressed(
        embedding_path,
        embeddings=embeddings,
        image_index=image_indices,
        patient_id=patient_ids,
        source_index=source_indices,
        targets=targets,
    )
    elapsed = time.perf_counter() - started
    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "manifest": str(manifest),
        "manifest_sha256": sha256(manifest),
        "model_path": str(model.config._name_or_path),
        "model_revision": revision,
        "frozen_encoder": True,
        "l2_normalized": True,
        "findings": FINDINGS,
        "shard_index": shard_index,
        "num_shards": num_shards,
        "examples": len(indexed_rows),
        "embedding_dimension": int(embeddings.shape[1]),
        "elapsed_seconds": elapsed,
        "examples_per_second": len(indexed_rows) / elapsed,
        "embeddings_sha256": sha256(embedding_path),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "COMPLETE").write_text(
        metadata["generated_at"] + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, sort_keys=True), flush=True)


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard configuration")
    datasets = parse_datasets(args.dataset)

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        local_files_only=True,
    )
    model = AutoModel.from_pretrained(
        args.model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to("cuda")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    revision_path = args.model_path / "REVISION"
    revision = (
        revision_path.read_text(encoding="utf-8").strip()
        if revision_path.is_file()
        else "unknown"
    )

    for split, manifest in datasets:
        extract_split(
            split=split,
            manifest=manifest,
            output_root=args.output_root,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            batch_size=args.batch_size,
            processor=processor,
            model=model,
            revision=revision,
        )


if __name__ == "__main__":
    main()
