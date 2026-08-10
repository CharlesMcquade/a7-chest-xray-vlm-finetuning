#!/usr/bin/env python3
"""Continuous YES/NO likelihood evaluation for public NIH chest X-rays."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import transformers
from PIL import Image
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)


FINDINGS = [
    "atelectasis",
    "cardiomegaly",
    "effusion",
    "mass",
    "pneumothorax",
]

PROMPTS = {
    "standard": (
        "Is {finding} present in this chest X-ray? Answer only YES or NO."
    ),
    "clinical": (
        "Review this frontal chest radiograph. Does it show {finding}? "
        "Respond with exactly YES or NO."
    ),
    "direct": (
        "For {finding}, classify this image as present or absent. "
        "Answer YES for present and NO for absent."
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["medgemma", "qwen"], required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--condition", choices=["real", "shuffled", "blank"], default="real")
    parser.add_argument("--prompt-variant", choices=sorted(PROMPTS), default="standard")
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--seed", type=int, default=380)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    return parser.parse_args()


def load_records(path: Path, maximum: int) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
            if maximum > 0 and len(records) >= maximum:
                break
    if not records:
        raise ValueError(f"No examples in {path}")
    return records


def deranged_paths(records: list[dict], seed: int) -> dict[str, str]:
    names = [record["image_index"] for record in records]
    paths = [record["image_path"] for record in records]
    indexes = list(range(len(records)))
    random.Random(seed).shuffle(indexes)
    if len(indexes) > 1:
        for _ in range(len(indexes)):
            if all(names[index] != names[source] for index, source in enumerate(indexes)):
                break
            indexes = indexes[1:] + indexes[:1]
    if any(names[index] == names[source] for index, source in enumerate(indexes)):
        raise ValueError("Could not construct a deterministic image derangement")
    return {
        names[index]: paths[source]
        for index, source in enumerate(indexes)
    }


def safe_metric(function, y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    try:
        value = float(function(y_true, y_score))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def expected_calibration_error(
    y_true: np.ndarray,
    y_score: np.ndarray,
    bins: int = 10,
) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(y_true)
    value = 0.0
    for index in range(bins):
        if index == bins - 1:
            mask = (y_score >= edges[index]) & (y_score <= edges[index + 1])
        else:
            mask = (y_score >= edges[index]) & (y_score < edges[index + 1])
        if not mask.any():
            continue
        value += (
            mask.sum()
            / total
            * abs(float(y_true[mask].mean()) - float(y_score[mask].mean()))
        )
    return float(value)


def load_model(args: argparse.Namespace):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        local_files_only=True,
        use_fast=False,
    )
    processor.tokenizer.padding_side = "right"
    kwargs = {
        "local_files_only": True,
        "dtype": torch.bfloat16,
        "device_map": {"": 0},
        "low_cpu_mem_usage": True,
        "attn_implementation": "sdpa",
    }
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_storage=torch.bfloat16,
        )
    if args.model == "qwen":
        from transformers import Qwen3VLForConditionalGeneration

        model_class = Qwen3VLForConditionalGeneration
    else:
        model_class = AutoModelForImageTextToText
    model = model_class.from_pretrained(args.model_path, **kwargs)
    if args.adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model,
            args.adapter_path,
            is_trainable=False,
            local_files_only=True,
        )
    model.eval()
    return processor, model


def answer_token_id(tokenizer, value: str) -> int:
    token_ids = tokenizer.encode(value, add_special_tokens=False)
    if len(token_ids) != 1:
        raise ValueError(f"{value!r} is not a single token: {token_ids}")
    return token_ids[0]


def prepare_inputs(
    processor,
    images: list[Image.Image],
    prompts: list[str],
) -> dict:
    conversations = [
        [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        for image, prompt in zip(images, prompts)
    ]
    return processor.apply_chat_template(
        conversations,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    )


def move_inputs(inputs: dict, device: torch.device) -> dict:
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in inputs.items()
    }


@torch.inference_mode()
def score_finding_batch(
    processor,
    model,
    images: list[Image.Image],
    prompts: list[str],
    yes_id: int,
    no_id: int,
) -> tuple[list[float], list[float]]:
    inputs = move_inputs(
        prepare_inputs(processor, images, prompts),
        next(model.parameters()).device,
    )
    outputs = model(**inputs, use_cache=False)
    attention_mask = inputs["attention_mask"]
    positions = attention_mask.sum(dim=1).long() - 1
    indexes = torch.arange(len(images), device=outputs.logits.device)
    logits = outputs.logits[indexes, positions].float()
    binary_logits = logits[:, [yes_id, no_id]]
    probabilities = torch.softmax(binary_logits, dim=1)[:, 0]
    pair_mass = torch.exp(
        torch.logsumexp(binary_logits, dim=1)
        - torch.logsumexp(logits, dim=1)
    )
    return probabilities.cpu().tolist(), pair_mass.cpu().tolist()


def summarize(predictions: list[dict]) -> dict:
    y_true = np.array(
        [
            [
                int(finding in prediction["target_findings"])
                for finding in FINDINGS
            ]
            for prediction in predictions
        ],
        dtype=int,
    )
    y_score = np.array(
        [
            [prediction["scores"][finding] for finding in FINDINGS]
            for prediction in predictions
        ],
        dtype=float,
    )
    y_pred = (y_score >= 0.5).astype(int)
    per_finding = {}
    for index, finding in enumerate(FINDINGS):
        truth = y_true[:, index]
        score = y_score[:, index]
        per_finding[finding] = {
            "positives": int(truth.sum()),
            "prevalence": float(truth.mean()),
            "auroc": safe_metric(roc_auc_score, truth, score),
            "auprc": safe_metric(average_precision_score, truth, score),
            "f1_at_0_5": float(f1_score(truth, y_pred[:, index], zero_division=0)),
            "brier": float(brier_score_loss(truth, score)),
            "ece_10_bin": expected_calibration_error(truth, score),
            "mean_score_positive": (
                float(score[truth == 1].mean()) if (truth == 1).any() else None
            ),
            "mean_score_negative": (
                float(score[truth == 0].mean()) if (truth == 0).any() else None
            ),
        }
    aurocs = [
        value["auroc"]
        for value in per_finding.values()
        if value["auroc"] is not None
    ]
    auprcs = [
        value["auprc"]
        for value in per_finding.values()
        if value["auprc"] is not None
    ]
    return {
        "examples": len(predictions),
        "macro_auroc": mean(aurocs),
        "macro_auprc": mean(auprcs),
        "macro_f1_at_0_5": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "exact_set_match_at_0_5": float(np.all(y_true == y_pred, axis=1).mean()),
        "mean_brier": mean(item["brier"] for item in per_finding.values()),
        "mean_ece_10_bin": mean(
            item["ece_10_bin"] for item in per_finding.values()
        ),
        "mean_yes_no_pair_mass": mean(
            value
            for prediction in predictions
            for value in prediction["yes_no_pair_mass"].values()
        ),
        "mean_latency_seconds_per_image": mean(
            prediction["latency_seconds"] for prediction in predictions
        ),
        "per_finding": per_finding,
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard index")
    records = load_records(args.manifest, args.max_examples)
    selected_records = records[args.shard_index :: args.num_shards]
    if not selected_records:
        raise ValueError("Shard is empty")
    shuffled = (
        deranged_paths(records, args.seed)
        if args.condition == "shuffled"
        else {}
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    processor, model = load_model(args)
    yes_id = answer_token_id(processor.tokenizer, "YES")
    no_id = answer_token_id(processor.tokenizer, "NO")
    predictions = []
    output_path = args.output_dir / "predictions.jsonl"

    with output_path.open("w", encoding="utf-8") as output:
        for start in range(0, len(selected_records), args.batch_size):
            records = selected_records[start : start + args.batch_size]
            source_paths = [
                (
                    shuffled[record["image_index"]]
                    if args.condition == "shuffled"
                    else record["image_path"]
                )
                for record in records
            ]
            images = []
            try:
                for source_path in source_paths:
                    with Image.open(source_path) as source:
                        image = source.convert("RGB").copy()
                    if args.condition == "blank":
                        size = image.size
                        image.close()
                        image = Image.new(
                            "RGB",
                            size,
                            color=(127, 127, 127),
                        )
                    images.append(image)

                started = time.perf_counter()
                scores = [dict() for _ in records]
                pair_mass = [dict() for _ in records]
                for finding in FINDINGS:
                    prompt = PROMPTS[args.prompt_variant].format(
                        finding=finding.replace("_", " ")
                    )
                    probabilities, masses = score_finding_batch(
                        processor,
                        model,
                        images,
                        [prompt] * len(images),
                        yes_id,
                        no_id,
                    )
                    for index, (probability, mass) in enumerate(
                        zip(probabilities, masses)
                    ):
                        scores[index][finding] = probability
                        pair_mass[index][finding] = mass
                latency = (time.perf_counter() - started) / len(records)
                for index, (record, source_path) in enumerate(
                    zip(records, source_paths)
                ):
                    prediction = {
                        "image_index": record["image_index"],
                        "patient_id": record["patient_id"],
                        "source_image_index": (
                            Path(source_path).name
                            if args.condition == "shuffled"
                            else record["image_index"]
                        ),
                        "target_findings": record["target"]["findings"],
                        "scores": scores[index],
                        "yes_no_pair_mass": pair_mass[index],
                        "latency_seconds": latency,
                    }
                    predictions.append(prediction)
                    output.write(
                        json.dumps(prediction, sort_keys=True) + "\n"
                    )
                    progress = start + index + 1
                    print(
                        json.dumps(
                            {
                                "progress": (
                                    f"{progress}/{len(selected_records)}"
                                ),
                                "image_index": record["image_index"],
                                "condition": args.condition,
                                "batch_size": len(records),
                                "latency_seconds": round(latency, 3),
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
                output.flush()
            finally:
                for image in images:
                    image.close()

    revision_path = args.model_path / "REVISION"
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "model_path": str(args.model_path),
        "model_revision": (
            revision_path.read_text(encoding="utf-8").strip()
            if revision_path.is_file()
            else None
        ),
        "adapter_path": str(args.adapter_path) if args.adapter_path else None,
        "manifest": str(args.manifest),
        "condition": args.condition,
        "prompt_variant": args.prompt_variant,
        "seed": args.seed,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "yes_token_id": yes_id,
        "no_token_id": no_id,
        "load_in_4bit": args.load_in_4bit,
        "batch_size": args.batch_size,
        "metrics": summarize(predictions),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "peak_cuda_allocated_gib": round(
                torch.cuda.max_memory_allocated() / (1024**3), 3
            ),
            "peak_cuda_reserved_gib": round(
                torch.cuda.max_memory_reserved() / (1024**3), 3
            ),
        },
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "COMPLETE").write_text(
        report["generated_at"] + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
