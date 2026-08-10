#!/usr/bin/env python3
"""Run a bounded zero-shot smoke test on the shared NIH validation sample."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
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
    f1_score,
    roc_auc_score,
)


ALLOWED_FINDINGS = [
    "atelectasis",
    "cardiomegaly",
    "effusion",
    "mass",
    "pneumothorax",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["medgemma", "qwen", "medsiglip"],
        required=True,
    )
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-examples", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    return parser.parse_args()


def load_manifest(path: Path, max_examples: int) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
            if len(records) >= max_examples:
                break
    if not records:
        raise ValueError(f"No examples found in {path}")
    return records


def strict_json_parse(raw: str) -> tuple[dict | None, str | None]:
    stripped = raw.strip()
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return None, f"json_decode:{exc.msg}"
    if not isinstance(value, dict):
        return None, "not_object"
    if set(value) != {"findings", "no_finding"}:
        return None, "wrong_keys"
    findings = value["findings"]
    no_finding = value["no_finding"]
    if not isinstance(findings, list) or not all(
        isinstance(item, str) for item in findings
    ):
        return None, "findings_not_string_list"
    if not isinstance(no_finding, bool):
        return None, "no_finding_not_boolean"
    normalized = [item.strip().lower() for item in findings]
    if normalized != findings:
        return None, "findings_not_canonical_lowercase"
    if len(normalized) != len(set(normalized)):
        return None, "duplicate_findings"
    if any(item not in ALLOWED_FINDINGS for item in normalized):
        return None, "unknown_finding"
    if no_finding != (len(normalized) == 0):
        return None, "inconsistent_no_finding"
    return {"findings": normalized, "no_finding": no_finding}, None


def salvage_json_parse(raw: str) -> dict | None:
    strict, _ = strict_json_parse(raw)
    if strict is not None:
        return strict
    match = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(value, dict) or not isinstance(value.get("findings"), list):
        return None
    normalized = []
    for item in value["findings"]:
        if not isinstance(item, str):
            return None
        item = item.strip().lower()
        if item in ALLOWED_FINDINGS and item not in normalized:
            normalized.append(item)
    return {"findings": normalized, "no_finding": len(normalized) == 0}


def move_inputs(inputs, device: torch.device):
    return {
        name: tensor.to(device) if hasattr(tensor, "to") else tensor
        for name, tensor in inputs.items()
    }


def load_generative_model(
    model_name: str,
    model_path: Path,
    adapter_path: Path | None,
):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(
        model_path,
        local_files_only=True,
    )
    if model_name == "qwen":
        from transformers import Qwen3VLForConditionalGeneration

        model_class = Qwen3VLForConditionalGeneration
    else:
        model_class = AutoModelForImageTextToText
    model = model_class.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model,
            adapter_path,
            is_trainable=False,
            local_files_only=True,
        )
    model.eval()
    return processor, model


def prepare_chat_inputs(processor, image: Image.Image, prompt: str):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    return processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )


@torch.inference_mode()
def generative_prediction(processor, model, image: Image.Image, prompt: str, max_new_tokens: int):
    inputs = prepare_chat_inputs(processor, image, prompt)
    device = next(model.parameters()).device
    inputs = move_inputs(inputs, device)
    started = time.perf_counter()
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    latency = time.perf_counter() - started
    input_length = inputs["input_ids"].shape[-1]
    trimmed = generated_ids[:, input_length:]
    raw = processor.batch_decode(
        trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    strict_value, strict_error = strict_json_parse(raw)
    parsed = strict_value or salvage_json_parse(raw)
    predicted = set(parsed["findings"]) if parsed else set()
    return {
        "raw_output": raw,
        "strict_valid": strict_value is not None,
        "strict_error": strict_error,
        "salvage_valid": parsed is not None,
        "predicted_findings": sorted(predicted),
        "scores": {finding: float(finding in predicted) for finding in ALLOWED_FINDINGS},
        "latency_seconds": latency,
    }


def load_medsiglip(model_path: Path):
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to("cuda")
    model.eval()
    return processor, model


@torch.inference_mode()
def medsiglip_prediction(processor, model, image: Image.Image):
    texts = []
    for finding in ALLOWED_FINDINGS:
        display_name = finding.replace("_", " ")
        texts.extend(
            [
                f"a frontal chest x-ray showing {display_name}",
                f"a frontal chest x-ray with no evidence of {display_name}",
            ]
        )
    inputs = processor(
        text=texts,
        images=[image],
        padding="max_length",
        return_tensors="pt",
    )
    inputs = move_inputs(inputs, torch.device("cuda"))
    started = time.perf_counter()
    outputs = model(**inputs)
    latency = time.perf_counter() - started
    logits = outputs.logits_per_image[0].float().cpu()
    scores = {}
    for index, finding in enumerate(ALLOWED_FINDINGS):
        pair = logits[index * 2 : index * 2 + 2]
        scores[finding] = float(torch.softmax(pair, dim=0)[0])
    predicted = sorted(finding for finding, score in scores.items() if score >= 0.5)
    return {
        "raw_output": None,
        "strict_valid": True,
        "strict_error": None,
        "salvage_valid": True,
        "predicted_findings": predicted,
        "scores": scores,
        "latency_seconds": latency,
    }


def safe_metric(function, y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    try:
        return float(function(y_true, y_score))
    except ValueError:
        return None


def summarize(predictions: list[dict]) -> dict:
    y_true = np.array(
        [
            [int(finding in record["target_findings"]) for finding in ALLOWED_FINDINGS]
            for record in predictions
        ]
    )
    y_score = np.array(
        [
            [record["scores"][finding] for finding in ALLOWED_FINDINGS]
            for record in predictions
        ]
    )
    y_pred = (y_score >= 0.5).astype(int)
    per_finding = {}
    for index, finding in enumerate(ALLOWED_FINDINGS):
        per_finding[finding] = {
            "positives": int(y_true[:, index].sum()),
            "auroc": safe_metric(roc_auc_score, y_true[:, index], y_score[:, index]),
            "auprc": safe_metric(
                average_precision_score,
                y_true[:, index],
                y_score[:, index],
            ),
            "f1_at_0_5": float(
                f1_score(y_true[:, index], y_pred[:, index], zero_division=0)
            ),
        }
    aurocs = [
        metrics["auroc"]
        for metrics in per_finding.values()
        if metrics["auroc"] is not None
    ]
    auprcs = [
        metrics["auprc"]
        for metrics in per_finding.values()
        if metrics["auprc"] is not None
    ]
    strict_valid = sum(record["strict_valid"] for record in predictions)
    salvage_valid = sum(record["salvage_valid"] for record in predictions)
    return {
        "examples": len(predictions),
        "strict_valid_outputs": strict_valid,
        "strict_valid_rate": strict_valid / len(predictions),
        "salvage_valid_outputs": salvage_valid,
        "salvage_valid_rate": salvage_valid / len(predictions),
        "macro_auroc": mean(aurocs) if aurocs else None,
        "macro_auprc": mean(auprcs) if auprcs else None,
        "macro_f1_at_0_5": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "exact_set_match_at_0_5": float(np.all(y_true == y_pred, axis=1).mean()),
        "mean_latency_seconds": mean(
            record["latency_seconds"] for record in predictions
        ),
        "per_finding": per_finding,
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this smoke test")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = load_manifest(args.manifest, args.max_examples)

    if args.model == "medsiglip":
        processor, model = load_medsiglip(args.model_path)
    else:
        processor, model = load_generative_model(
            args.model,
            args.model_path,
            args.adapter_path,
        )

    predictions = []
    prediction_path = args.output_dir / "predictions.jsonl"
    with prediction_path.open("w", encoding="utf-8") as output:
        for index, record in enumerate(records, start=1):
            with Image.open(record["image_path"]) as source:
                image = source.convert("RGB")
            if args.model == "medsiglip":
                result = medsiglip_prediction(processor, model, image)
            else:
                result = generative_prediction(
                    processor,
                    model,
                    image,
                    record["prompt"],
                    args.max_new_tokens,
                )
            prediction = {
                "image_index": record["image_index"],
                "patient_id": record["patient_id"],
                "target_findings": record["target"]["findings"],
                **result,
            }
            predictions.append(prediction)
            output.write(json.dumps(prediction, sort_keys=True) + "\n")
            output.flush()
            print(
                json.dumps(
                    {
                        "progress": f"{index}/{len(records)}",
                        "image_index": record["image_index"],
                        "strict_valid": result["strict_valid"],
                        "latency_seconds": round(result["latency_seconds"], 3),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    summary = summarize(predictions)
    revision_path = args.model_path / "REVISION"
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "model_path": str(args.model_path),
        "adapter_path": (
            str(args.adapter_path) if args.adapter_path is not None else None
        ),
        "model_revision": (
            revision_path.read_text(encoding="utf-8").strip()
            if revision_path.is_file()
            else None
        ),
        "manifest": str(args.manifest),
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
        "metrics": summary,
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "COMPLETE").write_text(
        report["generated_at"] + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
