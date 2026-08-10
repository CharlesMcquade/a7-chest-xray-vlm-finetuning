#!/usr/bin/env python3
"""Bounded Qwen3-VL 8B QLoRA training on public NIH ChestX-ray14."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
from datetime import datetime, timezone
from pathlib import Path

import datasets
import numpy as np
import peft
import torch
import transformers
import trl
from datasets import Dataset
from PIL import Image
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen3VLForConditionalGeneration,
    set_seed,
)
from trl import SFTConfig, SFTTrainer


SYSTEM_MESSAGE = (
    "You are evaluating a research chest X-ray dataset. Follow the requested "
    "five-label schema exactly. This is not clinical advice."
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
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--adaptation-scope",
        choices=["language", "language_merger", "language_merger_vision4"],
        required=True,
    )
    parser.add_argument(
        "--objective",
        choices=["multilabel_json", "binary"],
        default="multilabel_json",
    )
    parser.add_argument("--max-train-examples", type=int, default=2000)
    parser.add_argument("--max-validation-examples", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--eval-steps", type=int, default=0)
    parser.add_argument("--save-steps", type=int, default=0)
    parser.add_argument("--save-total-limit", type=int, default=1)
    parser.add_argument("--seed", type=int, default=380)
    parser.add_argument("--collator-smoke-only", action="store_true")
    parser.add_argument(
        "--report-to",
        choices=["none", "wandb"],
        default="none",
    )
    parser.add_argument("--run-name")
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-entity")
    return parser.parse_args()


def read_jsonl(path: Path, maximum: int) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
            if len(records) >= maximum:
                break
    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def target_text(record: dict) -> str:
    if "binary_target" in record:
        return record["binary_target"]
    return json.dumps(
        {
            "findings": record["target"]["findings"],
            "no_finding": record["target"]["no_finding"],
        },
        separators=(",", ":"),
    )


def expand_binary_records(records: list[dict]) -> list[dict]:
    expanded = []
    for record in records:
        positives = set(record["target"]["findings"])
        for finding in FINDINGS:
            expanded.append(
                {
                    **record,
                    "prompt": (
                        f"Is {finding.replace('_', ' ')} present in this "
                        "chest X-ray? Answer only YES or NO."
                    ),
                    "binary_finding": finding,
                    "binary_target": (
                        "YES" if finding in positives else "NO"
                    ),
                }
            )
    return expanded


class QwenCompletionOnlyVisionCollator:
    """Batch Qwen images and mask every token before the assistant answer."""

    def __init__(self, processor):
        self.processor = processor
        self.processor.tokenizer.padding_side = "right"

    @staticmethod
    def _load_image(path: str) -> Image.Image:
        with Image.open(path) as source:
            return source.convert("RGB").copy()

    def __call__(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        full_texts = []
        prompt_texts = []
        images = []
        try:
            for example in examples:
                image = self._load_image(example["image_path"])
                prompt_messages = [
                    {"role": "system", "content": SYSTEM_MESSAGE},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": example["prompt"]},
                        ],
                    },
                ]
                full_messages = [
                    *prompt_messages,
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "text",
                                "text": target_text(example),
                            }
                        ],
                    },
                ]
                prompt_texts.append(
                    self.processor.apply_chat_template(
                        prompt_messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
                full_texts.append(
                    self.processor.apply_chat_template(
                        full_messages,
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                )
                images.append(image)

            batch = self.processor(
                text=full_texts,
                images=images,
                padding=True,
                return_tensors="pt",
            )
            labels = batch["input_ids"].clone()
            for row_index, (prompt_text, image) in enumerate(
                zip(prompt_texts, images)
            ):
                prompt_batch = self.processor(
                    text=[prompt_text],
                    images=[image],
                    padding=False,
                    return_tensors="pt",
                )
                prompt_length = prompt_batch["input_ids"].shape[-1]
                labels[row_index, :prompt_length] = -100

            labels[batch["attention_mask"] == 0] = -100
            for token_id in (
                getattr(self.processor, "image_token_id", None),
                getattr(self.processor.tokenizer, "image_token_id", None),
                getattr(self.processor.tokenizer, "vision_start_token_id", None),
                getattr(self.processor.tokenizer, "vision_end_token_id", None),
            ):
                if token_id is not None:
                    labels[labels == token_id] = -100
            if not (labels != -100).any():
                raise ValueError("The Qwen collator produced no supervised tokens")
            batch["labels"] = labels
            return batch
        finally:
            for image in images:
                image.close()


def finite_losses(log_history: list[dict]) -> list[float]:
    values = []
    for item in log_history:
        for key in ("loss", "eval_loss"):
            if key in item:
                value = float(item[key])
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite {key}: {value}")
                values.append(value)
    return values


def lora_pattern(scope: str) -> str:
    language = (
        r".*language_model.*\."
        r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
    )
    if scope == "language":
        return language
    merger = (
        r".*visual\.(merger|deepstack_merger_list\.\d+)\."
        r"(linear_fc1|linear_fc2)$"
    )
    if scope == "language_merger":
        return rf"({language}|{merger})"
    vision_last4 = (
        r".*visual\.blocks\.(?:"
        r"23|24|25|26"
        r")\.(?:attn\.(?:qkv|proj)|mlp\.(?:linear_fc1|linear_fc2))$"
    )
    return rf"({language}|{merger}|{vision_last4})"


def trainable_scope_check(model, scope: str) -> dict:
    trainable_names = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    if not trainable_names:
        raise ValueError("LoRA attached zero trainable parameters")
    visual = [name for name in trainable_names if ".visual." in name]
    allowed_visual = [
        name
        for name in visual
        if ".visual.merger." in name
        or ".visual.deepstack_merger_list." in name
        or (
            scope == "language_merger_vision4"
            and any(
                f".visual.blocks.{index}." in name
                for index in (23, 24, 25, 26)
            )
        )
    ]
    if scope == "language" and visual:
        raise ValueError(
            "Language-only QLoRA unexpectedly trained visual modules: "
            + json.dumps(visual[:20])
        )
    if scope in ("language_merger", "language_merger_vision4"):
        if not allowed_visual:
            raise ValueError("Merger QLoRA attached no merger parameters")
        disallowed = sorted(set(visual) - set(allowed_visual))
        if disallowed:
            raise ValueError(
                "Vision-transformer blocks unexpectedly trainable: "
                + json.dumps(disallowed[:20])
            )
        if scope == "language_merger_vision4":
            block_trainable = [
                name
                for name in visual
                if ".visual.blocks." in name
            ]
            seen_blocks = sorted(
                {
                    int(name.split(".visual.blocks.", 1)[1].split(".", 1)[0])
                    for name in block_trainable
                }
            )
            if seen_blocks != [23, 24, 25, 26]:
                raise ValueError(
                    "Expected exactly vision blocks 23-26, got "
                    + json.dumps(seen_blocks)
                )
    return {
        "trainable_tensor_count": len(trainable_names),
        "visual_trainable_tensor_count": len(visual),
        "sample_trainable_names": trainable_names[:30],
    }


def main() -> None:
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    random.seed(args.seed)
    np.random.seed(args.seed)
    set_seed(args.seed)

    train_image_records = read_jsonl(
        args.train_manifest,
        args.max_train_examples,
    )
    validation_image_records = read_jsonl(
        args.validation_manifest,
        args.max_validation_examples,
    )
    if args.objective == "binary":
        train_records = expand_binary_records(train_image_records)
        validation_records = expand_binary_records(validation_image_records)
    else:
        train_records = train_image_records
        validation_records = validation_image_records
    random.Random(args.seed).shuffle(train_records)
    train_dataset = Dataset.from_list(train_records)
    validation_dataset = Dataset.from_list(validation_records)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        local_files_only=True,
        use_fast=False,
    )
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    collator = QwenCompletionOnlyVisionCollator(processor)

    if args.collator_smoke_only:
        batch = collator(train_records[:2])
        supervised = (batch["labels"] != -100).sum(dim=1).tolist()
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "input_ids_shape": list(batch["input_ids"].shape),
            "pixel_values_shape": list(batch["pixel_values"].shape),
            "image_grid_thw_shape": list(batch["image_grid_thw"].shape),
            "supervised_tokens_per_row": supervised,
            "labels_finite": True,
            "processor": processor.__class__.__name__,
            "tokenizer": processor.tokenizer.__class__.__name__,
        }
        (args.output_dir / "collator_smoke.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (args.output_dir / "COMPLETE").write_text(
            report["generated_at"] + "\n",
            encoding="utf-8",
        )
        print(json.dumps(report, sort_keys=True), flush=True)
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected GPU does not support BF16")
    if args.report_to == "wandb":
        if not os.environ.get("WANDB_API_KEY"):
            raise RuntimeError(
                "WANDB_API_KEY is required when --report-to wandb"
            )
        if not args.wandb_project:
            raise ValueError(
                "--wandb-project is required when --report-to wandb"
            )
        os.environ["WANDB_PROJECT"] = args.wandb_project
        if args.wandb_entity:
            os.environ["WANDB_ENTITY"] = args.wandb_entity

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_storage=torch.bfloat16,
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": local_rank if local_rank >= 0 else 0},
        low_cpu_mem_usage=True,
        quantization_config=quantization_config,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=lora_pattern(args.adaptation_scope),
        ),
    )
    scope_report = trainable_scope_check(model, args.adaptation_scope)
    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        json.dumps(
            {
                **scope_report,
                "trainable_parameters": trainable_parameters,
                "total_parameters": total_parameters,
                "trainable_percent": (
                    100 * trainable_parameters / total_parameters
                ),
            },
            sort_keys=True,
        ),
        flush=True,
    )

    effective_examples_seen = (
        args.max_steps
        * args.gradient_accumulation_steps
        * args.per_device_train_batch_size
        * world_size
    )
    effective_window = train_records[:effective_examples_seen]
    if args.objective == "binary":
        effective_window_counts = {
            finding: {
                "examples": sum(
                    record["binary_finding"] == finding
                    for record in effective_window
                ),
                "positive_answers": sum(
                    record["binary_finding"] == finding
                    and record["binary_target"] == "YES"
                    for record in effective_window
                ),
            }
            for finding in FINDINGS
        }
    else:
        effective_window_counts = {
            finding: sum(
                finding in record["target"]["findings"]
                for record in effective_window
            )
            for finding in FINDINGS
        }
        effective_window_counts["no_selected_finding"] = sum(
            record["target"]["no_finding"] for record in effective_window
        )

    training_args = SFTConfig(
        output_dir=str(args.output_dir / "checkpoints"),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=args.learning_rate,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        bf16=True,
        tf32=True,
        max_grad_norm=0.3,
        logging_steps=1,
        eval_strategy="steps",
        eval_steps=(
            args.eval_steps
            if args.eval_steps > 0
            else max(5, args.max_steps // 2)
        ),
        save_strategy="steps",
        save_steps=(
            args.save_steps if args.save_steps > 0 else args.max_steps
        ),
        save_total_limit=args.save_total_limit,
        report_to=args.report_to,
        run_name=args.run_name,
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=None,
        shuffle_dataset=True,
        dataloader_num_workers=2,
        seed=args.seed,
        data_seed=args.seed,
        ddp_find_unused_parameters=False,
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=processor,
        data_collator=collator,
    )
    train_result = trainer.train()
    losses = finite_losses(trainer.state.log_history)
    if not losses:
        raise ValueError("No finite training losses were recorded")
    if not trainer.is_world_process_zero():
        return

    adapter_dir = args.output_dir / "adapter-final"
    trainer.save_model(str(adapter_dir))
    processor.save_pretrained(adapter_dir)
    revision_path = args.model_path / "REVISION"
    summary = {
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "run_type": "qwen3_vl_8b_qlora",
        "objective": args.objective,
        "base_model_path": str(args.model_path),
        "base_model_revision": (
            revision_path.read_text(encoding="utf-8").strip()
            if revision_path.is_file()
            else None
        ),
        "adaptation_scope": args.adaptation_scope,
        "lora_target_pattern": lora_pattern(args.adaptation_scope),
        "train_manifest": str(args.train_manifest),
        "validation_manifest": str(args.validation_manifest),
        "train_images_available": len(train_image_records),
        "validation_images": len(validation_image_records),
        "train_examples_available": len(train_records),
        "validation_examples": len(validation_records),
        "max_steps": args.max_steps,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "effective_examples_seen": (
            effective_examples_seen
        ),
        "effective_window_target_counts": effective_window_counts,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "tracking": {
            "report_to": args.report_to,
            "run_name": args.run_name,
            "wandb_project": args.wandb_project,
            "wandb_entity": args.wandb_entity,
        },
        "trainable_parameters": trainable_parameters,
        "total_parameters": total_parameters,
        "scope_report": scope_report,
        "train_result_metrics": train_result.metrics,
        "log_history": trainer.state.log_history,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "trl": trl.__version__,
            "datasets": datasets.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "world_size": world_size,
            "peak_cuda_allocated_gib": round(
                torch.cuda.max_memory_allocated() / (1024**3), 3
            ),
            "peak_cuda_reserved_gib": round(
                torch.cuda.max_memory_reserved() / (1024**3), 3
            ),
        },
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "COMPLETE").write_text(
        summary["completed_at"] + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
