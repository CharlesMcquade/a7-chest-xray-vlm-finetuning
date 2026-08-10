#!/usr/bin/env python3
"""Bounded MedGemma QLoRA training on public NIH ChestX-ray14 manifests."""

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
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    set_seed,
)
from trl import SFTConfig, SFTTrainer


SYSTEM_MESSAGE = (
    "You are evaluating a research chest X-ray dataset. Follow the requested "
    "five-label schema exactly. This is not clinical advice."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-train-examples", type=int, default=2000)
    parser.add_argument("--max-validation-examples", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--eval-steps", type=int, default=0)
    parser.add_argument("--save-steps", type=int, default=0)
    parser.add_argument("--save-total-limit", type=int, default=1)
    parser.add_argument("--seed", type=int, default=380)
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
    return json.dumps(
        {
            "findings": record["target"]["findings"],
            "no_finding": record["target"]["no_finding"],
        },
        separators=(",", ":"),
    )


class CompletionOnlyVisionCollator:
    """Process images on demand and mask every token before the assistant answer."""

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
        batch_images = []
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
                        {"type": "text", "text": target_text(example)}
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
            batch_images.append([image])

        batch = self.processor(
            text=full_texts,
            images=batch_images,
            padding=True,
            return_tensors="pt",
        )
        labels = batch["input_ids"].clone()

        for row_index, (prompt_text, images) in enumerate(
            zip(prompt_texts, batch_images)
        ):
            prompt_batch = self.processor(
                text=[prompt_text],
                images=[images],
                padding=False,
                return_tensors="pt",
            )
            prompt_length = prompt_batch["input_ids"].shape[-1]
            labels[row_index, :prompt_length] = -100

        labels[batch["attention_mask"] == 0] = -100
        tokenizer = self.processor.tokenizer
        for attribute in (
            "boi_token_id",
            "image_token_id",
            "eoi_token_id",
        ):
            token_id = getattr(tokenizer, attribute, None)
            if token_id is not None:
                labels[labels == token_id] = -100
        batch["labels"] = labels
        return batch


def finite_losses(log_history: list[dict]) -> list[float]:
    values = []
    for item in log_history:
        if "loss" in item:
            value = float(item["loss"])
            if not math.isfinite(value):
                raise ValueError(f"Non-finite training loss: {value}")
            values.append(value)
        if "eval_loss" in item:
            value = float(item["eval_loss"])
            if not math.isfinite(value):
                raise ValueError(f"Non-finite validation loss: {value}")
    return values


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected GPU does not support BF16")

    random.seed(args.seed)
    np.random.seed(args.seed)
    set_seed(args.seed)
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

    train_records = read_jsonl(args.train_manifest, args.max_train_examples)
    validation_records = read_jsonl(
        args.validation_manifest,
        args.max_validation_examples,
    )
    random.Random(args.seed).shuffle(train_records)
    effective_window = train_records[
        : args.max_steps
        * args.gradient_accumulation_steps
        * args.per_device_train_batch_size
    ]
    effective_window_counts = {
        finding: sum(
            finding in record["target"]["findings"]
            for record in effective_window
        )
        for finding in (
            "atelectasis",
            "cardiomegaly",
            "effusion",
            "mass",
            "pneumothorax",
        )
    }
    effective_window_counts["no_selected_finding"] = sum(
        record["target"]["no_finding"] for record in effective_window
    )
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

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_storage=torch.bfloat16,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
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
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=(
            r".*language_model.*\."
            r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
        ),
    )
    model = get_peft_model(model, lora_config)

    vision_trainable = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and ("vision" in name or "multi_modal_projector" in name)
    ]
    if vision_trainable:
        raise ValueError(
            "Vision or projector parameters unexpectedly trainable: "
            + json.dumps(vision_trainable[:20])
        )
    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    if trainable_parameters == 0:
        raise ValueError("LoRA attached zero trainable parameters")
    print(
        json.dumps(
            {
                "trainable_parameters": trainable_parameters,
                "total_parameters": total_parameters,
                "trainable_percent": 100 * trainable_parameters / total_parameters,
            },
            sort_keys=True,
        ),
        flush=True,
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
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=processor,
        data_collator=CompletionOnlyVisionCollator(processor),
    )
    train_result = trainer.train()
    losses = finite_losses(trainer.state.log_history)
    if not losses:
        raise ValueError("No finite training losses were recorded")

    adapter_dir = args.output_dir / "adapter-final"
    trainer.save_model(str(adapter_dir))
    processor.save_pretrained(adapter_dir)
    revision_path = args.model_path / "REVISION"
    summary = {
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "run_type": "bounded_medgemma_27b_qlora",
        "base_model_path": str(args.model_path),
        "base_model_revision": (
            revision_path.read_text(encoding="utf-8").strip()
            if revision_path.is_file()
            else None
        ),
        "train_manifest": str(args.train_manifest),
        "validation_manifest": str(args.validation_manifest),
        "train_examples_available": len(train_records),
        "validation_examples": len(validation_records),
        "max_steps": args.max_steps,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "effective_examples_seen": (
            args.max_steps
            * args.gradient_accumulation_steps
            * args.per_device_train_batch_size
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
