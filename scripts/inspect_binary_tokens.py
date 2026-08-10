#!/usr/bin/env python3
"""Inspect candidate YES/NO answer tokenizations for a pinned local model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoProcessor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    args = parser.parse_args()
    processor = AutoProcessor.from_pretrained(
        args.model_path,
        local_files_only=True,
        use_fast=False,
    )
    tokenizer = processor.tokenizer
    candidates = ["YES", "NO", "Yes", "No", " yes", " no", " yes\n", " no\n"]
    report = {}
    for candidate in candidates:
        token_ids = tokenizer.encode(candidate, add_special_tokens=False)
        report[candidate] = {
            "token_ids": token_ids,
            "token_count": len(token_ids),
            "tokens": tokenizer.convert_ids_to_tokens(token_ids),
            "decoded": tokenizer.decode(token_ids),
        }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
