#!/usr/bin/env python3
"""Static safety and completeness checks for the public research release."""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

REQUIRED = (
    "README.md",
    "LICENSE",
    "docs/EXCLUDED_MATERIALS.md",
    "docs/PHASE_ONE.md",
    "docs/REPRODUCTION.md",
    "k8s/README.md",
    "runtime/requirements-train.txt",
    "runtime/requirements-synthetic.txt",
    "scripts/train_qwen_qlora.py",
    "scripts/train_medgemma_qlora.py",
    "scripts/evaluate_medsiglip_probe.py",
    "k8s/base.yaml",
    "k8s/qwen-followup-full-v1.yaml",
    "results/qwen-followup-submission-v1/followup_specialist_comparison.json",
    "paper/fine_tuning_helps_specialization_wins.md",
    "paper/fine_tuning_helps_specialization_wins.pdf",
)

FORBIDDEN_PARTS = {
    ".venv",
    "data",
    "datasets",
    "models",
    "checkpoints",
    "predictions",
    "embeddings",
    "representative_images",
    "3.1",
}

FORBIDDEN_SUFFIXES = {
    ".dcm",
    ".dicom",
    ".jpg",
    ".jpeg",
    ".parquet",
    ".safetensors",
    ".ckpt",
    ".pth",
    ".pt",
}

SECRET_PATTERNS = {
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    "GitHub token": re.compile(r"\b(?:ghp|github_pat)_[A-Za-z0-9_]{20,}\b"),
    "W&B key": re.compile(
        r"(?:WANDB_API_KEY|wandb_api_key|api_key)\s*[=:]\s*[\"']?[a-f0-9]{40}\b",
        re.IGNORECASE,
    ),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}

INTERNAL_ENVIRONMENT_PATTERNS = {
    "internal Kubernetes tenant namespace": re.compile(
        r"\btenant-[a-z0-9]+-[a-z0-9-]+\b", re.IGNORECASE
    ),
    "internal Kubernetes context": re.compile(
        r"\b[a-z0-9-]+-usc\d+[a-z]?_[A-Z0-9-]+\b", re.IGNORECASE
    ),
}

TEXT_SUFFIXES = {
    "",
    ".csv",
    ".json",
    ".jsonl",
    ".md",
    ".py",
    ".sh",
    ".tex",
    ".txt",
    ".yaml",
    ".yml",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    errors: list[str] = []

    for relative in REQUIRED:
        if not (ROOT / relative).is_file():
            errors.append(f"missing required file: {relative}")

    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if ".git" in relative.parts:
            continue
        parts = set(relative.parts)
        if parts & FORBIDDEN_PARTS:
            errors.append(f"forbidden path component: {relative}")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            errors.append(f"forbidden artifact type: {relative}")
        if path.suffix.lower() == ".png" and relative.parts[0] != "results":
            errors.append(f"PNG outside aggregate results: {relative}")
        if path.stat().st_size > 25 * 1024 * 1024:
            errors.append(f"file exceeds 25 MiB release limit: {relative}")
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(content):
                errors.append(f"possible {label} in {relative}")
        for label, pattern in INTERNAL_ENVIRONMENT_PATTERNS.items():
            if pattern.search(content):
                errors.append(f"possible {label} in {relative}")
        for selector in re.findall(r"^\s+([^\s:]+/node-pool):", content, re.MULTILINE):
            if selector != "example.org/node-pool":
                errors.append(f"non-public node selector in {relative}")
        for storage_class in re.findall(
            r"^\s*storageClassName:\s*([^\s#]+)", content, re.MULTILINE
        ):
            if storage_class != "replace-with-rwx-storage-class":
                errors.append(f"non-public storage class in {relative}")

    evidence = ROOT / "results/qwen-followup-submission-v1/followup_specialist_comparison.json"
    if evidence.is_file():
        text = evidence.read_text(encoding="utf-8")
        for expected in ('"examples": 5003', '"patients": 1949', '"passed": true'):
            if expected not in text:
                errors.append(f"frozen comparison missing marker {expected}")

    manifest_names: set[str] = set()
    configmap_refs: set[str] = set()
    for manifest in (ROOT / "k8s").glob("*.yaml"):
        content = manifest.read_text(encoding="utf-8")
        name = re.search(r"^metadata:\s*\n\s+name:\s+(\S+)", content, re.MULTILINE)
        if name:
            manifest_names.add(name.group(1))
        configmap_refs.update(
            re.findall(
                r"configMap:\s*\n\s+name:\s+([A-Za-z0-9.-]+)",
                content,
            )
        )

    helper = (ROOT / "tools/apply_configmaps.sh").read_text(encoding="utf-8")
    supplied_configmaps = set(
        re.findall(r"apply_(?:map|scripts)\s+([A-Za-z0-9.-]+)", helper)
    )
    supplied_configmaps.update(
        re.findall(r"create configmap\s+([A-Za-z0-9.-]+)", helper)
    )
    for name in sorted(configmap_refs - supplied_configmaps):
        errors.append(f"ConfigMap has no helper definition: {name}")

    for document in ("docs/REPRODUCTION.md", "docs/PHASE_ONE.md"):
        content = (ROOT / document).read_text(encoding="utf-8")
        for name in sorted(set(re.findall(r"job/([A-Za-z0-9.-]+)", content))):
            if name not in manifest_names:
                errors.append(f"documented Job has no manifest: {document}: {name}")

    if errors:
        print("Release verification FAILED:")
        for error in errors:
            print(f"- {error}")
        return 1

    paper = ROOT / "paper/fine_tuning_helps_specialization_wins.pdf"
    print("Release verification passed.")
    print(f"Root: {ROOT}")
    print(f"Paper SHA-256: {sha256(paper)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
