#!/usr/bin/env python3
"""Audit the final A7 manuscript and PDF against frozen aggregate evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from pypdf import PdfReader


REQUIRED_SECTIONS = [
    "1 INTRODUCTION",
    "2 RELATED WORK",
    "3 DATA AND TASK",
    "4 METHODS",
    "5 RESULTS",
    "6 DISCUSSION",
    "7 LIMITATIONS",
    "8 REPRODUCIBILITY AND ARTIFACTS",
    "9 CONCLUSION",
    "REFERENCES",
]

STYLE_FLAGS = [
    "delve",
    "game-changer",
    "groundbreaking",
    "in conclusion",
    "it is important to note",
    "paradigm shift",
    "pivotal",
    "revolutionary",
    "transformative",
    "underscore",
]

ALLOWED_BUILD_TOKENS = {
    "COHORT_TABLE",
    "MODEL_TABLE",
    "WORKFLOW_FIGURE",
    "PAIRED_COMPARISON_FIGURE",
    "FINDING_DELTA_FIGURE",
    "CONFIRMATION_TABLE",
    "CONTROL_TABLE",
}

UNRESOLVED_FLAGS = ["TODO", "TBD", "[CITATION", "PLACEHOLDER"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manuscript", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def assert_close(actual: float, expected: float, label: str) -> None:
    if abs(actual - expected) > 1e-9:
        raise AssertionError(f"{label}: {actual} != {expected}")


def main() -> None:
    args = parse_args()
    manuscript = args.manuscript.read_text(encoding="utf-8")
    manuscript.encode("ascii")

    comparison = load_json(args.evidence_dir / "qwen_followup_comparison.json")
    specialists = load_json(args.evidence_dir / "followup_specialist_comparison.json")
    training = load_json(args.evidence_dir / "qwen_training_summary.json")
    shuffled = load_json(args.evidence_dir / "qwen_shuffled_results.json")
    followup = load_json(args.evidence_dir / "qwen_followup_results.json")

    assert comparison["examples"] == 5003
    assert comparison["patients"] == 1949
    assert comparison["pre_registered_decision"]["passed"] is True
    assert_close(
        comparison["new_minus_old_point_difference"]["global"]["macro_auprc"],
        0.011261997092628206,
        "Qwen macro-AUPRC difference",
    )
    assert_close(
        specialists["models"]["medsiglip"]["macro_auprc"],
        0.31489055502506336,
        "MedSigLIP macro-AUPRC",
    )
    assert training["trainable_parameters"] == 45934592
    assert_close(
        shuffled["metrics"]["macro_auroc"],
        0.4948424416218847,
        "Shuffled-image macro-AUROC",
    )
    mean_prevalence = sum(
        finding["prevalence"] for finding in followup["per_finding"].values()
    ) / len(followup["per_finding"])
    assert_close(mean_prevalence, 0.046811912852288626, "Macro no-skill AUPRC reference")

    reader = PdfReader(str(args.pdf))
    pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    pdf_text = re.sub(r"-\s*\n\s*", "", pdf_text)
    pdf_text = re.sub(r"\s+", " ", pdf_text)
    page_count = len(reader.pages)
    if not 5 <= page_count <= 10:
        raise AssertionError(f"Expected 5-10 pages, found {page_count}")

    first_box = reader.pages[0].mediabox
    width = float(first_box.width)
    height = float(first_box.height)
    if abs(width - 612) > 1 or abs(height - 792) > 1:
        raise AssertionError(f"Expected US Letter, found {width} x {height} points")

    metadata = reader.metadata or {}
    if metadata.get("/Title") != "Comparing fine-tuning techniques for Chest X-Ray Classification models":
        raise AssertionError("Unexpected PDF title metadata")
    if metadata.get("/Author") != "Charles Inglis":
        raise AssertionError("Unexpected PDF author metadata")

    missing_sections = [section for section in REQUIRED_SECTIONS if section not in pdf_text]
    if missing_sections:
        raise AssertionError(f"Missing PDF sections: {missing_sections}")

    required_claims = [
        "5,003 images",
        "1,949",
        "increased from 0.135 to 0.146",
        "+0.0113",
        "+0.0032 to +0.0185",
        "0.236",
        "0.315",
        "45.9 million numerical weights",
        "0.495",
        "0.0468",
        "1,881 seconds",
        "6rvgi0ag",
    ]
    compact_pdf_text = re.sub(r"\s+", "", pdf_text)
    missing_claims = [
        claim
        for claim in required_claims
        if re.sub(r"\s+", "", claim) not in compact_pdf_text
    ]
    if missing_claims:
        raise AssertionError(f"Missing audited claims: {missing_claims}")

    lower_source = manuscript.lower()
    first_person_singular = re.findall(r"\b(?:i|me|my|mine)\b", lower_source)
    if first_person_singular:
        raise AssertionError(f"First-person singular language remains: {first_person_singular}")
    if "## CCS CONCEPTS" in manuscript or "## KEYWORDS" in manuscript:
        raise AssertionError("School paper should not include CCS concepts or keyword sections")
    style_hits = [phrase for phrase in STYLE_FLAGS if phrase in lower_source]
    if style_hits:
        raise AssertionError(f"Style flags remain: {style_hits}")

    build_tokens = set(re.findall(r"\{\{([A-Z0-9_]+)\}\}", manuscript))
    if build_tokens != ALLOWED_BUILD_TOKENS:
        raise AssertionError(
            f"Unexpected build tokens: found {sorted(build_tokens)}, "
            f"expected {sorted(ALLOWED_BUILD_TOKENS)}"
        )
    unresolved_hits = [flag for flag in UNRESOLVED_FLAGS if flag in manuscript]
    if "{{" in pdf_text or "}}" in pdf_text:
        unresolved_hits.append("rendered build token")
    if unresolved_hits:
        raise AssertionError(f"Unresolved manuscript tokens: {unresolved_hits}")

    overclaims = [
        "clinically ready",
        "clinical accuracy",
        "diagnostic accuracy",
        "replaces radiologists",
        "state of the art",
    ]
    overclaim_hits = [phrase for phrase in overclaims if phrase in lower_source]
    if overclaim_hits:
        raise AssertionError(f"Unsupported claim language: {overclaim_hits}")

    citation_counts = {str(i): len(re.findall(rf"\[{i}\]", manuscript)) for i in range(1, 11)}
    missing_citations = [number for number, count in citation_counts.items() if count == 0]
    if missing_citations:
        raise AssertionError(f"Missing citations: {missing_citations}")

    word_count = len(re.findall(r"\b[\w'-]+\b", manuscript))
    if not 3000 <= word_count <= 6000:
        raise AssertionError(f"Unexpected manuscript word count: {word_count}")

    result = {
        "status": "pass",
        "page_count": page_count,
        "page_size_points": [width, height],
        "manuscript_word_count": word_count,
        "required_sections": REQUIRED_SECTIONS,
        "citation_counts": citation_counts,
        "style_flags": style_hits,
        "first_person_singular": first_person_singular,
        "unresolved_tokens": unresolved_hits,
        "unsupported_claim_language": overclaim_hits,
        "validated_build_tokens": sorted(build_tokens),
        "manuscript_sha256": sha256(args.manuscript),
        "pdf_sha256": sha256(args.pdf),
        "evidence_sha256": {
            name: sha256(args.evidence_dir / name)
            for name in [
                "qwen_followup_comparison.json",
                "followup_specialist_comparison.json",
                "qwen_training_summary.json",
                "qwen_shuffled_results.json",
                "qwen_followup_results.json",
            ]
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
