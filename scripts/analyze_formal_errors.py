#!/usr/bin/env python3
"""Aggregate and export representative paired formal-test error cases."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


sys.path.insert(0, "/opt/a7-compare")
from compare_formal_models import (  # noqa: E402
    FINDINGS,
    load_medgemma,
    load_medsiglip_embeddings,
    read_json,
    read_jsonl,
    score_medsiglip,
    sha256,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--medgemma-root", type=Path, required=True)
    parser.add_argument("--medgemma-lock", type=Path, required=True)
    parser.add_argument("--medsiglip-root", type=Path, required=True)
    parser.add_argument("--medsiglip-lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--cases-per-category", type=int, default=2)
    return parser.parse_args()


def complexity_stratum(row: dict) -> str:
    selected = len(row["target"]["findings"])
    all_findings = set(row["all_dataset_findings"])
    if selected == 0 and all_findings == {"No Finding"}:
        return "original_no_finding"
    if selected == 0:
        return "other_findings_only"
    if selected == 1:
        return "one_target_finding"
    if selected >= 2:
        return "multiple_target_findings"
    raise ValueError(f"Unhandled target structure: {row['image_index']}")


def safe_case_name(
    finding: str,
    category: str,
    rank: int,
    image_index: str,
) -> str:
    return f"{finding}__{category}__{rank:02d}__{image_index}"


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.manifest)
    if len(rows) != 25_596:
        raise ValueError("Formal manifest must contain exactly 25,596 images")
    truth = np.asarray(
        [
            [
                int(finding in set(row["target"]["findings"]))
                for finding in FINDINGS
            ]
            for row in rows
        ],
        dtype=np.uint8,
    )
    medgemma_lock = read_json(args.medgemma_lock)
    medsiglip_lock = read_json(args.medsiglip_lock)
    medgemma_score, _ = load_medgemma(
        args.medgemma_root,
        rows,
        args.num_shards,
    )
    embeddings, _ = load_medsiglip_embeddings(
        args.medsiglip_root,
        rows,
        truth,
        args.num_shards,
    )
    medsiglip_score, _ = score_medsiglip(
        embeddings,
        medsiglip_lock,
    )
    thresholds = {
        "medgemma_adapted": {
            finding: float(
                medgemma_lock["scoring_contract"]["thresholds"][finding]
            )
            for finding in FINDINGS
        },
        "medsiglip_linear_probe": {
            finding: float(medsiglip_lock["thresholds"][finding])
            for finding in FINDINGS
        },
    }
    predictions = {
        "medgemma_adapted": np.column_stack(
            [
                medgemma_score[:, index]
                >= thresholds["medgemma_adapted"][finding]
                for index, finding in enumerate(FINDINGS)
            ]
        ),
        "medsiglip_linear_probe": np.column_stack(
            [
                medsiglip_score[:, index]
                >= thresholds["medsiglip_linear_probe"][finding]
                for index, finding in enumerate(FINDINGS)
            ]
        ),
    }

    finding_summary = {}
    representative = []
    output_images = args.output_dir / "representative_images"
    output_images.mkdir(parents=True, exist_ok=True)
    for finding_index, finding in enumerate(FINDINGS):
        medgemma_correct = (
            predictions["medgemma_adapted"][:, finding_index]
            == truth[:, finding_index]
        )
        medsiglip_correct = (
            predictions["medsiglip_linear_probe"][:, finding_index]
            == truth[:, finding_index]
        )
        categories = {
            "both_correct": medgemma_correct & medsiglip_correct,
            "medsiglip_only_correct": ~medgemma_correct & medsiglip_correct,
            "medgemma_only_correct": medgemma_correct & ~medsiglip_correct,
            "both_wrong": ~medgemma_correct & ~medsiglip_correct,
        }
        finding_summary[finding] = {
            category: int(mask.sum())
            for category, mask in categories.items()
        }
        finding_summary[finding].update(
            {
                "label_positive": int(truth[:, finding_index].sum()),
                "medgemma_predicted_positive": int(
                    predictions["medgemma_adapted"][:, finding_index].sum()
                ),
                "medsiglip_predicted_positive": int(
                    predictions["medsiglip_linear_probe"][
                        :, finding_index
                    ].sum()
                ),
            }
        )

        medgemma_margin = np.abs(
            medgemma_score[:, finding_index]
            - thresholds["medgemma_adapted"][finding]
        )
        medsiglip_margin = np.abs(
            medsiglip_score[:, finding_index]
            - thresholds["medsiglip_linear_probe"][finding]
        )
        confidence = medgemma_margin + medsiglip_margin
        for category in (
            "medsiglip_only_correct",
            "medgemma_only_correct",
            "both_wrong",
        ):
            indices = np.flatnonzero(categories[category])
            ranked = sorted(
                indices.tolist(),
                key=lambda index: confidence[index],
                reverse=True,
            )[: args.cases_per_category]
            for rank, row_index in enumerate(ranked, start=1):
                source = Path(rows[row_index]["image_path"])
                if not source.is_file():
                    raise FileNotFoundError(source)
                case_name = safe_case_name(
                    finding,
                    category,
                    rank,
                    rows[row_index]["image_index"],
                )
                destination = output_images / case_name
                shutil.copy2(source, destination)
                representative.append(
                    {
                        "finding": finding,
                        "category": category,
                        "rank": rank,
                        "image_index": rows[row_index]["image_index"],
                        "patient_id": str(rows[row_index]["patient_id"]),
                        "exported_image": str(destination),
                        "target": int(truth[row_index, finding_index]),
                        "selected_target_findings": rows[row_index][
                            "target"
                        ]["findings"],
                        "all_dataset_findings": rows[row_index][
                            "all_dataset_findings"
                        ],
                        "complexity_stratum": complexity_stratum(
                            rows[row_index]
                        ),
                        "medgemma": {
                            "score": float(
                                medgemma_score[row_index, finding_index]
                            ),
                            "threshold": thresholds[
                                "medgemma_adapted"
                            ][finding],
                            "predicted": int(
                                predictions["medgemma_adapted"][
                                    row_index, finding_index
                                ]
                            ),
                        },
                        "medsiglip": {
                            "score": float(
                                medsiglip_score[row_index, finding_index]
                            ),
                            "threshold": thresholds[
                                "medsiglip_linear_probe"
                            ][finding],
                            "predicted": int(
                                predictions["medsiglip_linear_probe"][
                                    row_index, finding_index
                                ]
                            ),
                        },
                    }
                )

    strata = {}
    stratum_names = sorted({complexity_stratum(row) for row in rows})
    for stratum in stratum_names:
        mask = np.asarray(
            [complexity_stratum(row) == stratum for row in rows],
            dtype=bool,
        )
        entry = {"examples": int(mask.sum())}
        for model, predicted in predictions.items():
            entry[model] = {
                "exact_set_match": float(
                    np.all(predicted[mask] == truth[mask], axis=1).mean()
                ),
                "hamming_accuracy": float(
                    (predicted[mask] == truth[mask]).mean()
                ),
                "mean_predicted_findings": float(
                    predicted[mask].sum(axis=1).mean()
                ),
            }
        strata[stratum] = entry

    generated_at = datetime.now(timezone.utc).isoformat()
    result = {
        "generated_at": generated_at,
        "dataset": "NIH ChestX-ray14 official test split",
        "examples": len(rows),
        "findings": FINDINGS,
        "finding_error_overlap": finding_summary,
        "complexity_strata": strata,
        "representative_case_count": len(representative),
        "representative_cases_per_finding_category": (
            args.cases_per_category
        ),
        "limitations": [
            "Reference labels are report-mined rather than radiologist-adjudicated.",
            "Representative cases are selected by model confidence margin and are descriptive, not an unbiased performance estimate.",
            "No clinical interpretation is inferred from the image examples.",
        ],
        "artifacts": {
            "manifest": str(args.manifest),
            "manifest_sha256": sha256(args.manifest),
            "medgemma_lock_sha256": sha256(args.medgemma_lock),
            "medsiglip_lock_sha256": sha256(args.medsiglip_lock),
        },
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (args.output_dir / "representative_cases.jsonl").open(
        "w",
        encoding="utf-8",
    ) as handle:
        for row in representative:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    lines = [
        "# Formal-Test Error Analysis",
        "",
        "Counts compare thresholded predictions against the report-mined NIH "
        "labels. Representative images are descriptive examples only.",
        "",
        "## Per-finding paired correctness",
        "",
        "| Finding | Label + | MedGemma pred + | MedSigLIP pred + | "
        "MedSigLIP only correct | MedGemma only correct | Both wrong |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for finding in FINDINGS:
        item = finding_summary[finding]
        lines.append(
            f"| {finding} | {item['label_positive']:,} | "
            f"{item['medgemma_predicted_positive']:,} | "
            f"{item['medsiglip_predicted_positive']:,} | "
            f"{item['medsiglip_only_correct']:,} | "
            f"{item['medgemma_only_correct']:,} | "
            f"{item['both_wrong']:,} |"
        )
    lines.extend(
        [
            "",
            "## Five-label complexity strata",
            "",
            "| Stratum | N | MedGemma exact | MedSigLIP exact | "
            "MedGemma hamming | MedSigLIP hamming |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for stratum, item in strata.items():
        lines.append(
            f"| {stratum} | {item['examples']:,} | "
            f"{item['medgemma_adapted']['exact_set_match']:.3f} | "
            f"{item['medsiglip_linear_probe']['exact_set_match']:.3f} | "
            f"{item['medgemma_adapted']['hamming_accuracy']:.3f} | "
            f"{item['medsiglip_linear_probe']['hamming_accuracy']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"Exported {len(representative)} representative disagreement/"
            "error images with model scores and thresholds.",
            "",
            "These are agreement errors against report-mined labels, not "
            "confirmed diagnostic errors.",
            "",
        ]
    )
    (args.output_dir / "results.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    (args.output_dir / "COMPLETE").write_text(
        generated_at + "\n",
        encoding="utf-8",
    )
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
