#!/usr/bin/env python3
"""Combine zero-shot smoke results and evaluate the smoke decision gate."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


MODELS = ["medsiglip", "qwen", "medgemma"]
GENERATIVE_MODELS = ["qwen", "medgemma"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--expected-examples", type=int, default=50)
    parser.add_argument("--minimum-parse-rate", type=float, default=0.95)
    return parser.parse_args()


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def main() -> None:
    args = parse_args()
    reports = {}
    failures = []
    for model in MODELS:
        result_path = args.run_root / model / "results.json"
        complete_path = args.run_root / model / "COMPLETE"
        if not result_path.is_file() or not complete_path.is_file():
            failures.append(f"{model}: missing result or completion marker")
            continue
        report = json.loads(result_path.read_text(encoding="utf-8"))
        reports[model] = report
        metrics = report["metrics"]
        if metrics["examples"] != args.expected_examples:
            failures.append(
                f"{model}: expected {args.expected_examples} examples, "
                f"found {metrics['examples']}"
            )
        if (
            model in GENERATIVE_MODELS
            and metrics["salvage_valid_rate"] < args.minimum_parse_rate
        ):
            failures.append(
                f"{model}: parse rate {metrics['salvage_valid_rate']:.3f} "
                f"is below {args.minimum_parse_rate:.3f}"
            )

    passed = not failures and len(reports) == len(MODELS)
    combined = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "decision_gate": {
            "name": "zero_shot_smoke",
            "passed": passed,
            "expected_examples_per_model": args.expected_examples,
            "minimum_generative_parse_rate": args.minimum_parse_rate,
            "failures": failures,
        },
        "models": reports,
        "interpretation": {
            "scope": "class-enriched 50-image derived-validation smoke sample",
            "formal_test_result": False,
            "official_test_split_used": False,
            "thresholds_locked": False,
        },
    }
    (args.run_root / "summary.json").write_text(
        json.dumps(combined, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    table_rows = []
    for model in MODELS:
        metrics = reports[model]["metrics"]
        table_rows.append(
            "| "
            + " | ".join(
                [
                    model,
                    (
                        "n/a"
                        if model == "medsiglip"
                        else percent(metrics["strict_valid_rate"])
                    ),
                    (
                        "n/a"
                        if model == "medsiglip"
                        else percent(metrics["salvage_valid_rate"])
                    ),
                    number(metrics["macro_auroc"]),
                    number(metrics["macro_auprc"]),
                    number(metrics["macro_f1_at_0_5"]),
                    number(metrics["exact_set_match_at_0_5"]),
                    f"{metrics['mean_latency_seconds']:.3f}s",
                ]
            )
            + " |"
        )

    report_md = f"""# Zero-shot smoke test

Generated: {combined["generated_at"]}

Decision gate: **{"PASS" if passed else "FAIL"}**

| Model | Strict JSON | Recoverable JSON | Macro AUROC | Macro AUPRC | Macro F1 | Exact set | Mean latency |
| --- | --- | --- | --- | --- | --- | --- | --- |
{chr(10).join(table_rows)}

## Interpretation

- Every model used the same {args.expected_examples}-image, patient-separated,
  class-enriched validation manifest.
- MedSigLIP produces continuous similarity scores rather than JSON.
- Strict JSON measures exact contract compliance. Recoverable JSON also accepts
  a valid object wrapped in Markdown code fences.
- These values verify the pipeline and expose baseline behavior; they are not
  formal test-set estimates, and the 0.5 threshold has not been tuned.
- The official NIH test split was not used.

## Gate failures

{"None." if not failures else chr(10).join(f"- {failure}" for failure in failures)}
"""
    (args.run_root / "summary.md").write_text(report_md, encoding="utf-8")
    print(report_md)
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
