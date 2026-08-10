#!/usr/bin/env python3
"""Compare zero-shot and adapted MedGemma smoke behavior."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--adapted", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--minimum-parse-rate", type=float, default=0.95)
    parser.add_argument("--maximum-macro-f1-regression", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    adapted = json.loads(args.adapted.read_text(encoding="utf-8"))
    before = baseline["metrics"]
    after = adapted["metrics"]
    checks = {
        "same_example_count": after["examples"] == before["examples"],
        "parse_rate_at_least_minimum": (
            after["salvage_valid_rate"] >= args.minimum_parse_rate
        ),
        "strict_validity_did_not_regress": (
            after["strict_valid_rate"] >= before["strict_valid_rate"]
        ),
        "macro_f1_within_guardrail": (
            after["macro_f1_at_0_5"]
            >= before["macro_f1_at_0_5"] - args.maximum_macro_f1_regression
        ),
    }
    comparison = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "passed": all(checks.values()),
        "checks": checks,
        "baseline": {
            "strict_valid_rate": before["strict_valid_rate"],
            "salvage_valid_rate": before["salvage_valid_rate"],
            "macro_auroc": before["macro_auroc"],
            "macro_auprc": before["macro_auprc"],
            "macro_f1_at_0_5": before["macro_f1_at_0_5"],
            "exact_set_match_at_0_5": before["exact_set_match_at_0_5"],
        },
        "adapted": {
            "strict_valid_rate": after["strict_valid_rate"],
            "salvage_valid_rate": after["salvage_valid_rate"],
            "macro_auroc": after["macro_auroc"],
            "macro_auprc": after["macro_auprc"],
            "macro_f1_at_0_5": after["macro_f1_at_0_5"],
            "exact_set_match_at_0_5": after["exact_set_match_at_0_5"],
        },
        "delta": {
            metric: after[metric] - before[metric]
            for metric in (
                "strict_valid_rate",
                "salvage_valid_rate",
                "macro_auroc",
                "macro_auprc",
                "macro_f1_at_0_5",
                "exact_set_match_at_0_5",
            )
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison.json").write_text(
        json.dumps(comparison, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    def pct(value: float) -> str:
        return f"{100 * value:.1f}%"

    report = f"""# MedGemma adaptation smoke comparison

Decision gate: **{"PASS" if comparison["passed"] else "FAIL"}**

| Metric | Zero-shot | Adapted | Delta |
| --- | ---: | ---: | ---: |
| Strict JSON | {pct(before["strict_valid_rate"])} | {pct(after["strict_valid_rate"])} | {pct(comparison["delta"]["strict_valid_rate"])} |
| Recoverable JSON | {pct(before["salvage_valid_rate"])} | {pct(after["salvage_valid_rate"])} | {pct(comparison["delta"]["salvage_valid_rate"])} |
| Macro AUROC | {before["macro_auroc"]:.3f} | {after["macro_auroc"]:.3f} | {comparison["delta"]["macro_auroc"]:+.3f} |
| Macro AUPRC | {before["macro_auprc"]:.3f} | {after["macro_auprc"]:.3f} | {comparison["delta"]["macro_auprc"]:+.3f} |
| Macro F1 at 0.5 | {before["macro_f1_at_0_5"]:.3f} | {after["macro_f1_at_0_5"]:.3f} | {comparison["delta"]["macro_f1_at_0_5"]:+.3f} |
| Exact set match | {before["exact_set_match_at_0_5"]:.3f} | {after["exact_set_match_at_0_5"]:.3f} | {comparison["delta"]["exact_set_match_at_0_5"]:+.3f} |

Checks:
{chr(10).join(f"- {name}: {'PASS' if passed else 'FAIL'}" for name, passed in checks.items())}

This is a development-set smoke comparison, not a formal test-set estimate.
"""
    (args.output_dir / "comparison.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
