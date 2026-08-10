#!/usr/bin/env python3
"""End-to-end synthetic test for the sharded formal-result aggregator."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


FINDINGS = [
    "atelectasis",
    "cardiomegaly",
    "effusion",
    "mass",
    "pneumothorax",
]


def main() -> None:
    code_root = Path(__file__).parent
    with tempfile.TemporaryDirectory(prefix="a7-aggregate-test-") as temp:
        root = Path(temp)
        rng = np.random.default_rng(380)
        examples = 25_596
        truth = rng.binomial(
            1,
            np.asarray([0.13, 0.04, 0.18, 0.07, 0.10]),
            size=(examples, len(FINDINGS)),
        )
        score = np.clip(
            truth * 0.65 + (1 - truth) * 0.15
            + rng.normal(scale=0.15, size=truth.shape),
            0,
            1,
        )
        manifest = root / "official_test.jsonl"
        shard_handles = []
        input_root = root / "shards"
        for shard in range(8):
            shard_dir = input_root / f"shard-{shard}"
            shard_dir.mkdir(parents=True)
            shard_handles.append(
                (shard_dir / "predictions.jsonl").open(
                    "w",
                    encoding="utf-8",
                )
            )
        try:
            with manifest.open("w", encoding="utf-8") as manifest_handle:
                for index in range(examples):
                    image_index = f"test-{index:06d}.png"
                    patient_id = f"patient-{index // 9:05d}"
                    targets = [
                        finding
                        for finding_index, finding in enumerate(FINDINGS)
                        if truth[index, finding_index]
                    ]
                    manifest_handle.write(
                        json.dumps(
                            {
                                "image_index": image_index,
                                "patient_id": patient_id,
                                "target": {"findings": targets},
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )
                    shard_handles[index % 8].write(
                        json.dumps(
                            {
                                "image_index": image_index,
                                "patient_id": patient_id,
                                "target_findings": targets,
                                "scores": {
                                    finding: float(score[index, finding_index])
                                    for finding_index, finding in enumerate(FINDINGS)
                                },
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )
        finally:
            for handle in shard_handles:
                handle.close()
        for shard in range(8):
            (input_root / f"shard-{shard}" / "COMPLETE").write_text(
                "synthetic\n",
                encoding="utf-8",
            )

        lock_file = root / "lock.json"
        lock_file.write_text(
            json.dumps(
                {
                    "formal_test_authorized": True,
                    "scoring_contract": {
                        "thresholds": {
                            finding: 0.5 for finding in FINDINGS
                        }
                    },
                },
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        output_dir = root / "summary"
        subprocess.run(
            [
                sys.executable,
                str(code_root / "aggregate_formal_test.py"),
                "--model-name",
                "synthetic",
                "--input-root",
                str(input_root),
                "--manifest",
                str(manifest),
                "--lock-file",
                str(lock_file),
                "--output-dir",
                str(output_dir),
                "--num-shards",
                "8",
                "--bootstrap-replicates",
                "10",
                "--seed",
                "380",
            ],
            check=True,
        )
        result = json.loads(
            (output_dir / "results.json").read_text(encoding="utf-8")
        )
        if result["examples"] != examples or result["macro_auroc"] < 0.9:
            raise AssertionError(result)
        if not (output_dir / "results.md").is_file():
            raise AssertionError("Missing Markdown result")
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "examples": result["examples"],
                    "macro_auroc": result["macro_auroc"],
                },
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
