#!/usr/bin/env python3
"""Create the report figure for MedGemma optimization and checkpoint quality."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    args = parse_args()
    validation = read_csv(args.results_dir / "validation_curve.csv")
    checkpoints = [
        row
        for row in read_csv(args.results_dir / "checkpoint_comparison.csv")
        if row["step"]
    ]

    steps = [int(row["step"]) for row in validation]
    validation_loss = [float(row["validation_loss"]) for row in validation]
    token_accuracy = [
        float(row["validation_token_accuracy"]) for row in validation
    ]
    macro_auprc = [float(row["macro_auprc"]) for row in checkpoints]
    macro_f1 = [float(row["macro_f1_at_0_5"]) for row in checkpoints]

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)

    axes[0].plot(
        steps,
        validation_loss,
        marker="o",
        color="#2C6E9B",
        linewidth=2,
        label="Validation loss",
    )
    axes[0].set(
        title="Teacher-forced validation loss",
        xlabel="Optimizer step",
        ylabel="Cross-entropy loss",
        xticks=steps,
    )
    axes[0].grid(alpha=0.25)

    axes[1].plot(
        steps,
        token_accuracy,
        marker="o",
        color="#6C757D",
        linewidth=2,
        label="Answer-token accuracy",
    )
    axes[1].plot(
        steps,
        macro_auprc,
        marker="o",
        color="#D1495B",
        linewidth=2,
        label="Generated-label macro-AUPRC",
    )
    axes[1].plot(
        steps,
        macro_f1,
        marker="o",
        color="#2A9D8F",
        linewidth=2,
        label="Generated-label macro-F1",
    )
    axes[1].scatter(
        [100],
        [macro_auprc[0]],
        s=110,
        facecolors="none",
        edgecolors="#111111",
        linewidths=1.5,
        zorder=5,
        label="Selected checkpoint",
    )
    axes[1].set(
        title="Token fidelity and recognition diverge",
        xlabel="Optimizer step",
        ylabel="Metric value",
        xticks=steps,
        ylim=(0.25, 1.0),
    )
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, loc="best")

    figure.suptitle(
        "MedGemma 27B QLoRA: later checkpoints preserve JSON tokens but lose label quality",
        fontsize=12,
    )
    for suffix in ("png", "pdf"):
        figure.savefig(
            args.results_dir / f"training_and_checkpoint_metrics.{suffix}",
            dpi=220,
            bbox_inches="tight",
        )
    plt.close(figure)


if __name__ == "__main__":
    main()
