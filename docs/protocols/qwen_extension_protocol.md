# Frozen Qwen3-VL Adaptation Protocol

Frozen before any Qwen3-VL adapter training or adapted-Qwen test inference on
July 30, 2026.

## Question

How strong can the general-purpose `Qwen/Qwen3-VL-8B-Instruct` model become on
the same five-finding NIH ChestX-ray14 task when it receives the same 2,000
training images and 500 patient-disjoint validation images used for MedGemma
and MedSigLIP?

Knowing the other models' test scores does not expose Qwen to test labels.
Qwen training, hyperparameter selection, checkpoint selection, thresholds, and
controls remain development-only. The adapted Qwen model will be evaluated on
the official test once after its contract is locked.

## Fixed data

- Training:
  `/workspace/datasets/nih-chestxray14/prepared/v2/train_balanced_2000.jsonl`
- Validation:
  `/workspace/datasets/nih-chestxray14/prepared/v2/validation_balanced_500.jsonl`
- Official test:
  `/workspace/datasets/nih-chestxray14/prepared/formal-v1/official_test.jsonl`
- Findings: atelectasis, cardiomegaly, effusion, mass, and pneumothorax.
- Seed: 380 for the final run.
- Native pinned Qwen image processor; no test-specific preprocessing.

## Fixed model

- Base model: `Qwen/Qwen3-VL-8B-Instruct`
- Revision: `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`
- Quantization: 4-bit NF4 with double quantization and BF16 compute.
- Vision-transformer blocks remain frozen in every variant.
- LoRA rank 16, alpha 32, dropout 0.05, no bias.

## Development search

Four bounded 100-step pilots are allowed:

| Variant | LoRA scope | Learning rate |
|---|---|---:|
| language-5e-5 | text attention and MLP projections | 0.00005 |
| language-1e-4 | text attention and MLP projections | 0.00010 |
| language-merger-5e-5 | text projections plus multimodal merger projections | 0.00005 |
| language-merger-1e-4 | text projections plus multimodal merger projections | 0.00010 |

Each pilot uses batch size 1, gradient accumulation 4, completion-only loss,
and 100 optimizer steps. Pilot selection uses continuous YES/NO likelihoods on
all 500 validation images:

1. maximize macro-AUPRC;
2. then macro-AUROC;
3. then prefer language-only adaptation;
4. then prefer the lower learning rate.

## Full training and checkpoint selection

The selected pilot recipe is trained for 500 optimizer steps, consuming 2,000
effective examples. Checkpoints are retained every 100 steps.

All five checkpoints are evaluated on the same 500 validation images with the
standard binary scoring prompt. Select the checkpoint by:

1. maximum validation macro-AUPRC;
2. then macro-AUROC;
3. then the earlier checkpoint.

No checkpoint may be selected using training loss, answer-token accuracy, or
official-test metrics.

## Objective-alignment search

The zero-shot Qwen validation result is a development baseline. If no checkpoint
from the 500-step JSON-completion run exceeds its validation macro-AUPRC, the
JSON objective is treated as mismatched to the fixed binary likelihood scorer.
Before any adapted-Qwen official-test inference, one direct binary-completion
search is then allowed.

Protocol amendment, made after JSON-run validation and before any binary
training or adapted-Qwen official-test inference: checkpoint 500 exceeded the
zero-shot validation macro-AUPRC by only about 0.006, while the project question
is how strong Qwen can become. The direct binary search will therefore run as
an explicit objective-alignment comparison despite the small improvement. This
decision used validation evidence only; the official test remains unused.

The binary objective expands each of the same 2,000 training images into the
five fixed finding questions. The answer is the exact single-token label `YES`
or `NO`; no new images, labels, prompts, findings, or test information enter
training.

Four 200-step binary pilots use the same language/language-plus-merger and
5e-5/1e-4 grid. Select by full-validation macro-AUPRC, then macro-AUROC, then
language-only, then lower learning rate. A train-only H100 benchmark selected
physical batch size 4 with no gradient accumulation; this preserves the
effective batch of 4 while increasing device utilization. The selected recipe
is trained for 2,500 optimizer steps, consuming each of the 10,000
image-finding training pairs once. Evaluate checkpoints
500, 1,000, 1,500, 2,000, and 2,500 on the 500 validation images and apply the
same checkpoint-selection rule.

This contingent search is triggered and selected entirely from development
data. It does not alter the one-test-evaluation rule below.

## Scoring and control lock

The scoring prompt is:

> Is {finding} present in this chest X-ray? Answer only YES or NO.

The score is the normalized next-token probability over the exact single-token
answers `YES` and `NO`.

Per-finding thresholds maximize validation F1, breaking ties by sensitivity,
then specificity, then the higher threshold.

Before test evaluation, the selected checkpoint must pass:

- real-image macro-AUPRC at least 0.01 above shuffled images;
- real-image macro-AUPRC at least 0.01 above blank images;
- mean thresholded disagreement across the clinical and direct prompt
  paraphrases no greater than 0.25;
- mean YES/NO pair mass at least 0.90;
- finite scores and exact validation-manifest coverage.

## Test rule

After the Qwen lock is written and hashed, run exactly one official-test
evaluation using eight deterministic shards. Aggregate exact image coverage,
the same primary metrics, and 500 patient-block bootstrap replicates.

No test-driven retraining, checkpoint change, threshold change, prompt change,
or preprocessing change is allowed.

## Interpretation

The adapted Qwen result answers the practical model question under the same
small-label budget. Metrics remain agreement with report-mined NIH labels, not
diagnostic accuracy.
