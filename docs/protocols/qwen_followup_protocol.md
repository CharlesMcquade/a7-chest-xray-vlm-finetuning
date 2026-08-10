# Qwen radiology follow-up protocol

Frozen before generating any follow-up model predictions: 2026-07-30

## Question

Does a larger, natural-prevalence training cohort and bounded vision-side
adaptation make Qwen3-VL-8B materially better at ranking five NIH
ChestX-ray14 findings than the earlier language-only QLoRA experiment?

This is a research comparison against report-mined dataset labels, not a
clinical-performance or deployment claim.

## Data partition

The source population is the NIH official training partition. The NIH official
test partition used in the earlier experiment is excluded from every
follow-up decision and is not reused as the confirmation set.

Before looking at any follow-up predictions:

1. Exclude every patient present in the earlier 2,000-image training manifest
   or 500-image validation manifest.
2. Hash each remaining patient ID with SHA-256 using the fixed seed `380` and
   namespace `qwen-followup-v1`.
3. Sort patients by that hash.
4. Assign whole patients, in order, until reaching or slightly exceeding:
   - 5,000 natural-prevalence images for the one-look confirmation holdout;
   - 2,000 natural-prevalence images for threshold calibration;
   - 2,000 natural-prevalence images for validation and model selection;
   - 10,000 natural-prevalence images for training.
5. Leave all remaining patients unused.

The slight count overrun allowed by whole-patient assignment is accepted. No
cohort may be changed based on label prevalence or model performance. The
generated manifests, audit, protocol, and SHA-256 checksums form the frozen
split record.

## Fixed target and prompt

The target findings remain:

- atelectasis
- cardiomegaly
- effusion
- mass
- pneumothorax

Training uses the direct binary objective from the prior experiment. Each
image expands to five questions of the form:

`Is <finding> present in this chest X-ray? Answer only YES or NO.`

No new prompt search is permitted.

## Bounded recipe comparison

All candidates start from the same frozen Qwen3-VL-8B-Instruct revision and
use rank-16 NF4 QLoRA. Four 1,000-step pilots are permitted:

| Candidate | LoRA scope | Learning rate |
| --- | --- | ---: |
| language-control | language model | 5e-5 |
| language-merger | language model and multimodal mergers | 5e-5 |
| vision4-low | language model, multimodal mergers, last 4 vision blocks | 2e-5 |
| vision4-standard | language model, multimodal mergers, last 4 vision blocks | 5e-5 |

The pilots use the same deterministic prefix of the training example order
and a fixed, approximately 1,000-image patient-block subset of the validation
cohort. The selected recipe is the one with the highest macro validation
AUPRC; macro AUROC, then lower Brier score, are fixed tie-breakers. No candidate
may be added after seeing these results.

## Full training and checkpoint selection

The selected recipe is restarted from the frozen base model and trained for
one pass over all 50,000 image-finding pairs from the 10,000-image training
cohort. Five equally spaced checkpoints are evaluated on the full validation
cohort. Selection again uses macro AUPRC, macro AUROC, and lower Brier score in
that order.

The following visual-evidence controls must pass on validation before the
confirmation holdout is opened:

- real-image AUPRC exceeds shuffled-image AUPRC;
- real-image AUPRC exceeds blank-image AUPRC;
- the score changes when the requested finding changes;
- at least 99% of YES/NO probability mass lies on the two answer tokens.

## Calibration and lock

Finding-specific thresholds are fitted only on the separate calibration
cohort after the adapter and checkpoint are selected. Calibration data cannot
change the recipe, checkpoint, prompt, or model weights. The adapter revision,
manifest checksums, scoring code, prompts, thresholds, and metric code are
then locked.

## Confirmation and decision rule

The 5,000-image confirmation cohort is scored once after the lock passes.
Primary metrics are macro AUROC and macro AUPRC with patient-block bootstrap
95% confidence intervals. Brier score and ECE describe calibration; F1 and
exact-match accuracy are threshold-dependent secondary metrics.

The follow-up supports the claim that the new Qwen procedure improved only if
the paired patient-block 95% confidence interval for new minus old Qwen is
above zero for macro AUPRC on the new confirmation cohort. For a fair paired
comparison, the frozen earlier checkpoint is also scored on this new holdout
only after the new procedure is locked. MedGemma and MedSigLIP may be scored
there as descriptive baselines, but their results cannot affect the Qwen lock.

There is one confirmation look. Any subsequent change is a new experiment
requiring a new untouched patient cohort.
