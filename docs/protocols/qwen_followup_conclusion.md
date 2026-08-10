# Qwen Vision-Side Follow-up Conclusion Freeze

Frozen after the single pre-registered confirmation look on July 31, 2026.
This is the current conclusion for the Qwen follow-up. The earlier
`experiment_conclusion.md` remains the historical baseline experiment record.

## Answer

Yes: legitimate fine-tuning made Qwen3-VL-8B measurably better at ranking five
report-mined chest X-ray findings. The improvement is statistically supported,
but modest and uneven. It does not make Qwen competitive with the
radiology-oriented comparison models for discrimination.

On the 5,003-image, 1,949-patient confirmation cohort, the new Qwen adapter
improved macro-AUPRC from 0.135 to 0.146. The paired patient-block bootstrap
95% confidence interval for the improvement was +0.003 to +0.019, entirely
above zero, so the pre-registered success criterion passed. Macro-AUROC moved
from 0.708 to 0.711, but its interval crossed zero.

The most defensible conclusion is therefore not “Qwen caught the specialist
models.” It is:

> More independent natural-prevalence data plus bounded vision-side QLoRA
> produced a real overall precision-recall improvement over the earlier Qwen
> adapter, while radiology-specific representations retained a large ranking
> advantage.

## Frozen experimental design

- Model: Qwen3-VL-8B-Instruct, 4-bit NF4 QLoRA.
- Adapted scope: language modules, multimodal mergers, and only vision blocks
  23 through 26.
- Trainable parameters: 45,934,592, or 1.45% of the loaded model parameters.
- Training cohort: 10,001 images from 3,885 patients, expanded to 50,005
  image-finding binary pairs.
- Validation cohort: 2,005 images from 801 patients.
- Calibration cohort: 2,000 images from 805 patients.
- Confirmation cohort: 5,003 images from 1,949 patients.
- All cohorts are whole-patient and mutually disjoint. Patients from the
  earlier Qwen development experiment were excluded.
- Selection, calibration, and confirmation used the audited single-image
  scoring path. Training used physical batches for throughput.
- Confirmation was opened exactly once after model, checkpoint, thresholds,
  controls, manifests, and hashes were locked.

Four pre-registered recipe pilots selected language plus merger plus the last
four vision blocks at learning rate 5e-5. A fresh one-pass, eight-GPU full run
then trained for 782 optimizer steps. Checkpoint 780 won full validation.

## Primary confirmation result

| Metric | Prior Qwen | Follow-up Qwen | New minus old |
|---|---:|---:|---:|
| Macro-AUROC | 0.708 | 0.711 | +0.003 |
| Macro-AUPRC | 0.135 | 0.146 | +0.011 |
| Macro-F1 | 0.171 | 0.184 | +0.013 |
| Exact-set match | 0.435 | 0.590 | +0.155 |
| Mean Brier score | 0.043 | 0.043 | approximately unchanged |
| Mean 10-bin ECE | 0.039 | 0.025 | -0.014 |

Paired patient-block bootstrap intervals:

- Macro-AUPRC improvement: +0.011 point estimate, 95% CI +0.003 to +0.019.
  This passed the pre-registered criterion.
- Macro-AUROC improvement: +0.003, 95% CI -0.007 to +0.013. This was not a
  statistically clear improvement.

The result is heterogeneous:

- Atelectasis improved in both AUPRC (+0.025) and AUROC (+0.038), with both
  paired intervals above zero.
- Effusion improved in AUPRC (+0.035) and AUROC (+0.012), again with both
  intervals above zero.
- Mass increased slightly, but its intervals crossed zero.
- Cardiomegaly AUPRC declined by 0.005; its paired interval ended just below
  zero.
- Pneumothorax declined in the point estimates, but its intervals crossed zero.

The improvement is therefore real at the five-finding macro level, driven
mainly by atelectasis and effusion, not a uniform gain across abnormalities.

## Integrity and calibration checks

Before confirmation, the selected checkpoint achieved validation
macro-AUPRC 0.170 and macro-AUROC 0.754. Its AUPRC fell to 0.0479 when images
were shuffled and 0.0458 with blank images. This demonstrates that its ranking
depends on the matched X-ray content rather than only finding priors or prompt
language.

On the independent calibration cohort it achieved macro-AUROC 0.758,
macro-AUPRC 0.163, Brier 0.0442, and ECE 0.0233. Thresholds were fitted there
once and then applied unchanged to confirmation. Mean normalized YES/NO
probability mass was 0.99974.

## Specialist comparison on the same confirmation cohort

| Model | Macro-AUROC | Macro-AUPRC | Macro-F1 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Follow-up Qwen3-VL-8B | 0.711 | 0.146 | 0.184 | 0.043 | 0.025 |
| Adapted MedGemma | 0.828 | 0.236 | 0.288 | 0.310 | 0.339 |
| MedSigLIP linear probe | **0.864** | **0.315** | **0.313** | 0.120 | 0.247 |

The ranking gaps are decisive:

- Qwen minus MedGemma macro-AUPRC was -0.089, with 95% CI -0.119 to -0.066.
- Qwen minus MedSigLIP macro-AUPRC was -0.169, with 95% CI -0.208 to -0.136.
- The corresponding macro-AUROC intervals were also entirely below zero.

Qwen nevertheless retained the best raw probability calibration by a wide
margin. This separates two useful properties: MedSigLIP and MedGemma rank
abnormalities better, while Qwen's normalized YES/NO scores transfer more
cleanly as probabilities under this protocol.

MedSigLIP also extracted frozen image embeddings at roughly 30-33
images/second per GPU, versus roughly one image/second for the generative
scorers. For a fixed-label classification system, it is both more accurate and
far more computationally efficient.

## Operational deviations

Two deviations were recorded before their outputs could influence a decision:

1. Hugging Face Trainer wrote an automatic final checkpoint 782 after the five
   planned checkpoint writes. With retention limited to five, this evicted
   checkpoint 156. Full validation therefore compared only the four remaining
   pre-registered checkpoints (312, 468, 624, and 780); checkpoint 782 was not
   substituted.
2. The first confirmation launch requested too much CPU for eight pods, so only
   seven GPUs could schedule. It was stopped at about 2% progress and restarted
   with lower CPU requests. Partial outputs were overwritten. Model, data,
   scoring, shard membership, and the one-look confirmation record were
   unchanged.

Neither deviation used observed performance to change a model, threshold,
cohort, or decision rule.

## What this does and does not establish

The follow-up establishes that bounded vision-side QLoRA plus more independent
data can improve a general-purpose VLM on this fixed-label chest X-ray task. It
also establishes that the improvement is too small to erase the advantage of
task-aligned radiology representations.

It does not establish diagnostic accuracy. NIH labels are report-mined and
noisy; no radiologist re-read was available. It does not establish
localization, causal visual reasoning, fairness, external-hospital
generalization, or readiness for clinical use.

## Recommended project conclusion

For the assignment, use MedSigLIP as the best method for fixed-label
abnormality recognition, MedGemma as a stronger generative medical baseline,
and Qwen as the most informative adaptation experiment:

- Qwen is trainable and the fine-tuning follow-up succeeded.
- Vision-side adaptation improves overall precision-recall ranking.
- The gain is finding-specific and does not make Qwen the best classifier.
- Specialized image representations remain the better engineering choice for
  this narrow task.
- Qwen's calibration and flexible language interface remain valuable if the
  project later expands beyond a fixed finding list.

The experiment is now complete enough to support report and presentation
generation without claiming that every Qwen metric improved.

## Tracking

- W&B project: https://wandb.ai/coreweave1/ai-w380h-radiology-vlm
- Follow-up confirmation run:
  https://wandb.ai/coreweave1/ai-w380h-radiology-vlm/runs/6rvgi0ag
