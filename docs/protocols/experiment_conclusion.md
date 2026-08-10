# Experiment Conclusion Freeze

> Historical baseline freeze. The completed natural-prevalence, vision-side
> Qwen follow-up supersedes the Qwen recommendation in this file. Use
> [`qwen_followup_conclusion.md`](qwen_followup_conclusion.md) as the current
> experiment conclusion.

Frozen July 30, 2026, after the complete three-model official-test comparison,
paired patient-block bootstrap, Qwen objective-alignment experiment, error
analysis, validation controls, and validation-only data-scaling sensitivity.

## Answer

For five report-mined NIH ChestX-ray14 findings under a 2,000-image supervised
budget, a frozen task-aligned MedSigLIP image encoder plus simple
class-balanced linear probes produced the best abnormality ranking. It beat
both a 27B MedGemma adapted with language-side QLoRA and a general-purpose
Qwen3-VL-8B adapted with direct binary QLoRA.

The two QLoRA results are informative rather than simply negative. Both models
learned image-dependent signal, and Qwen produced the best calibrated
probabilities by a large margin. Neither general-purpose/language-generative
approach matched the task-aligned image representation for AUROC or AUPRC.
Model size and available H100 compute were therefore not the limiting factors;
representation choice, vision adaptation, label volume, and prevalence design
mattered more.

## Decisive evidence

Both formal models used the same 25,596 official-test images and 2,797 patient
blocks. Neither model used test labels for fitting, hyperparameter selection,
checkpoint selection, or thresholds.

| Metric | Adapted MedGemma | MedSigLIP probe | Qwen3-VL-8B |
|---|---:|---:|---:|
| Macro-AUROC | 0.780 | 0.823 | 0.687 |
| Macro-AUPRC | 0.295 | 0.366 | 0.202 |
| Macro-F1 | 0.354 | 0.377 | 0.269 |
| Exact set match | 0.297 | 0.328 | 0.201 |
| Mean Brier score | 0.453 | 0.187 | 0.089 |
| Mean 10-bin ECE | 0.478 | 0.296 | 0.032 |

MedSigLIP clearly improved AUROC and AUPRC for atelectasis, cardiomegaly,
effusion, and mass relative to MedGemma. Pneumothorax was tied between those
two models. Qwen was lower on AUROC and AUPRC for every finding.

Paired patient-block intervals made the Qwen gaps unambiguous:

- Qwen minus MedGemma macro-AUROC -0.093 (95% CI -0.103 to -0.085)
  and macro-AUPRC -0.093 (-0.105 to -0.082).
- Qwen minus MedSigLIP macro-AUROC -0.137 (-0.145 to -0.128)
  and macro-AUPRC -0.164 (-0.176 to -0.153).

## What the QLoRA experiments accomplished

- MedGemma QLoRA corrected the strict-output-format failure and improved
  validation macro-AUPRC from 0.466 zero-shot to 0.487 adapted.
- Direct binary Qwen QLoRA improved validation macro-AUROC/AUPRC from
  0.671/0.328 zero-shot to 0.694/0.362.
- Qwen's real-image validation AUPRC exceeded shuffled and blank controls by
  0.183 and 0.172, showing that the gain depended on image content.
- Qwen's 0.089 test Brier score and 0.032 ECE show that its probability scale
  transferred unusually well even though its ranking did not.
- Both experiments showed why training loss and answer-token accuracy cannot
  select a medical image classifier: checkpoint-level AUROC/AUPRC moved
  differently from those optimization diagnostics.

QLoRA therefore added real signal to both generative VLMs, but not enough to
beat the simpler task-aligned representation.

## Failure pattern

MedGemma's scores were extremely high for several findings and required
validation thresholds from 0.881 to 0.999. On test it substantially
overpredicted atelectasis, effusion, and mass, consistent with its poor Brier
score and ECE.

MedSigLIP was better overall but not uniformly better at every operating point.
For pneumothorax it predicted 9,206 positives against 2,665 report-mined
positives. Its ranking remained strong, but the validation-selected F1
threshold transferred poorly. This separates representation quality from
deployment threshold quality.

Qwen's probabilities were well calibrated, but F1-maximizing thresholds from
the class-aware validation set transferred poorly to natural test prevalence.
It predicted mass in 9,242 images against 1,748 labels, effusion in 13,964
against 4,658, and atelectasis in 16,955 against 3,279. This explains its weak
thresholded F1 and exact-set match, but not its threshold-free AUROC/AUPRC gap.

## Data-efficiency result

With the already locked `C=1.0`, patient-grouped MedSigLIP validation AUPRC
rose monotonically from 0.534 at roughly 250 training images to 0.601 at
2,000. The encoder baseline had not saturated. For Qwen, a full pass over the
same 2,000 unique images improved validation discrimination but left a large
test gap.

The next well-supported Qwen experiment is therefore more patient-disjoint
images at natural prevalence, a separate natural-prevalence threshold-
calibration cohort, and bounded LoRA on the last vision blocks plus multimodal
merger. Whole-model fine-tuning on the same 2,000 images is lower priority
because it increases overfitting capacity without adding independent image
evidence.

## What is not concluded

- These metrics are agreement with report-mined NIH labels, not diagnostic
  accuracy.
- Visual null controls demonstrate image dependence but not localization or
  clinically faithful reasoning.
- The result does not establish performance at another hospital, prevalence,
  scanner mix, or label definition.
- The 30 exported image cases are descriptive examples and were not
  radiologist re-read.
- No subgroup fairness conclusion was tested.

## Radiologist-label sensitivity

Google documents an all-findings expert-label file for 810 official-test PA
images. The access form was submitted, but the linked GCS object denies
`storage.objects.get`, including through the authenticated console. No
unverified mirror was substituted.

This add-on remains blocked by upstream access. Its absence limits clinical
interpretation but does not invalidate the locked comparison against the
dataset's stated labels.

## Readiness decision

The core experimental evidence is complete and supports a coherent report.
The three-model comparison now answers the motivating question directly:
Qwen is trainable and exceptionally well calibrated, but under this small-data
protocol the radiology-specific encoder is decisively better for abnormality
ranking.

Report and presentation generation can begin after this conclusion is
accepted. Vision-side Qwen adaptation and a larger natural-prevalence training
cohort are valuable follow-up experiments, not prerequisites for the current
assignment conclusion. The expert-label analysis should be added later if
Google fixes the object permission, but it is not required to establish the
primary method-comparison result.
