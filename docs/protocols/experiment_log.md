# Experiment Log and Evidence Register

This is the chronological, auditable record for the AI W380H high-risk
project. The Kubernetes PVC is the system of record for model weights, raw
public-data predictions, and full run artifacts. This repository retains code,
aggregate exports, report sources, and links to the W&B visualization layer.

## Boundaries and infrastructure

- Dataset: public NIH ChestX-ray14 only.
- Local MIMIC-IV data under `3.1/` was not opened, sampled, scanned, counted,
  hashed, or processed.
- Execution environment: an isolated Kubernetes namespace on a GPU cluster.
- Namespace: `a7-radiology-vlm`.
- Storage: 500 GiB RWX PVC `a7-radiology-workspace`.
- Compute: eight H100 80 GB GPUs were used for project jobs. Internal cluster,
  organization, scheduling, and unrelated-workload identifiers are omitted.

## Data and model acquisition

- NIH ChestX-ray14: 112,120 images downloaded and verified on the project PVC.
- Primary model: `google/medgemma-27b-it`, pinned revision
  `2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f`.
- General VLM control: `Qwen/Qwen3-VL-8B-Instruct`, pinned revision
  `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`.
- Frozen encoder baseline: `google/medsiglip-448`, pinned revision
  `9cea28a1a1195f665105faa6e8544c112fd960a4`.
- Selected findings: atelectasis, cardiomegaly, effusion, mass, and
  pneumothorax.
- Development design: 2,000 class-aware training images and 500
  patient-disjoint validation images derived from the official training
  partition.

## Zero-shot smoke gate

The 50-image class-enriched development smoke test passed the execution gate.
It was used for pipeline verification and checkpoint selection, not as a formal
performance estimate.

| Model | Macro-AUROC | Macro-AUPRC | Macro-F1 | Exact set match |
|---|---:|---:|---:|---:|
| MedSigLIP zero-shot | 0.672 | 0.431 | 0.420 | 0.200 |
| MedGemma zero-shot | 0.557 | 0.262 | 0.278 | 0.180 |
| Qwen3-VL zero-shot | 0.521 | 0.228 | 0.107 | 0.240 |

The generative models completed all 50 cases. MedGemma responses required a
salvage parser in the initial zero-shot format, which motivated exact binary
YES/NO likelihood scoring for formal probability metrics.

## MedGemma QLoRA training

- Method: 4-bit NF4 QLoRA with BF16 compute and a frozen vision encoder.
- Trainable parameters: 113,516,544 of 8,038,849,136 parameters visible to the
  training wrapper.
- Run: 2,000 effective examples, 500 optimizer steps, one H100 80 GB.
- Runtime: 977.99 seconds; peak CUDA allocation 27.24 GiB.
- Final aggregate training loss: 0.156.
- Step-500 validation loss: 0.132.
- Step-500 teacher-forced validation answer-token accuracy: 0.943.

Answer-token accuracy is optimization telemetry under teacher forcing. It is
not diagnostic accuracy and is not used as the primary recognition result.

## Checkpoint selection

Checkpoints 100 through 500 were evaluated on the same 50-image development
smoke set. The predeclared selection rule required at least 95% strict JSON
validity, then maximized macro-AUPRC, then macro-AUROC, then preferred the
earlier checkpoint.

Checkpoint 100 was selected:

- strict JSON validity: 1.000;
- macro-AUROC: 0.646;
- macro-AUPRC: 0.345;
- macro-F1: 0.428;
- exact set match: 0.300.

Later checkpoints regressed on recognition metrics despite similar
teacher-forced token accuracy. This is evidence that language-model training
telemetry alone did not identify the best visual classifier.

## Continuous-score validation and controls

The locked scorer asks one binary question per finding and uses the normalized
next-token probability over the exact single-token answers `YES` and `NO`.
Both tokens were verified as single tokenizer tokens for MedGemma and Qwen.

All seven runs used the same 500-image, patient-disjoint validation set:

| Run | Macro-AUROC | Macro-AUPRC | Brier | ECE |
|---|---:|---:|---:|---:|
| Adapted MedGemma, real images | 0.772 | 0.487 | 0.374 | 0.390 |
| Adapted MedGemma, shuffled images | 0.482 | 0.184 | 0.487 | 0.497 |
| Adapted MedGemma, blank images | 0.500 | 0.190 | 0.315 | 0.307 |
| Adapted MedGemma, clinical prompt | 0.773 | 0.486 | 0.270 | 0.275 |
| Adapted MedGemma, direct prompt | 0.756 | 0.456 | 0.444 | 0.458 |
| MedGemma zero-shot, real images | 0.761 | 0.466 | 0.370 | 0.380 |
| Qwen3-VL zero-shot, real images | 0.671 | 0.328 | 0.265 | 0.263 |

Visual-evidence and robustness gates:

- real minus shuffled macro-AUPRC: +0.303;
- real minus blank macro-AUPRC: +0.296;
- mean thresholded prompt disagreement: 0.130;
- required minimum control delta: 0.010;
- maximum allowed prompt disagreement: 0.250;
- YES/NO probability-pair mass check: passed.

All gates passed. This strongly rejects the failure mode in which performance
comes only from label prevalence or prompt priors. It does not prove clinically
valid localization or causal visual reasoning.

## Frozen formal contract

Checkpoint 100, the standard binary prompt, scoring rule, findings, and
per-finding validation thresholds were frozen before the official test
manifest was materialized:

| Finding | Locked threshold |
|---|---:|
| Atelectasis | 0.992423 |
| Cardiomegaly | 0.998675 |
| Effusion | 0.932453 |
| Mass | 0.966914 |
| Pneumothorax | 0.880797 |

The formal lock SHA-256 was
`bfc49c4c0dad5b208845712cb655f1066df95d37f25a00112571a5e19c11582d`.

## Official test evaluation

After the formal gate passed, the official NIH test manifest was materialized:

- 25,596 images;
- 2,797 patients;
- manifest SHA-256
  `91986eeb49134c3daf7bbf6063d6be04f955130240f52e275bb57dcf032fbd08`.

The selected MedGemma checkpoint completed eight deterministic shards, one per
project H100. The aggregate verified exact coverage of the formal manifest and
used 500 patient-block bootstrap replicates.

| Metric | Estimate | Patient-block 95% CI |
|---|---:|---:|
| Macro-AUROC | 0.780 | 0.772-0.788 |
| Macro-AUPRC | 0.295 | 0.281-0.311 |
| Macro-F1 | 0.354 | not bootstrapped in the single-model summary |
| Exact set match | 0.297 | not bootstrapped in the single-model summary |
| Mean Brier score | 0.453 | not bootstrapped in the single-model summary |
| Mean 10-bin ECE | 0.478 | not bootstrapped in the single-model summary |

Per-finding discrimination:

| Finding | AUROC | AUPRC | F1 |
|---|---:|---:|---:|
| Atelectasis | 0.658 | 0.189 | 0.285 |
| Cardiomegaly | 0.846 | 0.212 | 0.275 |
| Effusion | 0.810 | 0.466 | 0.494 |
| Mass | 0.719 | 0.196 | 0.247 |
| Pneumothorax | 0.866 | 0.410 | 0.471 |

The formal result is stored in
`results/formal-test-v1/medgemma-adapted/`.

## MedSigLIP linear-probe baseline

The baseline froze the MedSigLIP encoder, L2-normalized 1,152-dimensional image
embeddings, and fit one class-balanced logistic regression per finding.
Regularization and thresholds were selected using only the 2,000-image
training and 500-image validation sets.

The separate baseline lock passed every gate:

- train and validation manifests verified;
- patient sets disjoint;
- model revision consistent;
- both classes present for each validation finding;
- all scores finite;
- official test labels not used for fitting or selection.

Validation selected global `C=1.0` with macro-AUROC 0.840 and macro-AUPRC
0.601. The one-shot official-test result was:

| Metric | Estimate | Patient-block 95% CI |
|---|---:|---:|
| Macro-AUROC | 0.823 | 0.814-0.830 |
| Macro-AUPRC | 0.366 | 0.350-0.382 |
| Macro-F1 | 0.377 | paired CI reported below |
| Exact set match | 0.328 | paired CI reported below |
| Mean Brier score | 0.187 | paired CI reported below |
| Mean 10-bin ECE | 0.296 | paired CI reported below |

The lock and result are stored in `results/medsiglip-probe-lock-v1/` and
`results/formal-test-v1/medsiglip-linear-probe/`.

## Paired formal-test comparison

A paired analysis recomputed both models on the same 25,596 ordered images and
resampled the same 2,797 patient blocks 500 times. Differences below are
MedSigLIP minus adapted MedGemma.

| Metric | Difference | Paired patient-block 95% CI |
|---|---:|---:|
| Macro-AUROC | +0.043 | +0.037 to +0.049 |
| Macro-AUPRC | +0.071 | +0.061 to +0.080 |
| Macro-F1 | +0.023 | +0.015 to +0.030 |
| Exact set match | +0.032 | +0.019 to +0.042 |
| Mean Brier score | -0.266 | -0.272 to -0.259 |
| Mean 10-bin ECE | -0.182 | -0.189 to -0.174 |

MedSigLIP had clear AUROC and AUPRC advantages for atelectasis,
cardiomegaly, effusion, and mass. Pneumothorax discrimination was tied:
AUROC difference +0.002 (95% CI -0.006 to +0.010) and AUPRC difference
-0.005 (-0.029 to +0.020).

The result is stored in `results/formal-test-v1/paired-comparison/`.

## Error patterns and representative cases

The corrected aggregate analysis separates original NIH `No Finding` images
from images that have none of the five selected targets but do have other
report-mined findings.

| Five-label stratum | N | MedGemma exact | MedSigLIP exact |
|---|---:|---:|---:|
| Multiple selected findings | 2,852 | 0.188 | 0.229 |
| One selected finding | 7,284 | 0.113 | 0.248 |
| Original `No Finding` | 9,861 | 0.467 | 0.431 |
| Other findings only | 5,599 | 0.292 | 0.302 |

MedSigLIP's largest exact-match gain occurred on single-target images. On
original `No Finding` images, MedGemma more often made all five negative
decisions correctly, although MedSigLIP had higher per-label Hamming accuracy.

The pneumothorax threshold illustrates why ranking and fixed-threshold metrics
must be separated. AUROC/AUPRC were tied, but the validation-selected
MedSigLIP threshold predicted 9,206 positives versus 2,665 report-mined
positives, reducing test F1 relative to MedGemma.

Thirty high-margin representative cases were exported with both models'
scores, thresholds, report-mined targets, and images. They are descriptive
examples, not radiologist-confirmed diagnostic errors, and are stored in
`results/formal-test-v1/error-analysis-v2/`.

## Validation-only data-scaling sensitivity

The frozen MedSigLIP probe reused locked `C=1.0` across whole-patient training
subsets and five deterministic seeds. Official-test labels were not used.

| Target images | Median validation AUROC | Median validation AUPRC |
|---:|---:|---:|
| 250 | 0.802 | 0.534 |
| 500 | 0.821 | 0.565 |
| 1,000 | 0.832 | 0.585 |
| 2,000 | 0.840 | 0.601 |

The monotonic curve had not saturated at 2,000 images. This supports a
data-efficiency conclusion and motivates more labeled data before more
language-side adaptation.

## Radiologist-label sensitivity status

Google documents an 810-image, five-radiologist, all-findings ChestX-ray14
reference set in
`all_findings_expert_labels/test_labels.csv`. The access form was submitted,
but both direct-object and authenticated-console access returned
`storage.objects.get` permission errors. No authoritative mirror was found, so
no substitute label file was used.

This stress test is blocked by the provider's object permissions and remains an
optional extension. It is not part of the locked primary result.

## Experiment tracking

- W&B project:
  <https://wandb.ai/coreweave1/ai-w380h-radiology-vlm>
- Training and checkpoint backfill:
  <https://wandb.ai/coreweave1/ai-w380h-radiology-vlm/runs/stz23lr0>
- Validation controls and formal lock:
  <https://wandb.ai/coreweave1/ai-w380h-radiology-vlm/runs/wx7z67nf>
- Adapted MedGemma formal test:
  <https://wandb.ai/coreweave1/ai-w380h-radiology-vlm/runs/ev6q0d4d>
- MedSigLIP linear-probe formal test:
  <https://wandb.ai/coreweave1/ai-w380h-radiology-vlm/runs/2l34vasi>
- Paired formal comparison and aggregate error analysis:
  <https://wandb.ai/coreweave1/ai-w380h-radiology-vlm/runs/3vwh09vv>
- Validation-only MedSigLIP data scaling:
  <https://wandb.ai/coreweave1/ai-w380h-radiology-vlm/runs/njokprue>
- Qwen JSON-completion full LoRA:
  <https://wandb.ai/coreweave1/ai-w380h-radiology-vlm/runs/q8uixmww>
- Qwen direct-binary primary full LoRA:
  <https://wandb.ai/coreweave1/ai-w380h-radiology-vlm/runs/u2cjst3m>
- Qwen direct-binary four-GPU backup/reproducibility run:
  <https://wandb.ai/coreweave1/ai-w380h-radiology-vlm/runs/463w2esz>
- Qwen locked formal result, three-model paired comparison, and aggregate
  error analysis:
  <https://wandb.ai/coreweave1/ai-w380h-radiology-vlm/runs/p4mpko76>

Only aggregate public NIH artifacts are uploaded. Raw predictions, images, and
adapter weights remain on the project PVC.

## Interpretation guardrails

- ChestX-ray14 labels were mined from reports and are noisy. Metrics quantify
  agreement with those labels, not diagnostic accuracy.
- The training sample is intentionally small and class-aware; it is not the
  natural training distribution.
- Thresholds are validation-specific and may not transfer to another hospital,
  scanner population, or label definition.
- This is a course research prototype and is not for clinical use.

## Qwen3-VL extension: development evidence

The general-purpose comparison uses `Qwen/Qwen3-VL-8B-Instruct` at revision
`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`. The complete Qwen protocol,
including the validation-only objective-alignment amendment, is frozen in
`docs/qwen_extension_protocol.md`. No adapted-Qwen official-test inference has
been run.

### Zero-shot development baseline

On the fixed 500-image validation set, the unadapted Qwen binary likelihood
scorer reached macro-AUROC 0.671 and macro-AUPRC 0.328.

### JSON-completion LoRA

Four 100-step pilots selected language-plus-merger LoRA at learning rate
`5e-5`. The pilot validation results were:

| Recipe | Macro-AUROC | Macro-AUPRC |
|---|---:|---:|
| Language, `5e-5` | 0.662 | 0.313 |
| Language, `1e-4` | 0.664 | 0.316 |
| Language plus merger, `5e-5` | 0.662 | 0.316 |
| Language plus merger, `1e-4` | 0.663 | 0.312 |

The selected recipe was trained for 500 steps. Checkpoint selection on the
same validation set produced:

| Checkpoint | Macro-AUROC | Macro-AUPRC |
|---:|---:|---:|
| 100 | 0.669 | 0.321 |
| 200 | 0.678 | 0.331 |
| 300 | 0.681 | 0.332 |
| 400 | 0.680 | 0.334 |
| 500 | 0.681 | 0.334 |

Checkpoint 500 is the current best JSON-completion checkpoint by the frozen
selection rule. Its AUPRC gain over zero-shot is small, about 0.006.

The completed training run ended with training loss 0.136 and validation loss
0.152. Its validation answer-token accuracy was 0.926, but that number measures
format-token prediction rather than abnormality detection and is not used for
model selection.

### Direct YES/NO LoRA

The objective-alignment experiment expands the same 2,000 training images into
10,000 fixed image-finding pairs. Four 200-step pilots selected language-only
LoRA at learning rate `5e-5`:

| Recipe | Macro-AUROC | Macro-AUPRC | Mean Brier | Mean ECE |
|---|---:|---:|---:|---:|
| Language, `5e-5` | 0.670 | 0.304 | 0.151 | 0.089 |
| Language, `1e-4` | 0.639 | 0.283 | not used | not used |
| Language plus merger, `5e-5` | 0.667 | 0.303 | not used | not used |
| Language plus merger, `1e-4` | 0.638 | 0.281 | not used | not used |

The selected recipe is being trained for one pass over all 10,000 pairs, with
validation at steps 500, 1,000, 1,500, 2,000, and 2,500. The first checkpoint
result is:

| Checkpoint | Macro-AUROC | Macro-AUPRC | Mean Brier | Mean ECE |
|---:|---:|---:|---:|---:|
| 500 | 0.665 | 0.317 | 0.170 | 0.144 |
| 1,000 | 0.687 | 0.354 | 0.157 | 0.110 |
| 1,500 | 0.678 | 0.340 | 0.143 | 0.057 |
| 2,000 | 0.694 | 0.362 | 0.144 | 0.074 |
| 2,500 | 0.693 | 0.361 | 0.146 | 0.083 |

Checkpoint 500 was better calibrated than the JSON model but was not a better
discriminator than zero-shot or the selected JSON checkpoint. By checkpoint
1,000, both macro-AUROC and macro-AUPRC exceeded the Qwen zero-shot and selected
JSON-completion results. This is evidence that the direct objective needs more
than its 200-step pilot or first 500 full-run steps before it becomes useful.
Later checkpoints remain development experiments, and the best checkpoint is
not locked until the frozen 500-step checkpoint grid is complete.
Checkpoint 1,500 improved Brier score and ECE but lost AUROC and AUPRC relative
to checkpoint 1,000. Checkpoint 1,000 therefore remains the current leader;
the calibration improvement at step 1,500 does not override the frozen
AUPRC-first selection rule.
Checkpoint 2,000 recovered and exceeded checkpoint 1,000 on both primary
discrimination metrics, while retaining good calibration. It is the current
leader. Checkpoint 2,500 was slightly lower on both AUROC and AUPRC, so the
frozen rule selects checkpoint 2,000.

The completed primary run updated 43,646,976 LoRA parameters, consumed each of
the 10,000 image-finding pairs once, and ended with training loss 0.134 and
50-image held-out smoke loss 0.203. These loss values are optimization
diagnostics; checkpoint selection uses the full 500-image validation AUROC and
AUPRC above.

### Direct-Qwen pretest lock

The selected checkpoint-2,000 adapter passed every validation-only gate:

- real-image macro-AUPRC 0.362 versus 0.179 for shuffled images and 0.190 for
  blank images;
- real-minus-shuffled AUPRC +0.183 and real-minus-blank AUPRC +0.172;
- mean thresholded decision disagreement across two prompt paraphrases 0.110,
  below the frozen 0.25 maximum;
- mean YES/NO pair probability mass 0.9995, above the 0.90 minimum;
- exact 500-image coverage and finite scores and metrics.

The lock was written before any adapted-Qwen official-test inference and
authorizes one eight-shard test evaluation.

### Direct-Qwen formal test

The one authorized Qwen test evaluation covered all 25,596 official-test
images from 2,797 patients exactly once. The aggregate result was:

| Metric | Estimate |
|---|---:|
| Macro-AUROC | 0.687 |
| Macro-AUPRC | 0.202 |
| Macro-F1 | 0.269 |
| Exact set match | 0.201 |
| Mean Brier score | 0.089 |
| Mean 10-bin ECE | 0.032 |

Per-finding discrimination:

| Finding | AUROC | AUPRC | F1 |
|---|---:|---:|---:|
| Atelectasis | 0.597 | 0.159 | 0.260 |
| Cardiomegaly | 0.721 | 0.150 | 0.184 |
| Effusion | 0.729 | 0.337 | 0.410 |
| Mass | 0.655 | 0.149 | 0.178 |
| Pneumothorax | 0.731 | 0.217 | 0.311 |

Fine-tuning therefore produced a real Qwen validation gain and passed strong
image-dependence controls, but the discrimination gain did not transfer at a
competitive level to the untouched natural-prevalence test set. The test
AUROC/AUPRC remain below adapted MedGemma (0.780/0.295) and the MedSigLIP
linear probe (0.823/0.366).

The paired patient-block comparison quantified the gaps:

| Difference | Macro-AUROC | Macro-AUPRC |
|---|---:|---:|
| Qwen minus adapted MedGemma | -0.093 (-0.103 to -0.085) | -0.093 (-0.105 to -0.082) |
| Qwen minus MedSigLIP | -0.137 (-0.145 to -0.128) | -0.164 (-0.176 to -0.153) |

The paired intervals excluded zero for both metrics and for every individual
finding. Qwen's clear advantage was probability calibration: Brier 0.089 and
ECE 0.032, compared with 0.453/0.478 for MedGemma and 0.187/0.296 for
MedSigLIP.

Validation-selected thresholds transferred poorly from the class-aware
500-image validation sample to the natural-prevalence test set. Qwen predicted
mass in 9,242 images versus 1,748 report-mined positives, effusion in 13,964
versus 4,658, and atelectasis in 16,955 versus 3,279. This explains much of
the weak thresholded F1 and exact-set match, but it does not explain away the
threshold-free AUROC/AUPRC gaps.

The resulting conclusion is specific:

- direct binary QLoRA is materially better than zero-shot and JSON-completion
  Qwen on validation;
- Qwen learned image-dependent signal and produced unusually well-calibrated
  probabilities;
- with only 2,000 unique training X-rays and a frozen vision tower, it is not
  competitive with the radiology-specific models for abnormality ranking;
- the next high-value experiment is a larger patient-disjoint, natural-
  prevalence training/calibration design with bounded vision-side LoRA, not
  whole-model fine-tuning on the same 2,000 images.

### Throughput and numerical checks

Training physical-batch benchmarks on one H100 measured 1.127, 1.635, 2.411,
and 2.929 examples per second for physical batch sizes 1, 2, 4, and 8. Batch
size 4 was chosen for the direct run because it preserves the frozen global
batch of 4 with good throughput and ample memory margin.

A four-GPU distributed smoke test, using one example per GPU and the same
global batch of 4, reached 4.348 examples per second. A distributed full run is
being retained as Spot-interruption protection while the earlier single-GPU
run remains ahead in wall-clock progress because of distributed startup cost.
As a reproducibility check, its checkpoint 500 reached macro-AUROC 0.666 and
macro-AUPRC 0.320, close to the single-GPU checkpoint-500 result of 0.665 and
0.317.

Batched evaluation was not adopted. On a 50-image comparison, batch-eight
scoring differed from the established single-image scorer by as much as 0.0312
in an individual probability. Formal validation and test scoring therefore
retain the previously validated single-image numerical path and use independent
GPU shards for parallelism.

## Qwen natural-prevalence and vision-side follow-up

### Frozen design and split

The follow-up protocol was frozen on 2026-07-30 before any follow-up model
predictions. It asks whether more independent natural-prevalence data and
bounded vision-side QLoRA improve Qwen's five-finding ranking.

The deterministic patient-block split uses only the NIH official training
partition and excludes all 2,109 patients from the earlier Qwen development
experiment. Whole remaining patients were ordered by seeded SHA-256 without
using labels and assigned in the pre-registered order:

| Cohort | Images | Patients |
|---|---:|---:|
| Confirmation | 5,003 | 1,949 |
| Calibration | 2,000 | 805 |
| Validation | 2,005 | 801 |
| Training | 10,001 | 3,885 |

The four cohorts have zero patient overlap. The old official test is excluded,
and the confirmation manifest is protected by its frozen SHA-256 hash and a
one-look open record.

### Adapter scope verification

Live model inspection established that this Qwen3-VL-8B vision tower has 27
blocks. The vision-side adapter therefore targets exactly blocks 23 through
26, not an assumed generic block count. A one-step H100 smoke run confirmed:

- 45,934,592 trainable LoRA parameters;
- 48 trainable visual tensors;
- vision adapters only in blocks 23-26 and the multimodal merger modules;
- no earlier vision block trainable;
- finite train and teacher-forced validation loss.

Four pre-registered 1,000-step pilots compare language-only, language plus
mergers, and two learning rates for language plus mergers plus the final four
vision blocks. Pilot selection uses only the fixed 1,011-image validation
subset and ranks candidates by macro-AUPRC, macro-AUROC, then Brier score.

Training uses physical batches for throughput. All discrimination,
calibration, control, and confirmation scoring retain the previously validated
single-image numerical path because the earlier batch-eight scoring audit
found a maximum individual probability difference of 0.0312.

### Follow-up pilot result

All four 1,000-step pilots completed without restart. On the frozen 1,011-image
natural-prevalence pilot-validation subset:

| Recipe | Scope | LR | Macro-AUROC | Macro-AUPRC | Brier |
|---|---|---:|---:|---:|---:|
| language-control | language | 5e-5 | 0.749 | 0.171 | 0.0440 |
| language-merger | language + merger | 5e-5 | 0.749 | 0.167 | 0.0442 |
| vision4-low | language + merger + vision 23-26 | 2e-5 | 0.743 | 0.167 | 0.0437 |
| vision4-standard | language + merger + vision 23-26 | 5e-5 | **0.755** | **0.180** | **0.0427** |

`vision4-standard` won the pre-registered primary metric and both tie-breakers.
This is early evidence that bounded vision adaptation adds signal beyond
language-only data scaling, although the margin is modest and the pilot subset
is not the final confirmation cohort. The winning recipe was restarted from
the frozen base model for one distributed full pass over all 50,005
image-finding pairs.

### Pre-validation operational deviation

The full run completed all 782 planned updates and wrote the pre-registered
checkpoints at steps 156, 312, 468, 624, and 780. Hugging Face Trainer then
also wrote an automatic final `checkpoint-782`. Because retention had been set
to five, that sixth write evicted `checkpoint-156` before any full-validation
predictions were produced.

This was detected and recorded before checkpoint validation. The final
`checkpoint-782` is not substituted into selection because it was not a
pre-registered candidate. Full validation therefore compares only the four
remaining pre-registered checkpoints: 312, 468, 624, and 780. The frozen
protocol and confirmation cohort remain unchanged and unopened. This omission
reduces early-stopping coverage and is a limitation, but it does not use
validation or confirmation outcomes to alter the candidate set.

### Full-run checkpoint selection

All four retained pre-registered checkpoints completed exact-coverage,
single-image scoring on the 2,005-image, 801-patient validation cohort:

| Step | Macro-AUROC | Macro-AUPRC | Brier | ECE |
|---:|---:|---:|---:|---:|
| 312 | 0.743 | 0.164 | **0.0404** | **0.0265** |
| 468 | 0.741 | 0.161 | 0.0438 | 0.0491 |
| 624 | 0.753 | 0.162 | 0.0422 | 0.0269 |
| 780 | **0.754** | **0.170** | 0.0413 | 0.0270 |

Checkpoint 780 won the frozen primary metric and also had the strongest
macro-AUROC. It is therefore the locked candidate for the remaining control,
calibration, and confirmation stages. Confirmation data remained unopened
during this selection.

### Lock, confirmation, and conclusion

The selected checkpoint passed every pre-confirmation gate:

- validation AUPRC 0.170 versus 0.0479 with shuffled images and 0.0458 with a
  blank image;
- independent calibration AUROC 0.758, AUPRC 0.163, Brier 0.0442, and ECE
  0.0233;
- normalized YES/NO probability mass 0.99974;
- exact manifest coverage and frozen hashes;
- no prior confirmation look.

The confirmation cohort was then opened exactly once. It contained 5,003
images from 1,949 patients. New and prior Qwen were both scored with the same
eight-shard, batch-one path.

| Model | Macro-AUROC | Macro-AUPRC | Macro-F1 | Exact match | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Prior Qwen | 0.708 | 0.135 | 0.171 | 0.435 | 0.043 | 0.039 |
| Follow-up Qwen | **0.711** | **0.146** | **0.184** | **0.590** | 0.043 | **0.025** |

Follow-up minus prior macro-AUPRC was +0.0113. Its paired patient-block
bootstrap 95% interval was +0.0032 to +0.0185, so the pre-registered success
criterion passed. The macro-AUROC difference was +0.0029 with interval -0.0066
to +0.0131 and was not statistically clear.

The improvement was not uniform. Atelectasis and effusion improved clearly;
mass was uncertain; cardiomegaly AUPRC declined; and pneumothorax point
estimates declined with intervals crossing zero.

Descriptive same-cohort specialist results were:

| Model | Macro-AUROC | Macro-AUPRC | Macro-F1 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Follow-up Qwen | 0.711 | 0.146 | 0.184 | **0.043** | **0.025** |
| Adapted MedGemma | 0.828 | 0.236 | 0.288 | 0.310 | 0.339 |
| MedSigLIP probe | **0.864** | **0.315** | **0.313** | 0.120 | 0.247 |

Qwen remained significantly behind both specialists in macro-AUROC and
macro-AUPRC, while retaining substantially better raw probability
calibration. The conclusion is frozen in
`docs/qwen_followup_conclusion.md`.

The complete evidence bundle was logged to:

- W&B project: https://wandb.ai/coreweave1/ai-w380h-radiology-vlm
- confirmation run:
  https://wandb.ai/coreweave1/ai-w380h-radiology-vlm/runs/6rvgi0ag
