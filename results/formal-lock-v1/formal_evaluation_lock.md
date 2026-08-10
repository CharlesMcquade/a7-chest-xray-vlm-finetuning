# Formal Evaluation Lock

Decision: **PASS**

The official NIH test split has not been used.

## Validation comparison

| Run | Macro-AUROC | Macro-AUPRC | Brier | ECE |
|---|---:|---:|---:|---:|
| adapted-real-standard | 0.772 | 0.487 | 0.374 | 0.390 |
| adapted-shuffled-standard | 0.482 | 0.184 | 0.487 | 0.497 |
| adapted-blank-standard | 0.500 | 0.190 | 0.315 | 0.307 |
| adapted-real-clinical | 0.773 | 0.486 | 0.270 | 0.275 |
| adapted-real-direct | 0.756 | 0.456 | 0.444 | 0.458 |
| medgemma-zero-shot-real-standard | 0.761 | 0.466 | 0.370 | 0.380 |
| qwen-zero-shot-real-standard | 0.671 | 0.328 | 0.265 | 0.263 |

## Visual-evidence controls

Real minus shuffled macro-AUPRC: +0.303
Real minus blank macro-AUPRC: +0.296
Mean thresholded prompt disagreement: 0.130

## Locked thresholds

- `atelectasis`: 0.992423
- `cardiomegaly`: 0.998675
- `effusion`: 0.932453
- `mass`: 0.966914
- `pneumothorax`: 0.880797

## Gates

- all_runs_match_validation_manifest: PASS
- calibration_set_disjoint_from_smoke: PASS
- yes_no_pair_mass: PASS
- real_beats_shuffled_auprc: PASS
- real_beats_blank_auprc: PASS
- prompt_disagreement_within_guardrail: PASS
