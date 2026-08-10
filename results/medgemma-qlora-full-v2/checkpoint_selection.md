# MedGemma Full-Run Checkpoint Selection

## Predeclared rule

Require strict JSON validity of at least 95%; among passing checkpoints, maximize macro-AUPRC, then macro-AUROC, then prefer the earlier step.

## Comparison on the held-out 50-image generation set

| Model | Strict JSON | Macro-AUROC | Macro-AUPRC | Macro-F1 | Exact set |
|---|---:|---:|---:|---:|---:|
| zero_shot | 0.000 | 0.557 | 0.262 | 0.278 | 0.180 |
| checkpoint_100 | 1.000 | 0.646 | 0.345 | 0.428 | 0.300 |
| checkpoint_200 | 1.000 | 0.620 | 0.297 | 0.395 | 0.280 |
| checkpoint_300 | 1.000 | 0.618 | 0.314 | 0.371 | 0.280 |
| checkpoint_400 | 1.000 | 0.611 | 0.298 | 0.355 | 0.260 |
| checkpoint_500 | 1.000 | 0.601 | 0.287 | 0.346 | 0.260 |

## Selected checkpoint

`checkpoint-100`

Selection uses generated labels on patient-disjoint held-out images. Teacher-forced token accuracy is retained as optimization telemetry, not interpreted as clinical or label accuracy.
