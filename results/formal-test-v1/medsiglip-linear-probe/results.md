# MedSigLIP Linear-Probe Formal Test

NIH ChestX-ray14 official test split: 25,596 images from 2,797 patients.

## Primary metrics

- Macro-AUROC: 0.823 (95% CI 0.814-0.830)
- Macro-AUPRC: 0.366 (95% CI 0.350-0.382)
- Macro-F1: 0.377
- Exact set match: 0.328
- Mean Brier score: 0.187
- Mean 10-bin ECE: 0.296

## Per-finding results

| Finding | AUROC | AUPRC | F1 | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|
| atelectasis | 0.760 | 0.331 | 0.370 | 0.682 | 0.706 |
| cardiomegaly | 0.885 | 0.331 | 0.284 | 0.766 | 0.842 |
| effusion | 0.820 | 0.496 | 0.521 | 0.725 | 0.765 |
| mass | 0.783 | 0.268 | 0.314 | 0.358 | 0.932 |
| pneumothorax | 0.868 | 0.405 | 0.395 | 0.881 | 0.701 |
