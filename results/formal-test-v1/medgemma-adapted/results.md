# Formal NIH Test Results: medgemma-27b-checkpoint-100

- Images: 25,596
- Patients: 2,797
- Macro-AUROC: 0.780
- Macro-AUPRC: 0.295
- Macro-F1: 0.354
- Exact-set match: 0.297
- Mean Brier score: 0.453
- Mean 10-bin ECE: 0.478

| Finding | AUROC | AUPRC | F1 | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|
| atelectasis | 0.658 | 0.189 | 0.285 | 0.793 | 0.445 |
| cardiomegaly | 0.846 | 0.212 | 0.275 | 0.634 | 0.870 |
| effusion | 0.810 | 0.466 | 0.494 | 0.798 | 0.681 |
| mass | 0.719 | 0.196 | 0.247 | 0.484 | 0.822 |
| pneumothorax | 0.866 | 0.410 | 0.471 | 0.772 | 0.825 |

Metrics measure agreement with report-mined NIH labels, not diagnostic accuracy.
