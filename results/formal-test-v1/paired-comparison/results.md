# Paired Formal-Test Model Comparison

All differences are MedSigLIP linear probe minus adapted MedGemma. Confidence intervals use paired patient-block bootstrap resampling.

| Metric | MedGemma | MedSigLIP | Difference (95% CI) |
|---|---:|---:|---:|
| macro_auroc | 0.780 | 0.823 | +0.043 (+0.037 to +0.049) |
| macro_auprc | 0.295 | 0.366 | +0.071 (+0.061 to +0.080) |
| macro_f1 | 0.354 | 0.377 | +0.023 (+0.015 to +0.030) |
| exact_set_match | 0.297 | 0.328 | +0.032 (+0.019 to +0.042) |
| mean_brier | 0.453 | 0.187 | -0.266 (-0.272 to -0.259) |
| mean_ece_10_bin | 0.478 | 0.296 | -0.182 (-0.189 to -0.174) |

## Per-finding discrimination differences

| Finding | AUROC difference (95% CI) | AUPRC difference (95% CI) | Score rank correlation |
|---|---:|---:|---:|
| atelectasis | +0.102 (+0.088 to +0.115) | +0.141 (+0.122 to +0.158) | 0.616 |
| cardiomegaly | +0.039 (+0.026 to +0.051) | +0.120 (+0.090 to +0.148) | 0.672 |
| effusion | +0.010 (+0.005 to +0.015) | +0.029 (+0.015 to +0.043) | 0.892 |
| mass | +0.064 (+0.046 to +0.082) | +0.071 (+0.049 to +0.093) | 0.584 |
| pneumothorax | +0.002 (-0.006 to +0.010) | -0.005 (-0.029 to +0.020) | 0.769 |

Negative Brier/ECE differences favor MedSigLIP. Metrics measure agreement with report-mined NIH labels, not diagnostic accuracy.
