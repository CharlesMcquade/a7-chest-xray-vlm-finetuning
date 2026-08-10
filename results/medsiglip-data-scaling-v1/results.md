# MedSigLIP Validation Data-Scaling Sensitivity

Locked C: `1.0`. Official test labels were not used.

| Target training images | Actual images, median | Patients, median | Macro-AUROC, median (range) | Macro-AUPRC, median (range) |
|---:|---:|---:|---:|---:|
| 250 | 250 | 211 | 0.802 (0.784-0.810) | 0.534 (0.499-0.558) |
| 500 | 500 | 426 | 0.821 (0.811-0.829) | 0.565 (0.549-0.578) |
| 1,000 | 1000 | 860 | 0.832 (0.825-0.836) | 0.585 (0.576-0.588) |
| 2,000 | 2000 | 1718 | 0.840 (0.840-0.840) | 0.601 (0.601-0.601) |

This is an exploratory validation sensitivity analysis. It does not alter the locked formal-test result.
