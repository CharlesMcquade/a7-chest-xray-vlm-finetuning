# MedGemma adaptation smoke comparison

Decision gate: **FAIL**

| Metric | Zero-shot | Adapted | Delta |
| --- | ---: | ---: | ---: |
| Strict JSON | 0.0% | 100.0% | 100.0% |
| Recoverable JSON | 100.0% | 100.0% | 0.0% |
| Macro AUROC | 0.557 | 0.492 | -0.065 |
| Macro AUPRC | 0.262 | 0.217 | -0.045 |
| Macro F1 at 0.5 | 0.278 | 0.025 | -0.253 |
| Exact set match | 0.180 | 0.180 | +0.000 |

Checks:
- same_example_count: PASS
- parse_rate_at_least_minimum: PASS
- strict_validity_did_not_regress: PASS
- macro_f1_within_guardrail: FAIL

This is a development-set smoke comparison, not a formal test-set estimate.
