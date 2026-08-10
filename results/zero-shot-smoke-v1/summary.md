# Zero-shot smoke test

Generated: 2026-07-30T21:33:37.224283+00:00

Decision gate: **PASS**

| Model | Strict JSON | Recoverable JSON | Macro AUROC | Macro AUPRC | Macro F1 | Exact set | Mean latency |
| --- | --- | --- | --- | --- | --- | --- | --- |
| medsiglip | n/a | n/a | 0.672 | 0.431 | 0.420 | 0.200 | 0.031s |
| qwen | 100.0% | 100.0% | 0.521 | 0.228 | 0.107 | 0.240 | 0.380s |
| medgemma | 0.0% | 100.0% | 0.557 | 0.262 | 0.278 | 0.180 | 0.969s |

## Interpretation

- Every model used the same 50-image, patient-separated,
  class-enriched validation manifest.
- MedSigLIP produces continuous similarity scores rather than JSON.
- Strict JSON measures exact contract compliance. Recoverable JSON also accepts
  a valid object wrapped in Markdown code fences.
- These values verify the pipeline and expose baseline behavior; they are not
  formal test-set estimates, and the 0.5 threshold has not been tuned.
- The official NIH test split was not used.

## Gate failures

None.
