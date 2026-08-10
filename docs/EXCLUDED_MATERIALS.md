# Excluded Materials and How to Recreate Them

This repository is intentionally source-complete but not artifact-complete. Large, gated, or row-level materials are excluded from Git. The Kubernetes jobs recreate them in a shared workspace.

## NIH ChestX-ray14 images

**Not included:** 112,120 public chest X-ray PNG files and the 12 source archives.

**Why:** approximately 45 GiB compressed and substantially larger after extraction; redistribution is unnecessary when the authoritative download endpoints are available.

**How to obtain:** `k8s/nih-download.yaml` downloads all 12 archives from the NIH-hosted Box endpoints. The indexed job validates each gzip stream and records a SHA-256 sidecar. `k8s/nih-extract.yaml` extracts the archives into separate groups and asserts the expected image count. `k8s/verify-workspace.yaml` checks the complete 112,120-image inventory.

Expected layout:

```text
/workspace/datasets/nih-chestxray14/
  archives/
  extracted/
  metadata-mirror/
  prepared/
```

The labels and official train/test lists are public metadata. `k8s/public-downloads.yaml` obtains the metadata mirror used by the recorded experiment, and `scripts/audit_nih.py` validates metadata-to-image linkage before producing deterministic, patient-disjoint manifests.

Before running a reproduction, review the current source terms and attribution requirements. The benchmark labels were derived from radiology reports and can contain label noise; they are not verified clinical diagnoses.

## Base model weights

**Not included:**

- `Qwen/Qwen3-VL-8B-Instruct`
- `google/medgemma-27b-it`
- `google/medsiglip-448`
- the optional `HuggingFaceTB/SmolVLM2-2.2B-Instruct` smoke baseline

**Why:** the repositories are large and remain subject to their authors' licenses and access rules.

`k8s/public-downloads.yaml` downloads the public Qwen and optional SmolVLM2 repositories. `k8s/gated-model-downloads.yaml` downloads MedGemma and MedSigLIP after the user accepts the applicable Google Health AI Developer Foundations terms and installs a read-only Hugging Face token. The gated job is suspended by default so it cannot make an unauthorized request accidentally.

The recorded revisions were:

| Repository | Recorded commit |
| --- | --- |
| Qwen3-VL 8B | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` |
| SmolVLM2 2.2B | `482adb537c021c86670beed01cd58990d01e72e4` |
| MedGemma 27B | `2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f` |
| MedSigLIP 448 | `9cea28a1a1195f665105faa6e8544c112fd960a4` |

Expected layout:

```text
/workspace/models/
  Qwen/
  HuggingFaceTB/
  google/
```

## Trained adapters and checkpoints

**Not included:** QLoRA adapter weights, optimizer state, and intermediate checkpoints.

**Why:** these files are large, reproducible from the provided code and locked manifests, and may inherit restrictions from the base model license.

The final training jobs recreate them beneath `/workspace/runs/` and `/workspace/checkpoints/`. The public release includes aggregate training histories, checkpoint comparisons, and the exact selection decisions used in the paper.

## Row-level predictions and embeddings

**Not included:** per-image model scores, patient identifiers, prepared row-level manifests, and MedSigLIP embeddings.

**Why:** they are unnecessary for reviewing the reported aggregate results and would make the public release needlessly data-bearing. The source dataset is public, but the release follows a conservative aggregate-only boundary.

The evaluation jobs regenerate these files on the persistent volume. Aggregation jobs then produce the JSON, CSV, and Markdown artifacts committed under `results/`.

## Experiment credentials

**Never included:** Hugging Face tokens, W&B API keys, kubeconfigs, or cloud credentials.

Create Kubernetes Secrets from local permission-restricted files. Do not place the token values in command history, manifests, `.env`, or Git:

```bash
kubectl -n a7-radiology-vlm create secret generic huggingface-token \
  --from-file=HF_TOKEN=/secure/path/hf-read-token

# Optional: only required when W&B logging is enabled.
kubectl -n a7-radiology-vlm create secret generic wandb-api-key \
  --from-file=WANDB_API_KEY=/secure/path/wandb-api-key
```

## Materials explicitly outside the project

MIMIC-IV and MIMIC-CXR are not dependencies of this work. No files, records, prompts, predictions, or patient-level artifacts from either dataset were used or included.
