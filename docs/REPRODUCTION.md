# End-to-End Reproduction

This guide reproduces the recorded Kubernetes experiment. It assumes the reader is authorized to use the selected models and has a GPU cluster capable of running the requested resources.

## 1. Prerequisites

- Kubernetes access with permission to create a namespace, PVC, Secrets, ConfigMaps, Jobs, and Pods.
- Eight NVIDIA H100 80 GB GPUs available on one node for the final Qwen distributed run. Several evaluations use eight one-GPU indexed pods.
- A ReadWriteMany storage class capable of provisioning a 500 GiB PVC.
- Internet egress to NIH/Box, Hugging Face, PyPI, and NVIDIA's container registry.
- `kubectl`, Python 3.11+, and a read-only Hugging Face token after accepting access terms for MedGemma and MedSigLIP.
- Optional W&B account and API key for live telemetry.

The public manifests use namespace `a7-radiology-vlm`, placeholder storage class `replace-with-rwx-storage-class`, and example node selectors `example.org/node-pool: cpu|h100`. Replace these placeholders with values from your own cluster, or remove the node selectors if your scheduler does not require them. Internal organization, context, topology, and unrelated-workload identifiers are intentionally omitted.

Before cluster work, verify the public checkout:

```bash
make verify
make compile
```

## 2. Create the isolated workspace

Review `k8s/base.yaml`, especially `storageClassName`, then apply it:

```bash
kubectl apply -f k8s/base.yaml
kubectl -n a7-radiology-vlm get pvc a7-radiology-workspace
```

All experiment resources use this dedicated namespace. Deleting it later removes the Jobs, Pods, Secrets, and PVC together.

## 3. Install credentials without committing them

Accept the current access terms for `google/medgemma-27b-it` and `google/medsiglip-448`, then create a read-only Hugging Face token Secret as shown in [`EXCLUDED_MATERIALS.md`](EXCLUDED_MATERIALS.md).

W&B is optional. The recorded training manifests contain `--report-to wandb` and the original public project name. For a private or independent reproduction, replace `--wandb-entity coreweave1` with your entity and create `wandb-api-key`; or replace the three W&B flags with `--report-to none` and remove the W&B Secret reference. Frozen JSON/CSV artifacts remain the source of record either way.

## 4. Download and verify data and models

```bash
kubectl apply -f k8s/nih-download.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/nih-chestxray14-download --timeout=12h

kubectl apply -f k8s/nih-extract.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/nih-chestxray14-extract --timeout=6h

kubectl apply -f k8s/public-downloads.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/public-asset-download --timeout=12h

kubectl apply -f k8s/gated-model-downloads.yaml
kubectl -n a7-radiology-vlm patch job hai-def-model-download \
  --type=merge -p '{"spec":{"suspend":false}}'
kubectl -n a7-radiology-vlm wait --for=condition=complete job/hai-def-model-download --timeout=12h

kubectl apply -f k8s/verify-workspace.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/a7-workspace-verify --timeout=1h
```

The verification job writes `/workspace/VERIFICATION.txt`. The recorded run found all 112,120 images, 86,524 official train/validation entries, and 25,596 official test entries.

## 5. Create code ConfigMaps and pinned environments

The manifests mount versioned ConfigMaps so the source used by every Job is explicit. The helper applies all 48 versioned ConfigMaps referenced by the recorded manifests:

```bash
tools/apply_configmaps.sh
```

It honors `KUBECTL`, `KUBECONFIG`, `KUBE_CONTEXT`, and `NAMESPACE` environment variables. It never reads or writes credentials.

Build the persistent environments:

```bash
kubectl apply -f k8s/runtime-bootstrap.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/a7-runtime-bootstrap-v1 --timeout=2h

kubectl apply -f k8s/training-runtime-bootstrap.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/a7-training-runtime-bootstrap-v1 --timeout=2h
```

Both jobs use the pinned NVIDIA PyTorch image and the exact dependency files in `runtime/`.

## 6. Audit and prepare patient-disjoint data

```bash
kubectl apply -f k8s/audit-data-v2.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/nih-data-audit-v2 --timeout=2h

kubectl apply -f k8s/prepare-qwen-followup-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/prepare-qwen-followup-v1 --timeout=2h
```

The preparation code separates patients, not just images. The follow-up uses 10,001 independent training images, a separate natural-frequency calibration cohort, and a sealed 5,003-image confirmation cohort. “Natural frequency” means that each finding occurs as often as it does in the source population instead of being artificially balanced.

## 7. Reproduce the phase-one dependencies

Before the follow-up, recreate the earlier Qwen lock, the MedGemma adapter, the MedSigLIP probe, and the first formal lock by following [`PHASE_ONE.md`](PHASE_ONE.md). This is required for a from-scratch reproduction because the final confirmation compares both Qwen versions and reuses the specialists selected in phase one.

The optional final section of that guide reproduces the paper's first 25,596-image comparison table. It can run before or after the follow-up because the official test group and the later confirmation group are separate.

## 8. Select the Qwen recipe using development data only

Run the bounded pilot recipes, evaluate them, and select the locked recipe:

```bash
kubectl apply -f k8s/qwen-followup-pilots-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-followup-pilots-v1 --timeout=8h

kubectl apply -f k8s/qwen-followup-pilot-validation-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-followup-pilot-validation-v1 --timeout=8h

kubectl apply -f k8s/qwen-followup-pilot-select-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-followup-pilot-select-v1 --timeout=1h
```

“Recipe” here means the training choices being compared: which modules receive QLoRA updates, the learning rate, and related optimization settings.

## 9. Train, select a checkpoint, and calibrate

```bash
kubectl apply -f k8s/qwen-followup-full-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-followup-full-v1 --timeout=8h

kubectl apply -f k8s/qwen-followup-checkpoint-validation-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-followup-checkpoint-validation-v1 --timeout=8h

kubectl apply -f k8s/qwen-followup-checkpoint-select-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-followup-checkpoint-select-v1 --timeout=1h

kubectl apply -f k8s/qwen-followup-controls-calibration-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-followup-controls-calibration-v1 --timeout=8h

kubectl apply -f k8s/qwen-followup-lock-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-followup-lock-v1 --timeout=1h
```

The full Qwen job uses `torchrun` across eight H100 GPUs and performs 782 optimizer updates. The recorded training portion completed in approximately 31 minutes; queueing, downloads, validation, and the specialist comparisons add substantial wall time.

## 10. Preserve the one-look confirmation design

Do not inspect or score the confirmation cohort until the lock job has completed. The next job verifies the lock and explicitly opens the cohort:

```bash
kubectl apply -f k8s/qwen-followup-confirmation-open-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-followup-confirmation-open-v1 --timeout=1h

kubectl apply -f k8s/qwen-followup-confirmation-new-v1.yaml
kubectl apply -f k8s/qwen-followup-confirmation-old-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-followup-confirmation-new-v1 --timeout=8h
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-followup-confirmation-old-v1 --timeout=8h

kubectl apply -f k8s/qwen-followup-confirmation-aggregate-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-followup-confirmation-aggregate-v1 --timeout=2h

kubectl apply -f k8s/qwen-followup-compare-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-followup-compare-v1 --timeout=2h
```

## 11. Reproduce the specialist comparison

The recorded MedGemma adapter and MedSigLIP probe were recreated in phase one. Score both on the same follow-up confirmation patients:

```bash
kubectl apply -f k8s/medgemma-followup-confirmation-v1.yaml
kubectl apply -f k8s/medsiglip-followup-embeddings-v1.yaml

kubectl -n a7-radiology-vlm wait --for=condition=complete job/medgemma-followup-confirmation-v1 --timeout=8h
kubectl -n a7-radiology-vlm wait --for=condition=complete job/medsiglip-followup-embeddings-v1 --timeout=8h

kubectl apply -f k8s/medgemma-followup-aggregate-v1.yaml
kubectl apply -f k8s/medsiglip-followup-evaluate-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/medgemma-followup-aggregate-v1 --timeout=2h
kubectl -n a7-radiology-vlm wait --for=condition=complete job/medsiglip-followup-evaluate-v1 --timeout=2h

kubectl apply -f k8s/qwen-followup-specialist-compare-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-followup-specialist-compare-v1 --timeout=2h
```

The comparison code uses paired patient-block bootstrap intervals: it resamples patients, keeping each patient's images together, to quantify uncertainty in model-to-model score differences.

## 12. Verify the reproduced evidence

Copy only aggregate artifacts from the PVC. Do not publish per-image predictions, embeddings, or prepared manifests. Compare the new aggregate outputs with `results/qwen-followup-submission-v1/`; small numeric variation can arise from GPU kernels, library behavior, or stochastic training, but the cohort definitions, hashes, recipe lock, and evaluation coverage should match.

The final paper can be rebuilt and audited with the report scripts after placing the reproduced aggregate bundle in the paths expected by the builder. The committed PDF is the fixed submission artifact and the committed JSON/CSV files are its numerical record.

## Cleanup

Deleting the namespace is destructive and removes the 500 GiB PVC. Confirm that all desired aggregate artifacts have been exported first:

```bash
kubectl delete namespace a7-radiology-vlm
```
