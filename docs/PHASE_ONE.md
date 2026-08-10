# Phase-One Foundation and Baselines

The follow-up deliberately compares its stronger Qwen recipe with the previously locked Qwen model and with two specialist approaches. A completely empty workspace must therefore reproduce the first 2,000-image phase before opening the follow-up confirmation cohort.

This page gives the exact dependency order. It assumes data, models, runtime environments, and ConfigMaps have already been installed through steps 1-6 of [`REPRODUCTION.md`](REPRODUCTION.md).

All examples use namespace `a7-radiology-vlm`. Adjust it consistently if you changed the manifests.

## 1. Zero-shot smoke baselines

The smoke job checks model loading and supplies the MedGemma baseline used by checkpoint selection.

```bash
kubectl apply -f k8s/smoke-models.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/a7-zero-shot-smoke-v1 --timeout=4h
```

## 2. Recreate the selected MedGemma adapter

The pilot manifests are retained for audit, but they are not a dependency once the recorded recipe is known. The full job below recreates the 500-step run directly, evaluates all five planned checkpoints, and selects checkpoint 100 under the recorded rule.

```bash
kubectl apply -f k8s/medgemma-qlora-full-v2.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/medgemma-qlora-full-v2 --timeout=4h

kubectl apply -f k8s/medgemma-full-checkpoint-eval-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/medgemma-full-checkpoint-eval-v1 --timeout=4h

kubectl apply -f k8s/medgemma-full-checkpoint-select-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/medgemma-full-checkpoint-select-v1 --timeout=1h
```

For an exact reconstruction of the decision process rather than only the selected model, run the v1 and v2 MedGemma pilot, evaluation, and comparison manifests before the full job.

## 3. Lock the first formal evaluation contract

The continuous validation job scores matched images, shuffled images, blank images, alternate prompts, and zero-shot controls. The calibration job fixes thresholds and writes the lock used by later specialist jobs. Only after that lock exists is the official test manifest prepared.

```bash
kubectl apply -f k8s/continuous-validation-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/continuous-validation-v1 --timeout=8h

kubectl apply -f k8s/calibrate-lock-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/calibrate-lock-v1 --timeout=1h

kubectl apply -f k8s/prepare-formal-test-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/prepare-formal-test-v1 --timeout=1h
```

## 4. Fit and lock the MedSigLIP linear probe

The encoder is frozen. Eight GPU workers extract embeddings for the 2,000-image training group, 500-image validation group, and official test group. The CPU lock job fits five logistic-regression classifiers and chooses regularization strength using validation data only.

```bash
kubectl apply -f k8s/medsiglip-embeddings-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/medsiglip-embeddings-v1 --timeout=4h

kubectl apply -f k8s/lock-medsiglip-probe-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/lock-medsiglip-probe-v1 --timeout=1h
```

## 5. Train and lock the earlier Qwen baseline

Four 200-step pilots select a QLoRA scope and learning rate. The selected recipe is restarted for the 2,500-step full run. Five checkpoints are scored on all 500 validation images; matched-image and negative-control results are then frozen in the prior-Qwen lock.

```bash
kubectl apply -f k8s/qwen-binary-pilots-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-binary-pilots-v1 --timeout=8h

kubectl apply -f k8s/qwen-binary-pilot-validation-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-binary-pilot-validation-v1 --timeout=8h

kubectl apply -f k8s/qwen-binary-pilot-select-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-binary-pilot-select-v1 --timeout=1h

kubectl apply -f k8s/qwen-binary-full-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-binary-full-v1 --timeout=12h

kubectl apply -f k8s/qwen-binary-checkpoint-validation-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-binary-checkpoint-validation-v1 --timeout=8h

kubectl apply -f k8s/qwen-binary-checkpoint-select-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-binary-checkpoint-select-v1 --timeout=1h

kubectl apply -f k8s/qwen-binary-validation-controls-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-binary-validation-controls-v1 --timeout=8h

kubectl apply -f k8s/qwen-binary-lock-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-binary-lock-v1 --timeout=1h
```

This creates `/workspace/runs/qwen-binary-lock-v1/qwen_evaluation_lock.json`, which the follow-up uses to locate the frozen prior adapter.

## 6. Reproduce the phase-one official-test table

These jobs are not required to train the follow-up, but they reproduce the paper's first-phase results on all 25,596 official test images.

```bash
kubectl apply -f k8s/formal-test-medgemma-adapted-v1.yaml
kubectl apply -f k8s/qwen-binary-formal-test-v1.yaml

kubectl -n a7-radiology-vlm wait --for=condition=complete job/formal-test-medgemma-adapted-v1 --timeout=12h
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-binary-formal-test-v1 --timeout=12h

kubectl apply -f k8s/aggregate-formal-test-v1.yaml
kubectl apply -f k8s/qwen-binary-formal-aggregate-v1.yaml
kubectl apply -f k8s/evaluate-medsiglip-probe-v1.yaml

kubectl -n a7-radiology-vlm wait --for=condition=complete job/aggregate-formal-test-v1 --timeout=2h
kubectl -n a7-radiology-vlm wait --for=condition=complete job/qwen-binary-formal-aggregate-v1 --timeout=2h
kubectl -n a7-radiology-vlm wait --for=condition=complete job/evaluate-medsiglip-probe-v1 --timeout=2h

kubectl apply -f k8s/compare-formal-models-three-v1.yaml
kubectl -n a7-radiology-vlm wait --for=condition=complete job/compare-formal-models-three-v1 --timeout=2h
```

Keep the resulting row-level predictions and embeddings on the cluster. Only aggregate outputs belong in a public release.
