#!/usr/bin/env bash
set -euo pipefail

KUBECTL_BIN="${KUBECTL:-kubectl}"
NAMESPACE_VALUE="${NAMESPACE:-a7-radiology-vlm}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

KUBECTL_ARGS=()
if [[ -n "${KUBECONFIG:-}" ]]; then
  KUBECTL_ARGS+=(--kubeconfig "${KUBECONFIG}")
fi
if [[ -n "${KUBE_CONTEXT:-}" ]]; then
  KUBECTL_ARGS+=(--context "${KUBE_CONTEXT}")
fi

apply_map() {
  local name="$1"
  local key="$2"
  local file="$3"
  "${KUBECTL_BIN}" "${KUBECTL_ARGS[@]}" -n "${NAMESPACE_VALUE}" \
    create configmap "${name}" \
    --from-file="${key}=${REPO_ROOT}/${file}" \
    --dry-run=client -o yaml | \
    "${KUBECTL_BIN}" "${KUBECTL_ARGS[@]}" apply -f -
}

apply_scripts() {
  local name="$1"
  shift
  local file_args=()
  local file
  for file in "$@"; do
    file_args+=(--from-file="${file}=${REPO_ROOT}/scripts/${file}")
  done
  "${KUBECTL_BIN}" "${KUBECTL_ARGS[@]}" -n "${NAMESPACE_VALUE}" \
    create configmap "${name}" "${file_args[@]}" \
    --dry-run=client -o yaml | \
    "${KUBECTL_BIN}" "${KUBECTL_ARGS[@]}" apply -f -
}

apply_map a7-runtime-requirements requirements-smoke.txt runtime/requirements-smoke.txt
apply_map a7-training-requirements requirements-train.txt runtime/requirements-train.txt
apply_map a7-audit-code-v2 audit_nih.py scripts/audit_nih.py
apply_map a7-qwen-followup-prep-code-v1 prepare_qwen_followup.py scripts/prepare_qwen_followup.py
apply_map a7-qwen-training-code-v5 train_qwen_qlora.py scripts/train_qwen_qlora.py
apply_map a7-continuous-score-code-v2 binary_logit_eval.py scripts/binary_logit_eval.py
apply_map a7-qwen-followup-select-code-v1 select_qwen_followup_recipe.py scripts/select_qwen_followup_recipe.py
apply_map a7-qwen-checkpoint-select-code-v3 select_qwen_checkpoint.py scripts/select_qwen_checkpoint.py
apply_map a7-qwen-followup-lock-code-v1 lock_qwen_followup.py scripts/lock_qwen_followup.py
apply_map a7-qwen-followup-open-code-v1 open_qwen_confirmation.py scripts/open_qwen_confirmation.py
apply_map a7-formal-aggregate-code-v2 aggregate_formal_test.py scripts/aggregate_formal_test.py
apply_map a7-qwen-followup-compare-code-v1 compare_qwen_followup.py scripts/compare_qwen_followup.py

"${KUBECTL_BIN}" "${KUBECTL_ARGS[@]}" -n "${NAMESPACE_VALUE}" \
  create configmap a7-medsiglip-probe-code-v3 \
  --from-file="extract_medsiglip_embeddings.py=${REPO_ROOT}/scripts/extract_medsiglip_embeddings.py" \
  --from-file="evaluate_medsiglip_probe.py=${REPO_ROOT}/scripts/evaluate_medsiglip_probe.py" \
  --from-file="lock_medsiglip_probe.py=${REPO_ROOT}/scripts/lock_medsiglip_probe.py" \
  --dry-run=client -o yaml | \
  "${KUBECTL_BIN}" "${KUBECTL_ARGS[@]}" apply -f -

apply_map a7-qwen-followup-specialist-compare-code-v1 compare_followup_specialists.py scripts/compare_followup_specialists.py

# Earlier phase and diagnostic manifests retained in k8s/. These maps make the
# complete recorded investigation runnable from an empty workspace as well.
apply_scripts a7-audit-code audit_nih.py
apply_scripts a7-batched-eval-verify-code-v1 validate_batched_scoring.py
apply_scripts a7-binary-token-inspect-code-v1 inspect_binary_tokens.py
apply_scripts a7-continuous-score-code-v1 binary_logit_eval.py
apply_scripts a7-formal-aggregate-code-v1 aggregate_formal_test.py test_formal_aggregator_synthetic.py
apply_scripts a7-formal-compare-code-v1 analyze_formal_errors.py compare_formal_models.py
apply_scripts a7-formal-compare-three-code-v1 compare_formal_models_three.py
apply_scripts a7-formal-error-analysis-code-v2 analyze_formal_errors.py
apply_scripts a7-formal-lock-code-v1 calibrate_and_lock.py
apply_scripts a7-formal-test-code-v1 prepare_formal_test.py
apply_scripts a7-formal-three-analysis-code-v1 analyze_formal_errors_three.py
apply_scripts a7-full-checkpoint-eval-code-v1 select_medgemma_checkpoint.py smoke_inference.py
apply_scripts a7-medsiglip-data-scaling-code-v1 analyze_medsiglip_data_scaling.py
apply_scripts a7-medsiglip-probe-code-v1 evaluate_medsiglip_probe.py extract_medsiglip_embeddings.py lock_medsiglip_probe.py test_medsiglip_probe_synthetic.py
apply_scripts a7-pilot-compare-code compare_medgemma_smoke.py
apply_scripts a7-pilot-eval-code smoke_inference.py
apply_scripts a7-qwen-checkpoint-select-code-v1 select_qwen_checkpoint.py
apply_scripts a7-qwen-checkpoint-select-code-v2 select_qwen_checkpoint.py
apply_scripts a7-qwen-lock-code-v1 lock_qwen.py
apply_scripts a7-qwen-selection-code-v1 select_qwen_recipe.py
apply_scripts a7-qwen-selection-code-v2 select_qwen_recipe.py
apply_scripts a7-qwen-training-code-v1 train_qwen_qlora.py
apply_scripts a7-qwen-training-code-v2 train_qwen_qlora.py
apply_scripts a7-qwen-training-code-v3 train_qwen_qlora.py
apply_scripts a7-qwen-training-code-v4 train_qwen_qlora.py
apply_scripts a7-smoke-code smoke_inference.py
apply_scripts a7-smoke-summary-code summarize_smoke.py
apply_scripts a7-training-code train_medgemma_qlora.py
apply_scripts a7-training-code-full-v1 train_medgemma_qlora.py
apply_scripts a7-training-code-v2 train_medgemma_qlora.py
apply_scripts a7-wandb-evaluation-code-v1 log_wandb_evaluation.py
apply_scripts a7-wandb-evaluation-code-v2 log_wandb_evaluation.py
apply_scripts a7-wandb-followup-code-v1 log_wandb_evaluation.py
apply_scripts a7-wandb-qwen-list-code-v1 list_wandb_qwen_runs.py

echo "Applied all recorded-pipeline ConfigMaps to namespace ${NAMESPACE_VALUE}."
