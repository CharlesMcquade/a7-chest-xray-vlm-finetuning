# Kubernetes Manifests

These are the exact manifests retained from the recorded investigation. They are deliberately not rewritten into a generic training framework after the fact.

Use [`../docs/REPRODUCTION.md`](../docs/REPRODUCTION.md) for the supported end-to-end path and [`../docs/PHASE_ONE.md`](../docs/PHASE_ONE.md) for the first 2,000-image experiment that supplies the prior-Qwen and specialist locks used by the follow-up.

The public manifests use deliberately generic values:

- namespace: `a7-radiology-vlm`;
- PVC: `a7-radiology-workspace`;
- storage class: `replace-with-rwx-storage-class`;
- example CPU selector: `example.org/node-pool: cpu`;
- example GPU selector: `example.org/node-pool: h100`; and
- W&B entity: `coreweave1` in tracking-enabled jobs.

Replace the storage class and selectors before applying these manifests. Internal organization, context, topology, and unrelated-workload identifiers are excluded from the public release. W&B is optional; see the reproduction guide for disabling it. `tools/apply_configmaps.sh` builds all 48 versioned ConfigMaps referenced by this directory from the committed source files.

The directory includes failed and superseded manifests because they document the investigation. The supported final Qwen path is the `qwen-followup-*` sequence. The supported phase-one dependencies are listed in `docs/PHASE_ONE.md`; other manifests are historical diagnostics or implementation checks.

No manifest contains a credential. Hugging Face and W&B credentials are installed only as namespace-scoped Kubernetes Secrets.
