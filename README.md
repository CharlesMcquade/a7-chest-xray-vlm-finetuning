# Comparing Fine-Tuning Techniques for Chest X-Ray Classification Models

This repository asks a practical question: can a general-purpose vision-language model become competitive at chest X-ray classification through relatively inexpensive QLoRA fine-tuning, or do models pretrained for medical images retain a meaningful advantage?

We compared three approaches on the public NIH ChestX-ray14 dataset:

- **Qwen3-VL 8B**, a general-purpose vision-language model adapted with QLoRA;
- **MedGemma 27B**, a medically pretrained model adapted with QLoRA; and
- **MedSigLIP**, a medical image encoder paired with a linear classifier.

The final confirmation cohort contained 5,003 images from 1,949 patients and was kept separate from recipe, checkpoint, and threshold selection. Qwen's follow-up fine-tune improved macro-AUPRC over the earlier Qwen recipe, but the two medically pretrained approaches remained stronger.

| Model | Macro-AUROC | Macro-AUPRC |
| --- | ---: | ---: |
| Qwen3-VL follow-up QLoRA | 0.711 | 0.146 |
| MedGemma QLoRA | 0.828 | 0.236 |
| MedSigLIP linear probe | 0.864 | 0.315 |

**Plain-language interpretation:** fine-tuning helped the generalist rank abnormalities somewhat better, but medical-image pretraining produced a much larger advantage. These scores measure agreement with NIH's report-derived benchmark labels; they do not establish clinical safety or diagnostic performance.

## What is included

```text
configs/             Experiment configuration
docs/                Protocol, reproduction, and exclusion documentation
k8s/                 Exact Kubernetes manifests used in the investigation
paper/               Final manuscript source and PDF
results/             Aggregate-only evidence and training telemetry
runtime/             Pinned Python dependency sets
scripts/             Preparation, training, evaluation, locking, and audit code
tools/               Release verification and Kubernetes setup helpers
```

The repository deliberately includes the less successful experiments and validation controls needed to understand how the final protocol was reached. [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) identifies the supported end-to-end path; the other manifests are an auditable experimental record.

## Two ways to reproduce the work

### 1. Verify the public release without a GPU or dataset

Python 3.11 or newer is sufficient for the static release audit:

```bash
make verify
make compile
```

With the lightweight test dependencies installed, the two synthetic pipeline tests can also be run without any medical data:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r runtime/requirements-synthetic.txt
make synthetic-tests
```

### 2. Re-run the experiment on a Kubernetes GPU cluster

The recorded environment used:

- eight NVIDIA H100 80 GB GPUs for the full Qwen run and parallel evaluation;
- a 500 GiB ReadWriteMany persistent volume;
- Kubernetes indexed Jobs;
- the pinned NVIDIA PyTorch container and Python packages in `runtime/`; and
- roughly 163 GiB of populated workspace storage after downloads and extraction.

The manifests download the public dataset and model files, validate them, construct patient-disjoint splits, train the models, select checkpoints without using the confirmation cohort, and generate aggregate comparisons. Start with [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md); the earlier 2,000-image experiment needed by a from-scratch run is indexed in [`docs/PHASE_ONE.md`](docs/PHASE_ONE.md).

## Materials intentionally not in Git

The repository does not redistribute the NIH images, Hugging Face model weights, trained adapters, checkpoints, per-image predictions, or embeddings. Their sources, access conditions, expected paths, and regeneration steps are listed in [`docs/EXCLUDED_MATERIALS.md`](docs/EXCLUDED_MATERIALS.md).

No MIMIC-IV or MIMIC-CXR patient data were used for this project or included in this release.

## Reproducibility notes

- The exact recorded manifests are preserved rather than rewritten after the fact.
- Public model repositories are pinned to the revisions recorded by the download jobs.
- The confirmation cohort is opened only after the recipe, checkpoint, and calibration artifacts are locked.
- Aggregate evidence used by the paper is frozen under `results/qwen-followup-submission-v1/`.
- The report builder records SHA-256 hashes for consumed evidence; the release verifier checks the expected files and scans for accidental restricted artifacts.
- W&B is optional. It was used for experiment tracking, not as the numerical source of record.

## Paper

The final paper is available as [Markdown](paper/fine_tuning_helps_specialization_wins.md), [ACM-style LaTeX](paper/fine_tuning_helps_specialization_wins.tex), and [PDF](paper/fine_tuning_helps_specialization_wins.pdf). [`docs/PAPER_BUILD.md`](docs/PAPER_BUILD.md) explains how to regenerate the source and audit every numerical claim against the frozen evidence.

## License and third-party materials

Original code and documentation in this repository are released under the [MIT License](LICENSE). Dataset and model files are not covered by that license; obtain them from their respective owners under their own terms. This is a research and coursework artifact, not a medical device.
