# Public Dataset and VLM Decision

Reviewed July 30, 2026. Repository access and license terms can change, so the
linked source should be checked again immediately before downloading.

## Recommendation

Use NIH ChestX-ray14 as the primary dataset,
`google/medgemma-27b-it` as the primary medical VLM,
`Qwen/Qwen3-VL-8B-Instruct` as the general-purpose control, and
`google/medsiglip-448` as a frozen-encoder baseline.

Why this combination:

- NIH images are openly downloadable and have no use restrictions beyond
  attribution.
- The dataset is large enough for a real fine-tuning experiment but can be
  sampled for the course deadline.
- It provides 14 weak labels and official patient-separated split files.
- An optional Google-hosted subset has radiologist-adjudicated labels for a more
  credible external evaluation.
- MedGemma has medical image and text pretraining, including chest-radiograph
  data, and is feasible for LoRA/QLoRA on an 8xH100 node.
- Qwen3-VL provides a strong modern control without radiology-specific
  pretraining.
- MedSigLIP tests whether a specialized image representation plus a simple
  classifier can outperform generative VLM adaptation.
- SmolVLM2 remains an optional low-cost baseline.
- A negative result remains scientifically useful because apparent gains may
  come from label prevalence or language priors rather than image evidence.

## Repository comparison

| Dataset | Scale and supervision | Access now | Best use | Decision |
|---|---|---|---|---|
| [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC) | 112,120 frontal images from 30,805 patients; 14 text-mined findings; public split files; small box-annotation subset | Open download. [Google's documentation](https://docs.cloud.google.com/healthcare-api/docs/resources/public-datasets/nih-chest) says the images have no use restrictions and require attribution. Cloud Storage is requester-pays. | Multi-label abnormality recognition; optional localization; expert-label evaluation | **Primary** |
| [Open-I Indiana chest X-rays](https://openi-vip.nlm.nih.gov/faq) | 7,470 images and 3,955 reports | Direct NLM links for PNG, DICOM, and reports; attribution requested; do not redistribute outside the research group | Small image-to-report or caption experiment | Best fallback for true image-text pairs |
| [CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/) | 224,316 radiographs from 65,240 patients; 14 positive/negative/uncertain observations | Registration and Research Use Agreement; manual download | Large-scale classification with explicit uncertainty labels | Strong alternative if access is already approved |
| [RSNA Pneumonia Detection Challenge](https://www.rsna.org/education/ai-resources-and-training/%20%5C%20ai-image-challenge/RSNA-Pneumonia-Detection-Challenge-2018) | About 30,000 images; pneumonia/lung-opacity labels and positive bounding boxes | Kaggle account and challenge terms | Narrow grounded pneumonia detection | Best narrow fallback |
| [PadChest](http://bimcv.cipf.es/bimcv-projects/padchest/) | More than 160,000 images, Spanish reports, 174 findings, 19 diagnoses, and 104 locations | BIMCV download/request path | Multilingual report generation and fine-grained labels | Valuable but too large and operationally uncertain for the first run |
| [VinDr-CXR](https://physionet.org/content/vindr-cxr/1.0.0/) | 15,000 training and 3,000 test studies; 28 findings; radiologist bounding boxes | Restricted: credentialed PhysioNet user, CITI training, and signed DUA | High-quality abnormality detection and localization | Excellent science, high schedule risk |
| [VQA-RAD](https://osf.io/89kps/) | 315 images and about 3,515 clinician-created QA pairs | Direct OSF download | Tiny medical-VQA smoke test | Secondary benchmark only |
| [SLAKE](https://www.med-vqa.com/slake/) | 642 mixed-modality images and 14,028 bilingual QA pairs with masks and boxes | Direct download links | General medical VQA and knowledge reasoning | Secondary benchmark; not chest-specific |
| [VinDr-CXR-VQA](https://huggingface.co/datasets/Dangindev/VinDR-CXR-VQA/tree/main) | 17,597 QA pairs over 4,394 VinDr images with grounding and explanations | The 9.28 MB QA metadata is public under CC BY 4.0, but the repository does not include the images; source VinDr images remain credentialed | Explainable chest-X-ray VQA | Use only if VinDr access already exists |
| [ReXVQA](https://huggingface.co/datasets/rajpurkarlab/ReXVQA) | 653,834 QA pairs over 160,000 studies | Gated Hugging Face access; non-commercial data agreement; images are in ReXGradient-160K | Large chest-X-ray VQA | Too large for the deadline |
| [GEMeX](https://www.med-vqa.com/GEMeX/) | 151,025 images and about 1.6 million grounded/explainable questions | Public question metadata, but image paths are MIMIC-CXR paths and the source images require MIMIC credentialing | Large explainable VQA | Excluded locally |
| [MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) | 377,110 images with structured labels derived from 227,827 reports | Restricted: PhysioNet credentialing, CITI training, and signed DUA | Large image-report and classification research | **Excluded by the workspace privacy boundary** |

## Why NIH is the best course-project choice

The public-data decision is not simply "which dataset is largest." It is which
dataset can be legally obtained, audited, trained, evaluated, and explained by
August 10.

NIH is the only strong candidate here that combines:

- immediate image access;
- enough training volume;
- multi-label chest abnormalities;
- no credentialing delay;
- a documented attribution path;
- an optional radiologist-adjudicated test subset.

Its weakness—automatically mined, noisy labels—becomes part of the research
question rather than a hidden flaw.

## Model comparison

### Primary: MedGemma 27B IT

[Model card](https://huggingface.co/google/medgemma-27b-it)

- Medical image and text comprehension model.
- Uses a medically pretrained vision encoder and supports 896x896 images.
- Primary adaptation path is LoRA/QLoRA, with the vision encoder frozen first.
- Access requires accepting the HAI-DEF terms.

### General-purpose control: Qwen3-VL 8B Instruct

[Model card](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)

- Strong general visual-language baseline with structured-output ability.
- Apache 2.0 and openly downloadable.
- Compare zero-shot and LoRA behavior against MedGemma using identical splits,
  prompts, and metrics.

### Encoder baseline: MedSigLIP 448

[Model card](https://huggingface.co/google/medsiglip-448)

- Freeze the encoder and train a lightweight multilabel classifier first.
- This tests whether language generation helps or hurts the constrained task.
- Access requires accepting the HAI-DEF terms.

### Optional tiny baseline: SmolVLM2 2.2B Instruct

[Model card](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct)

- Apache 2.0 and inexpensive to run.
- Retained as a small-capacity reference rather than the primary model.

### Training stack

[Hugging Face TRL](https://huggingface.co/docs/trl/en/sft_trainer) now supports
vision-language SFT and automatically uses a VLM data collator. Its guidance
warns that truncation can remove image tokens, so VLM training should use
`max_length=None` unless a carefully tested alternative is implemented.

The initial plan is:

- run MedSigLIP with a frozen encoder and lightweight classifier;
- run zero-shot MedGemma and Qwen3-VL with the same prompt contract;
- freeze each VLM vision encoder initially;
- apply LoRA/QLoRA to language and/or multimodal projection layers;
- train on prompt/image/answer triples;
- run deterministic decoding for structured outputs;
- retain logits for per-finding probability analysis when supported.

## Data decision gates

1. If NIH metadata and images download successfully, continue with NIH.
2. If full-image transfer is too slow, download only the selected patient-level
   subset and keep the official test split untouched.
3. If generative fine-tuning is unstable, reduce to binary visual questions
   for five findings.
4. If GPU access is blocked, run the zero-shot baseline and a frozen-embedding
   linear probe; document the fine-tuning attempt and failure.
5. If expert labels are not approved in time, evaluate on the official NIH test
   split and describe label noise explicitly.
