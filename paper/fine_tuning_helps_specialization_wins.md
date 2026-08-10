# Comparing fine-tuning techniques for Chest X-Ray Classification models

## A Generalist VLM, Medical Pretraining, and QLoRA on NIH ChestX-ray14

Charles Inglis  
The University of Texas at Austin  

## ABSTRACT

We began with a practical question: could we train a general-purpose vision-language model (VLM) to become a specialist at recognizing abnormalities in chest X-ray images? A medically pretrained model has already learned from large collections of medical images and reports before it is adapted to a narrower task. During the project, we found models that already contained this expensive medical pretraining. Our question changed: how would a generalist adapted with lower-cost QLoRA compare with those specialist models? QLoRA keeps a compressed base model frozen and trains a small set of add-on weights. We evaluated three practical adaptation strategies: Qwen3-VL-8B with QLoRA, medically adapted MedGemma with QLoRA, and a frozen MedSigLIP medical image encoder with small classifiers. The first 2,000-image experiment established that both medical models ranked positive cases better than Qwen. We then trained a stronger Qwen configuration on 10,001 images, allowed updates nearer the image-processing output, and fixed every evaluation choice before scoring a fresh confirmation set. Qwen's macro-AUPRC, a ranking score averaged across five findings, increased from 0.135 to 0.146. Comparing both Qwen versions on the same patients, the difference was +0.0113; resampling whole patients produced a likely range of +0.0032 to +0.0185. This was a statistically supported but small improvement. Although Qwen received the larger supervised training set, MedGemma and MedSigLIP still reached 0.236 and 0.315 AUPRC on the same confirmation cases. The expanded Qwen training strategy produced a small gain, but the two medically pretrained models remained much stronger on this fixed-label task.

## 1 INTRODUCTION

A general-purpose vision-language model (VLM) can answer many kinds of questions about an image. It first converts an image and its text prompt into internal numerical features, often called a representation, and then generates an answer. A specialist image encoder has a narrower job, but its representation may fit one classification task better because it was pretrained on medical images and reports. In a research setting, a five-label classifier can help index a large public image collection or assemble subsets for retrospective analysis; we did not evaluate clinical use. If a general VLM can be adapted by training only a small number of extra parameters, one model could support those fixed labels today and more flexible language tasks later. If the underlying image representation is the limiting factor, additional fine-tuning and GPU time may help without making the general model competitive.

Chest X-rays provide a hard version of this comparison. The target findings are visually subtle, positive labels are uncommon, and the public labels were mined from reports rather than created as a clean classification benchmark [1]. The percentage of images carrying a positive label is called prevalence. A model can appear useful for the wrong reason if it simply repeats that background frequency, responds to the finding name in the prompt, or produces a well-formed answer without using the matched image. Training loss and answer-token accuracy do not resolve that problem because they measure whether training optimized the language objective, not whether the model ranks the correct images above the incorrect ones.

We originally planned to fine-tune Qwen and test whether a generalist could become a chest X-ray specialist. While surveying public models, we found MedGemma and MedSigLIP, which already contained substantial medical-image pretraining. That changed the project into a comparison of three practical strategies: a general-purpose generative VLM adapted with QLoRA, a medically adapted generative VLM, and a frozen medical image-text encoder paired with small classifiers. Here, we compare complete adaptation strategies; model architecture and pretraining are not held fixed. The first experiment used 2,000 training images. It showed a large advantage for the specialist encoder and a smaller advantage for the medically adapted generator. It also exposed two weaknesses in the Qwen baseline: its image-processing component was frozen, and its development sample deliberately included more positive cases than the untouched test set.

The first result gave us a concrete follow-up. We increased the training set from 2,000 to 10,001 images, while keeping every patient's images in only one experimental group. We also kept each finding at its ordinary frequency in the dataset instead of deliberately balancing positive and negative cases. We refer to that ordinary frequency as natural prevalence. A separate calibration set was used only to choose the score cutoff that turns a model output into YES or NO. Four small pilot runs compared training configurations before the full run. The selected configuration allowed QLoRA updates in the multimodal merger, which connects image features to the language model, and in the final four image-processing blocks. Before scoring the held-out confirmation set, we fixed the saved model version, called a checkpoint, along with the prompt, scoring procedure, cutoffs, negative controls, and success rule. The primary score was macro area under the precision-recall curve (AUPRC), averaged equally across the five findings. Higher AUPRC means the model keeps more true positives near the top of the ranking without adding as many false positives.

The follow-up passed the AUPRC rule written before final evaluation, but only narrowly. Qwen's macro-AUPRC increased by 0.0113. A second ranking measure, macro area under the receiver operating characteristic curve (AUROC), changed by 0.0029, and its uncertainty interval included zero. Two findings improved clearly, one declined, and two were uncertain. On the same confirmation set, both specialist models retained large AUROC and AUPRC advantages.

We used the first comparison to design a locked Qwen follow-up, then evaluated ranking quality, probability calibration, image-dependence controls, and processing speed. Patients were kept separate across training and evaluation groups so that images from the same person could not appear on both sides. Within this five-label benchmark, the study informs the practical model-selection question while leaving the exact cause of Qwen's improvement unresolved.

## 2 RELATED WORK

### 2.1 Weak labels at dataset scale

Wang et al. introduced ChestX-ray8 as a hospital-scale collection with labels extracted from radiology reports [1]. NIH later expanded the release to 14 findings. The local audit for this project verified 112,120 images and the official patient-level lists. The scale made the experiment feasible, but the targets remain report-mined labels. They describe what the report-labeling pipeline found, not an expert-reviewed answer for every image.

That distinction can change evaluation. Majkowska et al. compared ChestX-ray14 report-mined labels with a subset reviewed directly by radiologists and found notable label differences; the radiologist review was more sensitive for several findings [2]. Because the public labels can disagree with expert review, we treat them as benchmark targets rather than clinical ground truth.

### 2.2 Domain-aligned image-text representations

CheXzero showed that a model can learn useful features by pulling matching chest X-rays and reports closer together in its internal representation [3]. It then classified findings in a new dataset without task-specific labeled examples, an approach called zero-shot classification. KAD added structured medical knowledge during image-text pretraining and reported strong transfer with either no labeled examples or only a few [4]. Both approaches place most of the learning burden in the image representation. A later classifier or text query can use that representation without asking a large language decoder to learn the visual task from a small supervised set.

MedSigLIP follows that representation-first pattern. Its model card describes a medical image and text encoder intended for zero-shot classification, retrieval, and classification with limited labeled data [7]. MedGemma uses medically adapted image and language components for generative tasks [6]. These models are not interchangeable baselines: one turns an image into fixed numerical features, while the other generates language, and the collections used for their pretraining differ. We compare them as plausible engineering strategies for the same five-label prediction task.

### 2.3 Parameter-efficient adaptation of a general VLM

QLoRA keeps a compressed 4-bit base model frozen and trains small add-on matrices that modify selected layers [5]. These matrices represent an update using far fewer numbers than retraining the full model. This reduces training memory because most model weights never change. Qwen3-VL provides a modern general-purpose vision-language base with an 8-billion-parameter version [8]. We measured whether a limited QLoRA update improved ranking on unseen patients enough to challenge the medical encoder. No patient appeared in more than one training, selection, or final evaluation group.

## 3 DATA AND TASK

### 3.1 Dataset and target labels

The experiment uses the public NIH ChestX-ray14 image release and its report-mined multi-label metadata. The five targets are atelectasis (part of a lung is not fully expanded), cardiomegaly (an enlarged heart), effusion (fluid around a lung), mass (a localized abnormal opacity), and pneumothorax (air outside a lung that can cause it to collapse). They were selected before formal evaluation because they appear in the original project scope and in the available specialist model interfaces. Each image can have zero, one, or several targets.

For Qwen and MedGemma, each image-finding pair becomes one direct question: "Is [finding] present in this chest X-ray? Answer only YES or NO." Instead of treating generated text as the score, we measure how much probability the model assigns to YES compared with NO as its next word. MedSigLIP first converts each image into a fixed numerical summary called an embedding. A simple statistical classifier learns a weighted combination of those embedding values; machine-learning papers call this a linear probe. It then produces one score per finding. This gives all three strategies a continuous score for each image and finding.

The fresh confirmation set preserves natural prevalence: each finding appears at its ordinary frequency in the public data instead of being artificially balanced to 50% positive and 50% negative. Positive counts ranged from 66 cardiomegaly labels (1.3%) to 431 atelectasis labels (8.6%) among 5,003 images. A classifier that predicts no findings can therefore achieve high apparent accuracy while providing no useful ranking. We use AUPRC as the primary metric because it focuses on how many top-ranked positives are correct and how many true positives the model retrieves when positives are uncommon [9]. AUPRC ranges from 0 to 1; the no-skill reference for each finding is approximately that finding's prevalence, so the value should be read alongside label frequency. AUROC remains a secondary measure; it asks how often a randomly chosen positive receives a higher score than a randomly chosen negative.

### 3.2 Patient-separated follow-up groups

The follow-up uses only the NIH official training partition. It excludes all patients used in the earlier Qwen development experiment and does not reuse the earlier official test as its confirmation set. Remaining patients were assigned as complete blocks, meaning every image from one patient stayed in the same group. A fixed computer-generated ordering made that assignment reproducible, and labels did not influence it. The four groups are patient-disjoint: no patient appears in more than one group.

{{COHORT_TABLE}}

Each of the 10,001 training images was paired with each of the five findings, producing 50,005 YES/NO training examples. The validation group selects the training configuration and saved model checkpoint and runs negative controls. The calibration group chooses a separate score cutoff for each finding after the checkpoint is fixed; each cutoff maximizes F1, a balance between finding positives and avoiding false alarms. The confirmation group is scored once, after the complete scoring procedure is fixed. Specialist models are evaluated on that same group so every comparison uses the same cases.

### 3.3 Two experimental phases

The first phase used 2,000 training images deliberately sampled to include each target, 500 validation images from separate patients, and the complete 25,596-image official test split. It established the initial model ordering and identified the follow-up design. The second phase is not another look at that test set. It uses the fresh groups above and a success rule written before Qwen was evaluated on confirmation. Keeping the phases separate prevents the first result from becoming an informal tuning set for the second confirmation result.

## 4 METHODS

### 4.1 Model strategies

{{MODEL_TABLE}}

Qwen3-VL-8B-Instruct is the general-purpose model. The initial adapter updated only language modules. The follow-up uses QLoRA with NF4, a 4-bit compression format, and also lets adapters modify the multimodal merger and vision blocks 23 through 26. The merger connects image features to the language model, while the vision blocks are layers in the image-processing component. The training run updated 45.9 million numerical weights, 1.45% of the weights reported by the training software.

MedGemma 27B IT is the medically adapted generator. Its selected phase-one adapter used 4-bit QLoRA while leaving the image-processing component frozen. MedSigLIP 448 is the representation baseline. Its image encoder remains frozen and supplies embeddings to five logistic-regression classifiers selected on validation data. MedGemma and MedSigLIP used the first phase's 2,000 training images and 500 validation images; follow-up Qwen used the later 10,001-image training group and 2,005-image validation group. They were scored on the same confirmation cases, but their supervised training budgets were not equal. The comparison asks which available engineering strategy worked best under those conditions.

### 4.2 Pilot comparison and full Qwen training

The follow-up compared four small pilot training configurations on the same 1,011-image validation subset. Each pilot ran for 1,000 training updates. The configurations changed which parts of Qwen received adapters and used learning rates of either 0.00002 or 0.00005; the learning rate controls the size of each update. We selected the configuration with the highest macro-AUPRC, using macro-AUROC and then lower Brier probability error---the average squared gap between predicted probabilities and outcomes---as tie-breakers. No candidate was added after observing pilot results.

The configuration that adapted the language layers, image-language merger, and final four image-processing blocks at a learning rate of 0.00005 won with pilot AUPRC 0.180, compared with 0.171 for the language-only control. Within the pilot, adding merger and vision-side adapters improved validation AUPRC. Because the full follow-up also changed data volume and class frequencies, the pilot does not isolate the cause of the final gain. We restarted the selected configuration from the frozen base model and trained once over the 50,005 examples.

The same training job was split across eight NVIDIA H100 80GB GPUs. Each device processed eight examples at a time, producing 64 examples per training update and 782 planned updates. The run took 1,881 seconds and processed 26.6 examples per second. Those values document speed; they were not used to select the model. Full single-image validation compared saved model states, called checkpoints, from steps 312, 468, 624, and 780. Checkpoint 780 won with macro-AUPRC 0.170 and macro-AUROC 0.754.

### 4.3 Locked evaluation and negative controls

All ranking, probability-calibration, and confirmation scoring used the audited single-image procedure. A prior audit compared scoring one image at a time with scoring batches of eight images. Individual probabilities changed by as much as 0.0312. Batching would have been faster, but changing the numerical procedure after model selection would weaken the comparison.

Before confirmation, the selected checkpoint had to pass six checks: every planned validation and calibration case was scored; real-image AUPRC exceeded shuffled-image AUPRC; real-image AUPRC exceeded blank-image AUPRC; scores changed when the requested finding changed; at least 99% of the measured next-word probability stayed on the YES/NO pair; and the fixed list of confirmation cases remained untouched. The shuffled control pairs each prompt with the wrong image. The blank control removes image content. Together they test whether matched pixels affect ranking.

Finding-specific score cutoffs were fitted once on the separate calibration group by maximizing F1, with fixed tie-breakers. The adapter revision, checkpoint, prompt, score extraction, cutoffs, case lists, file hashes that act as digital fingerprints for detecting later changes, and metric code were then written to a lock record. Only after that record passed every check was the confirmation group scored.

{{WORKFLOW_FIGURE}}

### 4.4 Metrics and uncertainty

Macro metrics give each of the five findings equal weight and then average their scores. AUROC measures how often positives rank above negatives. AUPRC summarizes two questions together: when the model assigns high scores, how often is it correct, and how many true positives does it retrieve? AUPRC is primary here because all five findings are uncommon. F1 summarizes the balance between retrieving positives and avoiding false alarms after a YES/NO cutoff is chosen.

The Brier score is the average squared difference between predicted probabilities and outcomes. Expected calibration error (ECE) groups predictions by confidence and compares predicted confidence with how often the label actually occurs [10]. Lower Brier and ECE values are better.

We estimated uncertainty with 1,000 bootstrap resamples. A bootstrap repeatedly creates new comparison samples from the observed data. Here, each resample selects whole patients with replacement and keeps all images belonging to a selected patient together. The same resampled patients are used for both models, so the comparison remains paired. The follow-up criterion, specified and locked before confirmation, is satisfied only if the lower end of the 95% confidence interval for new minus prior Qwen macro-AUPRC is above zero. In plain language, the estimated improvement must remain positive even at the conservative end of the interval. AUROC, per-finding differences, and specialist comparisons are reported without changing that decision rule.

## 5 RESULTS

### 5.1 The first experiment established the specialization gap

On the full 25,596-image official test split, the initial language-only Qwen adapter reached macro-AUROC 0.687 and macro-AUPRC 0.202. Adapted MedGemma reached 0.780 and 0.295. The MedSigLIP linear probe reached 0.823 and 0.366. Paired patient-level intervals placed Qwen below both specialists for both metrics and for every finding. Qwen's raw probabilities were better calibrated, with Brier 0.089 and ECE 0.032, but its validation-selected cutoffs transferred poorly from the development sample that had been deliberately enriched with positive cases.

Qwen learned image-dependent signal in the first phase, yet its ranking remained well below the specialist models. The follow-up therefore used more training images from patient-separated groups, ordinary rather than artificially balanced class frequencies, a separate group for choosing YES/NO cutoffs, and limited QLoRA updates closer to the vision output.

### 5.2 The follow-up improved Qwen's primary metric

We rescored the original language-only adapter, hereafter "prior Qwen," on the same 5,003 confirmation images. It reached macro-AUPRC 0.1350; follow-up Qwen reached 0.1463. These values should not be compared with the earlier 0.202, which came from the official test split. The paired difference was +0.0113 with a 95% interval of +0.0032 to +0.0185. The lower bound is above zero, so the criterion written before evaluation passed. The relative increase is about 8.3%, but the absolute change is the more useful description.

Macro-AUROC moved from 0.7083 to 0.7113. The difference was +0.0029 with a 95% interval of -0.0066 to +0.0131. That interval crosses zero. The evidence therefore supports a small improvement in precision-recall ranking, not a broad improvement in every ranking metric.

{{PAIRED_COMPARISON_FIGURE}}

### 5.3 The gain was not uniform across findings

Atelectasis AUPRC increased by 0.0250, with a 95% interval from +0.0060 to +0.0459. Effusion increased by 0.0351, with an interval from +0.0112 to +0.0609. Both findings also improved in AUROC. Mass increased by 0.0075, but its interval crossed zero. Pneumothorax decreased by 0.0061 with an interval that crossed zero. Cardiomegaly decreased by 0.0053; its interval ended just below zero.

The macro result is therefore carried by atelectasis and effusion. It would be inaccurate to state that the follow-up improved chest X-ray recognition uniformly. The finding-level result also argues against using a single average as the only model-selection input when the five target labels differ in frequency and visual difficulty.

{{FINDING_DELTA_FIGURE}}

### 5.4 Specialist models retained a large advantage on the same cases

{{CONFIRMATION_TABLE}}

On the same 5,003 images, adapted MedGemma reached macro-AUPRC 0.2356 and MedSigLIP reached 0.3149, compared with 0.1463 for follow-up Qwen. Qwen minus MedGemma was -0.0893 with a 95% interval from -0.1192 to -0.0660. Qwen minus MedSigLIP was -0.1686 with an interval from -0.2084 to -0.1362. The corresponding AUROC intervals were also entirely below zero.

MedSigLIP led Qwen on every finding. The smallest AUPRC gap was for effusion: 0.523 for MedSigLIP versus 0.364 for Qwen. The largest proportional gap was for cardiomegaly: MedSigLIP reached 0.164, compared with 0.025 for Qwen. MedGemma also led Qwen on four findings by a wide margin; atelectasis was close at 0.195 versus 0.185. The result is consistent with the first phase despite the new patient group and stronger Qwen training configuration.

### 5.5 Controls and calibration

{{CONTROL_TABLE}}

The selected Qwen checkpoint reached validation AUPRC 0.170 with matched images. AUPRC fell to 0.0479 with shuffled images and 0.0458 with a blank image. The blank AUROC was 0.500, equivalent to chance ranking. On average, 99.974% of the measured next-word probability stayed on YES or NO rather than another word. These controls support the claim that matched image content contributed to ranking, rather than the finding name or label frequency alone.

On confirmation, Qwen had Brier 0.043 and ECE 0.025, compared with 0.310 and 0.339 for MedGemma and 0.120 and 0.247 for MedSigLIP.

Throughput favored MedSigLIP much more clearly. It extracted frozen embeddings at roughly 30 to 33 images per second per GPU. The audited generative path processed about one image per second per GPU. Under the tested hardware, batching, and scoring procedures, the encoder was both the best ranker and the fastest inference path.

## 6 DISCUSSION

### 6.1 Why gains differed across findings

Atelectasis and effusion were among the more common positive training targets, with 844 and 831 positive pairs, but example count is only one possible explanation for their gains. Visual appearance, label errors, prompt wording, or material encountered during pretraining may also matter. A controlled follow-up would keep the patients and number of examples fixed while changing only which model layers receive QLoRA adapters.

### 6.2 Why the encoder may fit the fixed-label task

MedSigLIP's design closely matches this task. During pretraining, it learned numerical features that place matching medical images and text close together. The present task asks for only five YES/NO scores, so a small classifier can use those features directly. Qwen instead passes image features through a merger and a language generator before producing the probability of a YES or NO word. That route supports more kinds of answers, but it adds work that this fixed-label task does not need.

The recommendation depends on the task. For these five fixed labels, MedSigLIP is the strongest option tested: it ranks better, runs much faster, and needs only small supervised classifiers. A generative VLM may justify lower classification efficiency for open-ended questions, report drafting, or interactive follow-up. We did not test those broader tasks here.

### 6.3 Calibration results

Qwen's Brier score and ECE were substantially lower than the specialists'. That pattern appeared in both experimental phases. Two mechanisms could produce it: direct comparison of the model's YES and NO probabilities, or conservative predictions when positive cases are uncommon. A model can stay close to the ordinary positive rate and score well on average probability error while still ordering positive examples poorly.

For that reason, ranking and calibration answer different questions. AUROC and AUPRC ask whether higher scores identify positives. Brier and ECE ask whether the probability scale matches observed frequencies. A usable system needs both, plus a YES/NO cutoff chosen around the consequences of missed findings and false alarms. The lower errors mean Qwen's scores matched observed frequencies better under this protocol; they do not make it the safer classifier.

### 6.4 Evaluation choices changed the credibility of the result

We kept patients together, fit YES/NO cutoffs on a separate calibration group, and scored the confirmation group once after all model-selection choices were fixed. Shuffled- and blank-image controls then checked whether the scores depended on the matched image. These choices made the small measured improvement more credible without changing the model itself.

The paired patient bootstrap was also important. A difference of 0.0113 is small enough that calculating uncertainty separately for each model, or treating repeated images from one patient as independent, could make the result look more certain than it is. Resampling whole patients keeps their repeated images together and evaluates both models on the same sampled patients. The AUPRC result still passed, while AUROC and several findings remained uncertain.

## 7 LIMITATIONS

The target labels are the largest limitation. ChestX-ray14 labels were mined from reports, and expert review has shown material differences from those labels [2]. Access to the official expert-reviewed subset remained denied after we submitted its request form, so we omitted it rather than use an unofficial copy. The paper therefore reports agreement with the public labels only.

The study uses one source dataset and five findings. It does not test another institution, scanner type, imaging angle, or label definition. The confirmation group comes from the NIH official training partition because the earlier official test had already been used in phase one. A fixed hash-based rule kept patient assignment reproducible and independent of the labels, but it does not create evidence that the result will transfer to another dataset.

The follow-up changes several things together. It increases the number of unique images, restores ordinary class frequencies, adds a separate group for choosing YES/NO cutoffs, and expands QLoRA into the merger and late vision blocks. The pilot comparison supports the selected training configuration, but the confirmation difference cannot be attributed to vision-side adaptation alone. Model families also differ in parameter count, pretraining data, architecture, and intended use. We also cannot rule out that a model encountered some benchmark content during pretraining.

The YES/NO cutoffs maximize F1 on one calibration group; they do not represent a real-world tradeoff between missed findings and false alarms. We did not test performance across demographic groups, whether the model located the finding, whether an explanation would reflect its actual process, or how it would perform on future live data.

Two operational deviations were recorded before they could influence a model choice. An automatic final checkpoint caused the cleanup policy to remove the planned step-156 checkpoint; we evaluated the four remaining pre-specified checkpoints and did not substitute the unplanned step-782 checkpoint. The first scoring attempt started only seven of eight jobs because each requested too many CPU cores. We stopped it after about 2% and reran all eight jobs without changing the model, cases, or scoring rules.

## 8 REPRODUCIBILITY AND ARTIFACTS

The project records model versions, patient case lists, file hashes, the checkpoint-selection rule, YES/NO cutoffs, controls, aggregate comparisons, and operational deviations. The final Qwen evidence bundle is also logged in Weights & Biases run 6rvgi0ag. W&B is a tracking copy. The saved aggregate result files are the authoritative record; their file hashes act as digital fingerprints that reveal later changes. Source scripts include the dataset audit, QLoRA trainers, single-image scorer, calibration lock, confirmation opener, and paired whole-patient comparison.

The report contains no local MIMIC-IV data. All images and labels used for this project came from the public NIH release. Row-level predictions and model checkpoints remain on the project's secured cluster storage; the submission package contains aggregate results and reproducible report code.

## 9 CONCLUSION

The follow-up met the AUPRC rule specified and locked before confirmation, but the increase was small, concentrated in two findings, and not accompanied by a clear AUROC improvement. MedGemma and MedSigLIP remained substantially better rankers on the same patients, while MedSigLIP was also far faster.

For this five-label benchmark, MedSigLIP is the practical starting point. A follow-up should separate the effect of adding more training data from the effect of placing QLoRA adapters in more image-processing layers, then evaluate on an accessible expert-labeled or external confirmation set.

## REFERENCES

[1] Xiaosong Wang, Yifan Peng, Le Lu, Zhiyong Lu, Mohammadhadi Bagheri, and Ronald M. Summers. 2017. ChestX-ray8: Hospital-Scale Chest X-Ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases. In Proceedings of CVPR 2017, 2097-2106. DOI: 10.1109/CVPR.2017.369.

[2] Anna Majkowska, Sid Mittal, David F. Steiner, et al. 2020. Chest Radiograph Interpretation with Deep Learning Models: Assessment with Radiologist-Adjudicated Reference Standards and Population-Adjusted Evaluation. Radiology 294, 2, 421-431. DOI: 10.1148/radiol.2019191293.

[3] Ekin Tiu, Ellie Talius, Pujan Patel, Curtis P. Langlotz, Andrew Y. Ng, and Pranav Rajpurkar. 2022. Expert-Level Detection of Pathologies from Unannotated Chest X-Ray Images via Self-Supervised Learning. Nature Biomedical Engineering 6, 1399-1406. DOI: 10.1038/s41551-022-00936-9.

[4] Xiaoman Zhang, Chaoyi Wu, Ya Zhang, Weidi Xie, and Yanfeng Wang. 2023. Knowledge-Enhanced Visual-Language Pre-Training on Chest Radiology Images. Nature Communications 14, 4542. DOI: 10.1038/s41467-023-40260-7.

[5] Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, and Luke Zettlemoyer. 2023. QLoRA: Efficient Finetuning of Quantized LLMs. In Advances in Neural Information Processing Systems 36. DOI: 10.52202/075280-0441.

[6] Andrew Sellergren, Sahar Kazemzadeh, Tiam Jaroensri, et al. 2025. MedGemma Technical Report. arXiv:2507.05201.

[7] Google. 2025. MedSigLIP Model Card, version 1.0.0. Hugging Face model documentation. Accessed August 10, 2026. https://huggingface.co/google/medsiglip-448.

[8] Qwen Team. 2025. Qwen3-VL Technical Report. arXiv:2511.21631.

[9] Takaya Saito and Marc Rehmsmeier. 2015. The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. PLOS ONE 10, 3, e0118432. DOI: 10.1371/journal.pone.0118432.

[10] Chuan Guo, Geoff Pleiss, Yu Sun, and Kilian Q. Weinberger. 2017. On Calibration of Modern Neural Networks. In Proceedings of ICML 2017, PMLR 70, 1321-1330.
