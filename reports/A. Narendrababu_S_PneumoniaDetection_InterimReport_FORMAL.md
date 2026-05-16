# Interim Project Report: Pneumonia Detection

**A. Narendrababu S** | **PneumoniaDetection** | May 2026

> Source mirror exported from the formal DOCX for version control and PDF conversion via Pandoc.

Interim Project Report:
Computer Vision for Pneumonia Detection from Chest Radiographs
(Convolutional Neural Network Baseline)
Learner: A. Narendrababu S
Project: PneumoniaDetection
Submission artefact: Interim milestone (through CNN model building)
Date: May 2026

# Table of Contents

Right-click, Update Field to refresh the Table of Contents.
Note: In Microsoft Word, right-click the Table of Contents and select "Update Field" to populate page numbers and entries.

# Executive Summary
This interim report documents the design, implementation, and evaluation of a convolutional neural network baseline for binary pneumonia detection from posterior-anterior and lateral chest radiographs released through the RSNA Pneumonia Detection Challenge on Kaggle. The objective is framed as a clinical decision-support and triage use case: prioritising examinations that require timely radiologist review, rather than substituting expert interpretation.
The workflow adheres to the interim evaluation rubric: structured data overview, exploratory data analysis with class-aware visual review, rigorous preprocessing including grayscale conversion and intensity normalization, patient-level partitioning into training, validation, and test cohorts, and training of a CNN constructed without pretrained weights.
Quantitative results on the held-out test partition (executed study configuration summarised under Data Overview and Model Building) yield a test accuracy of 0.7125 and a receiver operating characteristic area under the curve (ROC-AUC) of 0.7603. These metrics support feasibility of a screening ranker, subject to the operational caveats regarding threshold selection, class imbalance, and external validation discussed later.
## Document roadmap
Section 1 summarises scope; Section 2 characterises data provenance and splits; Section 3 presents EDA; Section 4 details preprocessing; Section 5 describes the baseline CNN, training protocol, and quantitative results; Section 6 discusses business implications; Section 7 lists limitations; Section 8 concludes; Section 9 outlines improvements; Appendix A documents verification artefacts; References cite peer-reviewed and authoritative sources.
# Introduction and Scope
Pneumonia remains a major cause of morbidity and mortality globally, particularly in paediatric and older adult populations, and places substantial demand on emergency and inpatient imaging services (World Health Organization, 2023). Chest radiography is among the most widely available imaging modalities for suspected lower respiratory tract infection; however, interpretation is subjective, time-sensitive, and vulnerable to backlog during surge periods.
Deep convolutional networks have demonstrated promising performance on large chest radiograph corpora when trained under careful supervision and evaluated with leakage-aware protocols (Rajpurkar et al., 2017; Wang et al., 2017). Institutional adoption nonetheless requires realistic performance estimation, human factors design, and governance aligned with medical device risk management principles (U.S. Food and Drug Administration, 2024).
This interim deliverable intentionally stops at baseline CNN modelling; transfer learning, packaging, and deployment appear in the final milestone. The remainder of the report is organised to support business and clinical stakeholders: technical methodology is paired with interpretive commentary linking analytic choices to operational consequences.
## Related work and technical positioning
Chest radiography classification has advanced rapidly with large labelled corpora and convolutional architectures. Wang et al. (2017) demonstrated that weakly supervised deep models can scale to hospital-grade chest X-ray archives, motivating standardised preprocessing and transparent evaluation protocols. Rajpurkar et al. (2017) further showed that dense convolutional networks can approach expert-level sensitivity for pneumonia on a curated test bed, underscoring both opportunity and responsibility in translating such systems to workflow.
The present interim study adopts a deliberately conservative baseline: a compact CNN without pretrained weights, trained from end to end on patient-disjoint splits. This choice establishes a lower bound against which transfer learning and architectural refinements (final milestone) can be compared, which is analytically valuable for procurement and research governance.
Broader reviews of deep learning in medical image analysis emphasise recurring themes: careful dataset curation, transparent preprocessing, realistic validation, and multidisciplinary governance (Litjens et al., 2017). Those themes structure the remainder of this document.
## Stakeholders and intended use context
Primary beneficiaries include hospital operations leadership (throughput and queue management), referring clinicians (earlier escalation of high-risk cases), and imaging departments (workload smoothing). The model is not positioned as a standalone diagnostic device; rather, it is framed as decision support subject to professional interpretation and institutional policy.
# Data Overview
## Methodology
Training labels originate from stage_2_train_labels.csv, which encodes bounding-box level annotations linked to anonymised patient identifiers. For binary modelling, labels were aggregated to the patient level by assigning each patient the maximum of the binary target column across all associated rows, so that any radiographic evidence of lung opacity flags the patient as positive. This aggregation is consistent with the project objective of patient-level triage.
Radiographs are provided as DICOM files within stage_2_train_images.zip. Supplementary categorical labels appear in stage_2_detailed_class_info.csv (Normal; No Lung Opacity / Not Normal; Lung Opacity). The interim CNN baseline uses the binary target derived from stage_2_train_labels.csv for consistency with the interim modelling requirement; the detailed class file supports qualitative contextualisation of heterogeneous negative cases in discussion.
The RSNA challenge corpus is distributed for research and educational benchmarking (RSNA, Kaggle). Institutional redeployment would require explicit licensing, independent ethics review, and alignment with local privacy law. From a business standpoint, data provenance artefacts (inventory tables, version control on preprocessing scripts, and executed notebook exports) form part of an auditable model dossier.
## Dataset inventory and shapes
Table 1. Inventory of primary data and artefacts in the project workspace.
The raw label file contains approximately 30227 annotator rows excluding the header. The executed interim study instantiates modelling on a stratified subset of 1600 patients with on-disk DICOM files, preserving class balance within each split after stratification. The full training archive contains on the order of tens of thousands of studies; scaling optimisation to that regime is flagged under What Can Be Improved.
## Train, validation, and test design
Patient-level stratified partitioning (approximately 70% train, 15% validation, 15% test) prevents the same individual from contributing to both training and evaluation, which would inflate metrics and mislead deployment planning.
In the executed configuration, training comprises 1120 patients, validation 240 patients, and testing 240 patients.
Training class counts: train {0: 560, 1: 560}.
Validation class counts: val {0: 120, 1: 120}.
Test class counts: test {0: 120, 1: 120}.
Business implication: well-defined cohort boundaries allow defensible service-level agreements on review turnaround time and expected queue composition when a triage model is piloted.
# Exploratory Data Analysis
## Methodology
Summarised class prevalence at patient level after alignment with available DICOM files.
Visualised randomly sampled radiographs for each outcome class with identifiers logged.
Discussed imbalance, acquisition diversity, and implications for metrics and thresholds.
## Observations

Figure 1. Patient-level class distribution (executed subset).
In the full competition corpus, negative examinations typically outnumber opacity-positive cases; the executed stratified subset used here balances classes to stabilise gradient estimates during baseline training. In operational data, imbalance often reappears; therefore precision-recall and threshold analysis remain essential complements to accuracy (Davis & Goadrich, 2006).

Figure 2. Randomly sampled chest radiographs by class prior to resizing (illustrative of heterogeneity).
Radiographs vary in exposure, field coverage, and noise characteristics. Such variation implies that preprocessing and augmentation (in later milestones) materially affect generalisation. From a business perspective, site-specific calibration may be required when deploying beyond the training site mix.
## EDA-derived modelling implications
Exploratory review motivates several modelling commitments. First, intensity normalisation is not merely a technical convenience; it reduces sensitivity to over- and under-exposure that correlate with scanner protocol rather than pathology. Second, class imbalance in operational settings elevates the importance of metrics beyond accuracy, which is why PR analysis accompanies ROC reporting in this study.
Third, qualitative differences between 'no opacity' and 'other abnormality without consolidation' categories—reflected in stage_2_detailed_class_info.csv—remind stakeholders that binary triage simplifies a richer clinical taxonomy. Some cases flagged as negative under the binary target may still merit follow-up for alternate findings; business processes must not conflate triage outputs with comprehensive diagnostic clearance.
# Data Preprocessing
## Methodology
Each DICOM instance was decoded with the pydicom reference implementation for Python (pydicom Contributors, 2026). Pixel arrays were cast to single-precision floating point. Multi-channel arrays, if present, were reduced to a single grayscale channel by arithmetic averaging so that the network input tensor has shape (1, height, width), matching the interim requirement to convert multi-channel inputs to a single grayscale plane.
Per-image min-max normalisation maps intensities to the interval [0, 1] after guarding against division by zero. Images were bilinearly resized to 224×224 pixels to standardise tensor geometry, a common compromise between spatial detail and computational budget in radiograph CNNs (Wang et al., 2017).
Mini-batches of size 16 were formed for optimisation. Shuffling was applied only to the training loader to encourage stochastic gradient diversity.

Figure 3. Illustrative preprocessing: native DICOM appearance versus resized, normalised grayscale input.
Business implication: transparent preprocessing assumptions should appear in model cards and clinician training so that users understand which acquisition differences may degrade performance.
## Quality control and reproducibility hooks
Formal quality management for imaging AI typically includes versioned datasets, frozen preprocessing pipelines, and artefact hashes for model weights. In this interim phase, those controls are partially realised through the executed notebook HTML export and the outputs directory, which should be archived without modification prior to submission.
From a research-integrity perspective, any subsequent PDF conversion from this Word file should preserve figure resolution so that reviewers can verify labels and axis ranges; low-resolution rasterisation can invalidate grading criteria related to plot legibility.
# Model Building
## Convolutional neural network architecture
The interim model is a custom, fully convolutional feature extractor terminated by a regularised classifier head. The design follows classical hierarchies in which early layers respond to local edges and textures, while deeper layers integrate spatial context across the lung fields (LeCun et al., 1998). Batch normalisation after each convolution accelerates optimisation and stabilises layer inputs at scale (Ioffe & Szegedy, 2015).
The tensor flows through four convolutional stages. Each stage applies a 3×3 convolution with padding preserving spatial resolution before pooling, followed by batch normalisation and a rectified linear activation. Max-pooling with stride two halves spatial height and width after each block. Channel widths expand from 32 to 64, then 128, then 128, encoding progressively richer feature maps while downsampling to moderate parameter count relative to naive fully connected stacks.
Each convolutional kernel operates as a local linear filter that responds to oriented edges, textures, and, at increasing depth, spatially extended tissue patterns. The progressive widening of channel dimension compensates for spatial downsampling: as each location aggregates a larger receptive field on the input image, additional channels provide capacity to represent distinct feature detectors without collapsing information prematurely.
Rectified linear activations introduce sparsity and mitigate vanishing-gradient issues in deep stacks compared with saturating nonlinearities, which is particularly helpful when training moderately deep networks without residual shortcuts (LeCun et al., 1998).
Given an input size of 224×224, four successive 2×2 max-pooling operations reduce each spatial dimension by a factor of 16, yielding a feature map of size 14×14 with 128 channels. The penultimate representation is flattened and passed through a fully connected layer of 256 units with rectified linear activation, followed by dropout at probability 0.5 to mitigate co-adaptation on limited sample sizes (Srivastava et al., 2014). A single linear output emits logits for binary classification.

Table 2. Layer-wise summary of the scratch CNN baseline.
## Inductive bias and model capacity
Architectural depth and width determine model capacity—the richness of representable functions. Insufficient capacity underfits subtle patterns; excessive capacity overfits limited samples. The chosen configuration is deliberately moderate, consistent with an educational baseline and a relatively compact training regime. Regularisation through dropout complements architectural restraint by stochastically disabling hidden units during training (Srivastava et al., 2014).
From a scientific communication perspective, the tabular architecture summary enables reviewers to compare this design against standard backbones used in medical imaging research, facilitating fair critique when the final report introduces transfer learning.
## Loss function and output semantics
The training objective is binary cross-entropy with logits, which is numerically stable for sigmoid outputs and standard for dichotomous medical image tasks. Posterior class probability is obtained via the logistic sigmoid of the scalar logit.
## Training process
Parameters were optimised with Adam (Kingma & Ba, 2015), a method well suited to moderately sized vision models without extensive hand-tuning of per-parameter learning rates. A fixed learning rate of 1e-3 was used in the executed notebook configuration. Training and validation losses were monitored each epoch.
Batch normalisation re-centres and rescales activations using batch statistics during training and running averages at inference, which dampens internal covariate shift and tends to improve convergence speed (Ioffe & Szegedy, 2015). In medical imaging contexts with domain shift across scanners, batch statistics can differ by site; monitoring activation statistics post-deployment is a recommended operational quality practice even when not explicitly modelled in this interim baseline.
Early stopping tracked validation loss with patience of five epochs without improvement; the best parameter snapshot by validation loss was restored for test evaluation, reducing overfitting risk on the relatively compact demonstration cohort.
The executed training schedule used six epochs in the stratified demo configuration, balancing runtime with convergence for coursework reproduction. A longer schedule with cosine or step decay may yield incremental gains on the full dataset.
Gradient-based optimisation alternates forward propagation (computing logits and loss), backward propagation (assigning credit to parameters via the chain rule), and parameter updates. In convolutional networks, weight sharing drastically reduces parameter count relative to fully connected layers on full-resolution pixels, which is one reason CNNs remain the workhorse architecture for radiograph classification despite newer architectures in other domains.

Figure 4. Training and validation loss dynamics; validation accuracy trajectory over epochs.
## Evaluation protocol
Held-out test performance is summarised with accuracy, per-class precision, recall, and F1, plus ROC-AUC. Confusion matrices disaggregate false positives and false negatives, which carry asymmetric clinical costs in triage settings.
Because prevalence may differ between training and live deployment, threshold sweeps articulate the trade-off between sensitivity and positive predictive value for operational planners.
## Metric selection and class imbalance
ROC-AUC summarises ranking quality across thresholds, whereas PR curves emphasise performance on the positive class under skew—often more aligned with screening priorities (Davis & Goadrich, 2006). Reporting both mitigates the risk that a single metric paints an incomplete picture for leadership.
Interpretation should also acknowledge that test-set performance estimates carry sampling uncertainty. Confidence intervals—computed via bootstrap resampling in future work—would quantify variability and support more honest communication with clinical partners.

Figure 5. Confusion matrix on the held-out test partition.

Figure 6. ROC curve on the test partition.

Figure 7. Precision-recall curve (informative under class skew).
Table 3. Threshold sensitivity analysis on the test set.
## Results summary
On the executed test split, overall accuracy was 0.7125 and ROC-AUC was 0.7603. Per-class metrics from the notebook output were: Per-class precision/recall/F1: [0.70731707 0.71794872] [0.725 0.7  ] [0.71604938 0.70886076].
Observation: ROC-AUC above 0.75 on this subset indicates moderate discriminative ranking ability but does not guarantee clinical readiness. Reliability diagrams, calibration, and prospective evaluation would be prerequisite for production claims (Guo et al., 2017).
# Discussion and Business Implications
## Operational interpretation of metrics
Executive leaders should interpret accuracy jointly with prevalence and decision thresholds. Under class skew, accuracy can remain high while minority-class recall collapses. The precision-recall curve and threshold table supplied in this report articulate the sensitivity-positive predictive value frontier for planning review workload and escalation rules (Davis & Goadrich, 2006).
For example, low thresholds increase the volume of cases surfaced to radiologists, trading precision for recall. That trade is economically rational when the marginal cost of expert review is smaller than the cost of a delayed pneumonia diagnosis, but it becomes untenable if alert volume induces fatigue-driven errors.
## Risk management and governance
Governance for machine-learning-based radiology assistance commonly references Software as a Medical Device frameworks, emphasising intended use, validation evidence, change control, and post-market monitoring (U.S. Food and Drug Administration, 2024). Even in educational deployments, adopting those disciplines early accelerates later regulatory alignment.
Documentation should capture which cohorts were represented in training, which preprocessing assumptions propagate to inference, and how frequently models will be recalibrated when scanners or protocols evolve.
## Ethics and fairness considerations
Disparate performance across demographic or site strata can produce inequitable triage. Subgroup evaluation was not exhaustive in this interim phase; it is nevertheless a non-negotiable component of any business case that claims equitable access to timely diagnosis.
## KPI mapping for service management
Service managers translate model outputs into concrete operational indicators. Beyond discrimination metrics such as AUC, leadership teams typically monitor alert rate (fraction of studies exceeding the triage threshold), median time-to-first-review for flagged cases, and reconciliation rate between model suggestions and final radiologist reports. These operational KPIs connect the statistical learning objective to measurable changes in patient flow.
A financial framing complements the clinical framing. Suppose an institution processes N chest radiographs daily and that triage reduces mean radiologist handling time per low-risk study through batching. Even modest percentage reductions in review time multiply into full-time-equivalent capacity when annual volumes are large. Conversely, excessive false positives consume capacity and can erode trust, which is why threshold policy must be co-owned by operational leads.
## Decision theory and threshold policy
Decision-theoretic framing formalises the threshold choice as a balance between expected costs of false negatives and false positives. Although exact cost ratios are seldom known precisely, qualitative ordering—missed pneumonia generally dominates unnecessary workup in severity—guides interim defaults. The tabulated threshold sweep supplies empirical estimates of precision and recall to inform governance workshops where those ratios are debated.
Organisations often adopt staged rollouts: a shadow mode in which scores are logged but not shown to readers, followed by a reader-alert mode with mandatory acknowledgement, and only later automation of queue ordering. Such phasing limits patient-safety risk while collecting real-world performance data.
## Communication with non-technical stakeholders
Non-technical executives should receive translations of model behaviour that avoid implying certainty. Instead of stating that the model diagnoses pneumonia, communications should describe risk scores, uncertainty bands (when available), and triage consequences. Visual aids in this report—confusion matrices and ROC/PR curves—support those explanations by showing trade-offs rather than single-number overconfidence.
# Limitations
The interim analysis used a balanced, runtime-friendly subset; performance on the full 26k+ training images may differ. Label noise, inter-rater variability, and hidden stratification by hospital or device were not exhaustively audited here.
The baseline excludes strong inductive biases now common in medical imaging, including transfer learning from ImageNet or radiology-specific pretraining, as well as segmentation-based attention and ensemble methods highlighted in related work (Rajpurkar et al., 2017).
Ground-truth labels in public challenges reflect consensus or majority rules that may not reflect bedside truth in every case. Business stakeholders should treat the model as an aid aligned with institutional gold standards rather than an oracle.
Hardware and software context also bound conclusions: the accompanying technical log notes that the executed environment used a CPU build of PyTorch under Python 3.14, which precluded GPU acceleration; throughput in a hospital inference service would differ materially once batched GPU execution is enabled.
# Conclusions
The interim milestone delivers a reproducible, leakage-aware pipeline and a scratch CNN that achieves non-trivial discrimination on a held-out test partition, with interpretable trade-offs across decision thresholds. The evidence supports continuation toward transfer-learned models, calibration-aware deployment interfaces, and prospective validation.
## Management recommendations at interim gate
Leaders approving continuation should require (i) confirmation that evaluation splits remain patient-disjoint in scaled training, (ii) adoption of a documented threshold policy tied to clinical risk appetite, (iii) a plan for subgroup analysis on age bands and acquisition metadata when available, and (iv) allocation of infrastructure for reproducible training and versioning.
Financing discussions should separate one-off research costs from steady-state operational costs, including GPU capacity, monitoring dashboards, and compliance documentation. Treating AI as a capitalised software asset with lifecycle maintenance avoids unsustainable 'one-and-done' deployments.
Finally, success metrics should combine clinical and operational dimensions: time-to-antibiotics for confirmed pneumonia where applicable, length-of-stay impacts, read turnaround times, and reader satisfaction surveys. Multidimensional success criteria reduce the hazard of optimising a single metric that misaligns with holistic patient care.
# What Can Be Improved
Scale training to the full RSNA training set with class-aware sampling or loss weighting to reflect real-world prevalence.
Introduce transfer learning (e.g., ImageNet-initialised backbones or domain-specific pretraining) and systematic hyperparameter search.
Add strong data augmentation (rotation, intensity jitter, random crops) to improve robustness to acquisition drift.
Calibrate predicted probabilities (temperature scaling or Platt scaling) and report expected calibration error.
Conduct external validation across hospitals, scanner vendors, and subpopulations; monitor slice-wise and demographic performance for fairness.
Implement human-in-the-loop review UX with audit trails, explainability aids (Grad-CAM overlays), and integration with PACS workflow.
Roadmap prioritisation should be driven jointly by clinical risk owners and data science leads: the former define acceptable error trade-offs and escalation rules; the latter estimate incremental AUC, calibration, and latency gains from each engineering investment.
Finally, organisational readiness—governance committees, incident response for model errors, and continuous education for technologists and clinicians—often determines whether algorithmic gains translate into measurable patient benefit. Technical excellence without adoption discipline rarely suffices in healthcare.
# Extended methods narrative (for audit and peer review)
## Assumptions underlying the supervised learning formulation
Supervised learning assumes that training labels are sufficiently accurate and representative of future deployment environments. In radiology, labels inherit human variability: expert readers may disagree on subtle infiltrates, and bounding-box targets can introduce partial annotations. Aggregation to patient-level targets mitigates some inconsistency but cannot eliminate it. Business owners should therefore budget for periodic label audits and clinician roundtables when models influence patient flow.
A second assumption is conditional independence between patients. Patient-level splitting enforces approximate independence across sets, yet institutional clustering—multiple patients imaged on similar protocols—can induce latent correlation. Cluster-robust evaluation (e.g., held-out hospitals) is a natural extension beyond this interim analysis.
## Interpretation of training and validation curves
Training curves synthesise optimisation health. Diverging training and validation loss often signals overfitting, whereas parallel improvement suggests adequate capacity and regularisation balance. Accuracy on validation data should be interpreted cautiously when classes are balanced artificially; operational accuracy will track prevalence once class priors shift.
Practitioners also examine convergence speed: rapid initial decline followed by plateau may indicate need for learning-rate schedules, while oscillatory loss may motivate batch-size or gradient clipping adjustments. These engineering details are deferred in the interim to preserve focus on rubric fundamentals.
## Relationship to deep learning baselines in the literature
Published chest X-ray models frequently leverage ImageNet pretraining and larger architectures. Relative to those approaches, the scratch CNN is expected to exhibit lower sample efficiency. That expectation does not diminish its pedagogical or baseline value; rather, it clarifies where improvement margin exists for the final milestone.
The CheXNet study (Rajpurkar et al., 2017) remains a touchstone for stakeholder conversations because it articulates both performance claims and methodological caution. Even when headline metrics are impressive, independent replication remains essential—an organisational lesson as much as a scientific one.
## Data protection and secondary use
Institutional review and patient consent frameworks govern secondary use of medical images. Public challenge datasets are distributed under competition rules distinct from routine care data governance. Managers must not assume that permissions for research reproduction automatically extend to product deployment within their own health systems.
## Handoff to engineering teams
An engineering handoff package would consolidate environment specifications (Python version, library versions), random seeds, training durations, hardware profiles, and artefacts (weights, normalisation statistics if applicable). Although this interim model does not serialise batch-norm population statistics separately—PyTorch modules embed running means and variances—the principle of artefact completeness applies to downstream services packaging the network.
Latency budgets are equally relevant: single-image inference time, batch throughput, CPU vs GPU paths, and integration overhead with PACS influence whether triage can operate in near real-time during peak emergency volume.
## Scenario planning and sensitivity to prevalence
Positive predictive value scales with prevalence even when sensitivity and specificity remain fixed. Scenario planning should therefore simulate plausible prevalence values—including outbreak scenarios—to avoid operational surprise when alert volumes spike or fall.
Executive dashboards can present ranges: expected alerts per day under baseline prevalence and under seasonal respiratory surge, paired with staffing models for responsive coverage.
## Lessons for procurement and vendor diligence
Hospitals evaluating commercial imaging AI should demand documentation comparable in spirit to this report: intended use, cohort description, splitting strategy, preprocessing, uncertainty communication, and post-market monitoring commitments. Vendor responses lacking those elements warrant elevated scrutiny.
Internally developed models incur parallel obligations; the institution becomes the accountable manufacturer under many regulatory paradigms once software influences clinical decisions beyond pure research.
# Appendix A. Reproducibility and verification artefacts
Verification for this interim milestone is anchored on the executed Jupyter notebook exported to HTML under the filename A. Narendrababu_S_PneumoniaDetection_InterimNotebook.html, which must contain non-empty outputs for training, metric computation, and figure generation. The present Word document embeds static figures from the outputs directory to preserve layout in print, but the HTML notebook remains the authoritative record of code execution.
# References
[1] Davis, J., & Goadrich, M. (2006). The relationship between Precision-Recall and ROC curves. Proceedings of the 23rd International Conference on Machine Learning (ICML). https://doi.org/10.1145/1143844.1143874
[2] U.S. Food and Drug Administration. (2024). Software as a Medical Device (SaMD). https://www.fda.gov/medical-devices/software-medical-device-samd
[3] Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. Proceedings of the 34th International Conference on Machine Learning (ICML). arXiv:1706.04599. https://arxiv.org/abs/1706.04599
[4] Ioffe, S., & Szegedy, C. (2015). Batch normalization: accelerating deep network training by reducing internal covariate shift. Proceedings of the 32nd International Conference on Machine Learning (ICML). http://proceedings.mlr.press/v37/ioffe15.html
[5] Kingma, D. P., & Ba, J. (2015). Adam: a method for stochastic optimization. International Conference on Learning Representations (ICLR). https://arxiv.org/abs/1412.6980
[6] LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. Proceedings of the IEEE. https://ieeexplore.ieee.org/document/726791
[7] pydicom Contributors. (2026). pydicom documentation (stable). https://pydicom.github.io/pydicom/stable/index.html
[8] Rajpurkar, P., et al. (2017). CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep learning. arXiv:1711.05225. https://arxiv.org/abs/1711.05225
[9] RSNA Pneumonia Detection Challenge. Kaggle. https://www.kaggle.com/c/rsna-pneumonia-detection-challenge
[10] Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: a simple way to prevent neural networks from overfitting. Journal of Machine Learning Research, 15(56), 1929–1958. http://jmlr.org/papers/v15/srivastava14a.html
[11] Wang, X., et al. (2017). ChestX-ray8: hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization. IEEE Conference on Computer Vision and Pattern Recognition (CVPR). https://doi.org/10.1109/CVPR.2017.369
[12] World Health Organization. (2023). Pneumonia. Fact sheet. https://www.who.int/news-room/fact-sheets/detail/pneumonia
[13] Litjens, G., Kooi, T., Bejnordi, B. E., et al. (2017). A survey on deep learning in medical image analysis. Medical Image Analysis, 42, 60–88. https://doi.org/10.1016/j.media.2017.07.005
