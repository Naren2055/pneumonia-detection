# Interim Project Report: Pneumonia Detection

**Learner Name:** A. Narendrababu S  
**Project Name:** PneumoniaDetection  
**Report Type:** Interim Project Report  
**Primary Objective:** Build and evaluate a CNN from scratch for binary pneumonia detection from chest radiographs.

---

## Executive Summary

This interim report presents a computer-vision workflow for pneumonia screening using RSNA Stage-2 chest X-ray DICOM data. The work covers data overview, EDA, preprocessing, and CNN model building from scratch, as required in the interim rubric.  

The model is developed as a **triage support tool** rather than an autonomous diagnosis engine. Operationally, this means the system should help prioritize suspicious scans for faster radiologist review, with emphasis on minimizing false negatives.

---

## 1. Data Overview

### 1.1 Methodology

- Imported patient-label data from `stage_2_train_labels.csv`.
- Converted box-level labels to patient-level labels using `max(Target)` per `patientId`.
- Linked labels with available DICOM images.
- Built leakage-safe data partitions at the patient level.

### 1.2 Data Shape and Structure

- Raw label rows (box-level): **30,228**
- Patient-level records with available DICOM files (demo execution set): **1,600**
- Binary target:
  - `0` = no pneumonia opacity
  - `1` = pneumonia opacity present

### 1.3 Train / Validation / Test Split

Patient-level stratified split (70/15/15) to avoid leakage:

- Train patients: **1,120**
- Validation patients: **240**
- Test patients: **240**

Class distribution by split:

- Train: `{0: 560, 1: 560}`
- Validation: `{0: 120, 1: 120}`
- Test: `{0: 120, 1: 120}`

### 1.4 Business Implication

Patient-level splitting is critical in healthcare AI. If images from the same patient appear across train and test, reported model performance becomes inflated and unsafe for deployment decisions.

---

## 2. Exploratory Data Analysis (EDA)

### 2.1 Methodology

- Plotted class-count distribution.
- Displayed random images from each class and printed corresponding labels.
- Inspected visual variability in intensity and texture.

### 2.2 EDA Outputs

- **Figure 1:** Class imbalance chart (`outputs/fig1_class_imbalance.png`)
- **Figure 2:** Random class-wise radiograph samples (`outputs/fig2_random_raw.png`)

### 2.3 Key Observations

1. Raw dataset is clinically diverse, with substantial variability in exposure and appearance.
2. Binary target framing supports the immediate triage use case.
3. Visual heterogeneity motivates robust normalization and regularization.

### 2.4 Business Implication

In triage workflows, high variability across scanners and patient profiles can reduce model reliability. A production strategy must include periodic drift checks and recalibration, not just one-time training.

---

## 3. Data Preprocessing

### 3.1 Methodology

- Loaded DICOMs with `pydicom`.
- Converted to grayscale (or channel-averaged if multi-channel).
- Resized images to `224 x 224`.
- Applied min-max normalization to map intensities to `[0,1]`.
- Created PyTorch datasets and data loaders for train/val/test.

### 3.2 Preprocessing Outputs

- **Figure 3:** Before vs after preprocessing (`outputs/fig3_before_after.png`)

### 3.3 Business Implication

Standard preprocessing improves robustness and reduces non-clinical variance. This lowers the risk that model predictions are driven by scanner artifacts rather than pulmonary patterns.

---

## 4. Model Building (CNN from Scratch)

### 4.1 Methodology

- CNN architecture: stacked Conv2D + BatchNorm + ReLU + MaxPool blocks.
- Dense head with dropout for regularization.
- Loss: `BCEWithLogitsLoss`.
- Optimizer: Adam.
- Early stopping using validation loss.

### 4.2 Training Diagnostics

- **Figure 4:** Training and validation loss (`outputs/fig_training_curves.png`)
- **Figure 5:** Validation accuracy trend (`outputs/fig_training_curves.png`)

### 4.3 Test-set Performance

- Accuracy: **0.7125**
- ROC-AUC: **0.7603**
- Per-class metrics:
  - Class 0 precision/recall/F1: **0.7073 / 0.7250 / 0.7160**
  - Class 1 precision/recall/F1: **0.7179 / 0.7000 / 0.7089**

Evaluation visuals:

- **Figure 6:** Confusion matrix (`outputs/fig_confusion_matrix.png`)
- **Figure 7:** ROC curve (`outputs/fig_roc.png`)
- **Figure 8:** Precision-Recall curve (`outputs/fig_pr_curve.png`)

Threshold sensitivity summary:

- **Table 1:** Threshold trade-off table (`outputs/table_threshold_tradeoff.csv`)
  - At threshold `0.2`, recall is high (**0.975**) but precision drops.
  - At threshold `0.6`, precision rises (**0.7865**) but recall drops (**0.5833**).
  - Threshold `0.5` offers a balanced interim operating point.

### 4.4 Performance Commentary

The model demonstrates meaningful separability for an interim baseline. While the AUC indicates useful ranking capability, the threshold choice must follow operational priorities:

- **Screening-priority mode:** lower threshold to maximize recall.
- **Alert-fatigue control mode:** higher threshold to improve precision.

### 4.5 Business Implication

False negatives in pneumonia triage can delay critical intervention. Therefore, deployment should begin with recall-focused thresholds and clinician oversight, then optimize precision through transfer learning and calibration in the final phase.

---

## 5. Interim Conclusions

1. The pipeline successfully satisfies all interim rubric components:
   - Data overview
   - EDA with class visuals and observations
   - Preprocessing and split strategy
   - CNN model training and performance commentary
2. Baseline model is viable for triage-assist experimentation.
3. Next phase should add transfer learning and deployment packaging with governance controls.

---

## 6. Risks, Limitations, and Controls

- Interim execution used a manageable subset for runtime feasibility; final benchmarking should include full-scale execution.
- Model is trained for educational project goals and is **not for direct clinical diagnosis**.
- Thresholds should be validated with domain experts before any real-world use.
- External validation across hospitals/scanners is necessary before deployment claims.

---

## 7. References

1. RSNA Pneumonia Detection Challenge (Kaggle): https://www.kaggle.com/c/rsna-pneumonia-detection-challenge  
2. Project guideline PDF provided in course workspace.

---

## Appendix

### Appendix A: Code and Reproducibility Evidence

- Executed notebook HTML:
  - `A. Narendrababu_S_PneumoniaDetection_InterimNotebook.html`
- Executed notebook source:
  - `A. Narendrababu_S_PneumoniaDetection_Interim.ipynb`

### Appendix B: Key Artifacts

- `outputs/fig1_class_imbalance.png`
- `outputs/fig2_random_raw.png`
- `outputs/fig3_before_after.png`
- `outputs/fig_training_curves.png`
- `outputs/fig_confusion_matrix.png`
- `outputs/fig_roc.png`
- `outputs/fig_pr_curve.png`
- `outputs/table_threshold_tradeoff.csv`
- `outputs/scratch_cnn_best.pt`

### Appendix C: Additional Notes

- Runtime environment used PyTorch CPU build due to Python 3.14 wheel constraints.
- GPU usage can be enabled in a Python 3.11/3.12 environment with CUDA-compatible PyTorch.

