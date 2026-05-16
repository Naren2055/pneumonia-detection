# Pneumonia Detection – CNN Capstone Project

**Author:** A. Narendrababu S  
**Dataset:** RSNA Pneumonia Detection Challenge — Chest Radiographs (DICOM)  
**Source:** [RSNA / Kaggle (Stage 2)](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge)

---

## Project Overview

End-to-end pipeline for binary pneumonia detection from chest X-rays using:
- **Interim:** CNN built from scratch (PyTorch)
- **Final:** Transfer learning (MobileNetV2) + Gradio deployment demo

---

## Repository Structure

```
├── A. Narendrababu_S_PneumoniaDetection_Interim.ipynb   # Interim notebook
├── A. Narendrababu_S_PneumoniaDetection_Final.ipynb     # Final notebook
├── prepare_demo_subset.py   # Extract 1600-patient DICOM demo subset
├── write_notebooks.py       # Re-generate notebooks from source strings
├── requirements.txt         # Python dependencies
├── reports/                 # Project reports (PDF, DOCX, MD)
├── outputs/                 # Figures and saved model weights (generated)
│   ├── fig_*.png
│   └── *.pt  (excluded from git – too large)
├── data/                    # Extracted DICOMs (excluded from git)
└── .gitignore
```

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare demo subset (1600 patients, balanced)
```bash
python prepare_demo_subset.py
```
> Requires `stage_2_train_images.zip` and `stage_2_train_labels.csv` in the project root.

### 3. Run the notebook
Open `A. Narendrababu_S_PneumoniaDetection_Interim.ipynb` in Jupyter and run all cells.

---

## Key Results (Interim – Scratch CNN)

| Split      | Accuracy | ROC-AUC |
|------------|----------|---------|
| Validation | 74.17%   | —       |
| Test       | 71.25%   | 0.7603  |

**Test set per-class metrics (threshold = 0.5):**

| Class        | Precision | Recall | F1-Score |
|--------------|-----------|--------|----------|
| No Pneumonia | 0.7073    | 0.7250 | 0.7160   |
| Pneumonia    | 0.7179    | 0.7000 | 0.7089   |

---

## Notes

- Large files (`*.zip`, `*.dcm`, `*.pt`) are excluded from git via `.gitignore`.
- All raw code is kept in notebooks; the formal reports are in `reports/`.
