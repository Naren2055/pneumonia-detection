from __future__ import annotations

from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches


ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
OUTPUTS = ROOT / "outputs"
OUT_DOCX = REPORTS / "A. Narendrababu_S_PneumoniaDetection_InterimReport.docx"


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr_text)
    run._r.append(fld_char2)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    doc.add_heading(text, level=level)


def add_para(doc: Document, text: str) -> None:
    doc.add_paragraph(text)


def add_bullets(doc: Document, lines: list[str]) -> None:
    for line in lines:
        doc.add_paragraph(line, style="List Bullet")


def add_figure(doc: Document, image_name: str, caption: str, width: float = 6.4) -> None:
    p = OUTPUTS / image_name
    if p.exists():
        doc.add_picture(str(p), width=Inches(width))
    else:
        doc.add_paragraph(f"[Missing figure: {image_name}]")
    cap = doc.add_paragraph(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_threshold_table(doc: Document) -> None:
    csv_path = OUTPUTS / "table_threshold_tradeoff.csv"
    if not csv_path.exists():
        doc.add_paragraph("[Missing table_threshold_tradeoff.csv]")
        return
    df = pd.read_csv(csv_path).round(4)
    doc.add_paragraph("Table 1. Threshold trade-off summary (test).")
    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, c in enumerate(df.columns):
        hdr[i].text = c
    for _, r in df.iterrows():
        cells = table.add_row().cells
        for i, c in enumerate(df.columns):
            cells[i].text = str(r[c])


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    doc = Document()

    # Footer page numbering
    section = doc.sections[0]
    footer = section.footer
    add_page_number(footer.paragraphs[0])

    add_heading(doc, "Interim Project Report: Pneumonia Detection", 0)
    add_para(doc, "Learner Name: A. Narendrababu S")
    add_para(doc, "Project Name: PneumoniaDetection")
    add_para(doc, "Primary Objective: Build and evaluate a CNN from scratch for binary pneumonia detection.")

    add_heading(doc, "Executive Summary", 1)
    add_para(
        doc,
        "This interim report presents a computer-vision workflow for pneumonia screening using RSNA Stage-2 chest X-ray DICOM data. "
        "The work covers data overview, EDA, preprocessing, and CNN model building from scratch, aligned to the interim rubric."
    )
    add_para(
        doc,
        "The model is intended as a triage support aid, not an autonomous diagnosis system. "
        "Operationally, this implies a recall-sensitive threshold strategy and radiologist-in-the-loop validation."
    )

    add_heading(doc, "1. Data Overview", 1)
    add_heading(doc, "1.1 Methodology", 2)
    add_bullets(
        doc,
        [
            "Imported box-level labels from stage_2_train_labels.csv.",
            "Aggregated to patient-level using max(Target) per patientId.",
            "Matched labels with available DICOM files.",
            "Used patient-level splitting to prevent leakage.",
        ],
    )
    add_heading(doc, "1.2 Data Shape and Structure", 2)
    add_bullets(
        doc,
        [
            "Raw label rows (box-level): 30,228",
            "Patient-level records with DICOM files (executed set): 1,600",
            "Binary target: 0=no pneumonia, 1=pneumonia opacity present",
            "Train/Val/Test patients: 1,120 / 240 / 240",
        ],
    )
    add_heading(doc, "1.3 Business Implication", 2)
    add_para(
        doc,
        "Leakage-safe patient-level evaluation is essential in healthcare AI. "
        "Without it, model quality is overstated and unsuitable for clinical decision support."
    )
    add_figure(doc, "fig1_class_imbalance.png", "Figure 1. Class imbalance (patient-level).", width=5.5)

    add_heading(doc, "2. Exploratory Data Analysis (EDA)", 1)
    add_heading(doc, "2.1 Methodology", 2)
    add_bullets(
        doc,
        [
            "Plotted class-count distribution.",
            "Sampled and visualized random images from each class.",
            "Inspected intensity and texture variability in chest radiographs.",
        ],
    )
    add_heading(doc, "2.2 Observations", 2)
    add_bullets(
        doc,
        [
            "The dataset has visual heterogeneity due to acquisition differences.",
            "Class framing supports a triage-first binary screening use case.",
            "Class imbalance and heterogeneity require threshold-aware interpretation.",
        ],
    )
    add_heading(doc, "2.3 Business Implication", 2)
    add_para(
        doc,
        "Model governance should include calibration checks and periodic drift monitoring "
        "to maintain dependable triage behavior over time."
    )
    add_figure(doc, "fig2_random_raw.png", "Figure 2. Random radiograph samples by class.", width=6.4)

    add_heading(doc, "3. Data Preprocessing", 1)
    add_heading(doc, "3.1 Methodology", 2)
    add_bullets(
        doc,
        [
            "Loaded DICOM images with pydicom.",
            "Converted to grayscale (or averaged channels when needed).",
            "Resized images to 224x224.",
            "Applied min-max normalization to [0,1].",
            "Created PyTorch datasets/data loaders for train, validation, and test.",
        ],
    )
    add_heading(doc, "3.2 Business Implication", 2)
    add_para(
        doc,
        "Preprocessing standardization reduces non-clinical variance and improves repeatability across different scanner settings."
    )
    add_figure(doc, "fig3_before_after.png", "Figure 3. Preprocessing before/after comparison.", width=6.4)

    add_heading(doc, "4. Model Building (CNN from Scratch)", 1)
    add_heading(doc, "4.1 Methodology", 2)
    add_bullets(
        doc,
        [
            "CNN with Conv-BatchNorm-ReLU-MaxPool stacks.",
            "Dropout-regularized dense head for binary output.",
            "Loss: BCEWithLogitsLoss; optimizer: Adam.",
            "Validation-based early stopping.",
        ],
    )
    add_heading(doc, "4.2 Performance Summary", 2)
    add_bullets(
        doc,
        [
            "Accuracy: 0.7125",
            "ROC-AUC: 0.7603",
            "Class 0 precision/recall/F1: 0.7073 / 0.7250 / 0.7160",
            "Class 1 precision/recall/F1: 0.7179 / 0.7000 / 0.7089",
        ],
    )
    add_figure(doc, "fig_training_curves.png", "Figure 4-5. Training and validation learning curves.", width=6.4)
    add_figure(doc, "fig_confusion_matrix.png", "Figure 6. Confusion matrix on test split.", width=5.0)
    add_figure(doc, "fig_roc.png", "Figure 7. ROC curve on test split.", width=5.0)
    add_figure(doc, "fig_pr_curve.png", "Figure 8. Precision-Recall curve on test split.", width=5.0)
    add_threshold_table(doc)

    add_heading(doc, "5. Business Interpretation", 1)
    add_bullets(
        doc,
        [
            "Threshold 0.2 yields high recall (0.9750) with lower precision: suitable for aggressive screening.",
            "Threshold 0.6 improves precision (0.7865) but misses more true positives.",
            "Threshold 0.5 provides a balanced interim operating point for baseline reporting.",
        ],
    )
    add_para(
        doc,
        "In production triage, operating points should be selected by clinical risk tolerance and validated with domain experts."
    )

    add_heading(doc, "6. Interim Conclusion", 1)
    add_para(
        doc,
        "The interim milestone requirements are satisfied across data overview, EDA, preprocessing, and CNN model building. "
        "The next phase should extend this baseline with transfer learning, deployment interface, and actionable recommendations."
    )

    add_heading(doc, "Appendix", 1)
    add_para(doc, "A1. Executed notebook HTML: A. Narendrababu_S_PneumoniaDetection_InterimNotebook.html")
    add_para(doc, "A2. Notebook source: A. Narendrababu_S_PneumoniaDetection_Interim.ipynb")
    add_para(doc, "A3. Artifacts: outputs/figures, threshold table CSV, and model weights.")
    add_para(doc, "A4. Limitation note: current runtime uses CPU PyTorch under Python 3.14.")

    doc.save(str(OUT_DOCX))
    print(f"Wrote {OUT_DOCX}")


if __name__ == "__main__":
    main()

