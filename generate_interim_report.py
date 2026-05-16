from __future__ import annotations

from pathlib import Path

import pandas as pd
from fpdf import FPDF


ROOT = Path(__file__).resolve().parent
FIG = ROOT / "outputs"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

OUT = REPORTS / "A. Narendrababu_S_PneumoniaDetection_InterimReport.pdf"


class ReportPDF(FPDF):
    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 9)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")


pdf = ReportPDF(format="A4")
pdf.set_auto_page_break(auto=True, margin=15)
pdf.set_margins(15, 15, 15)


def add_title(title: str, subtitle: str) -> None:
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 8, title)
    pdf.ln(2)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 6, subtitle)


def add_h(heading: str) -> None:
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 13)
    pdf.multi_cell(0, 7, heading)
    pdf.set_font("Helvetica", "", 11)


def latin1_safe(s: str) -> str:
    # Replace common unicode punctuation with ASCII so core PDF fonts work.
    return (
        s.replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
        .replace("\u00a0", " ")
    )


def add_p(text: str) -> None:
    pdf.set_font("Helvetica", "", 11)
    # Defensive: avoid rare layout edge cases from invisible characters
    safe = latin1_safe(text).replace("\u00ad", "").replace("\u200b", "")
    # Use explicit width to avoid fpdf edge-case where w=0 leads to zero available space
    pdf.multi_cell(180, 5.5, safe)
    pdf.ln(1)


def add_fig(fig_path: Path, caption: str, w: float = 175) -> None:
    if not fig_path.exists():
        add_p(f"[Missing figure] {fig_path.name}")
        return
    pdf.ln(2)
    x = (210 - w) / 2
    pdf.image(str(fig_path), x=x, w=w)
    pdf.ln(1)
    pdf.set_font("Helvetica", "I", 10)
    pdf.multi_cell(180, 5, latin1_safe(caption))
    pdf.set_font("Helvetica", "", 11)


def add_table(df: pd.DataFrame, title: str) -> None:
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 11)
    pdf.multi_cell(0, 6, title)
    pdf.set_font("Helvetica", "", 9)
    col_w = 190 / len(df.columns)
    row_h = 6
    for c in df.columns:
        pdf.cell(col_w, row_h, str(c), border=1)
    pdf.ln(row_h)
    for _, r in df.iterrows():
        for c in df.columns:
            pdf.cell(col_w, row_h, str(r[c]), border=1)
        pdf.ln(row_h)
    pdf.set_font("Helvetica", "", 11)


def main() -> None:
    add_title(
        "Interim Project Report: Pneumonia Detection (CNN from scratch)",
        "Learner: A. Narendrababu S\n"
        "Project: PneumoniaDetection\n"
        "Primary task: binary classification (pneumonia vs no pneumonia) using RSNA Stage 2 chest X-ray DICOM images.",
    )

    add_h("Executive Summary")
    add_p(
        "This interim report builds an end-to-end baseline for automated pneumonia screening on chest radiographs. "
        "We focus on data understanding, exploratory analysis, preprocessing, and a CNN built from scratch. "
        "Business goal: support radiology triage by prioritizing high-recall detection of potential pneumonia cases."
    )

    add_h("1. Data Overview")
    add_p(
        "Methodology: Labels were aggregated to patient-level (max(Target) per patient) to avoid duplicate rows from bounding-box annotations. "
        "Data splits are performed at patient-level to prevent leakage (the same patient never appears in both train and test)."
    )
    add_p(
        "Business implication: Leakage-free evaluation is required for realistic performance estimates; it directly impacts the safety and reliability "
        "of any triage workflow built on top of the model."
    )
    add_fig(FIG / "fig1_class_imbalance.png", "Figure 1. Class imbalance (patient-level).", w=150)

    add_h("2. Exploratory Data Analysis (EDA)")
    add_p(
        "Methodology: Random images from each class were visualized along with their labels. Class imbalance was quantified to guide metric selection "
        "(ROC/PR curves) and threshold trade-off discussions."
    )
    add_p(
        "Key observations: (i) Imbalance implies accuracy can be misleading. (ii) Radiographs show variation in contrast and positioning, motivating "
        "normalization and robust validation. (iii) In screening, false negatives are costlier than false positives, so recall is prioritized."
    )
    add_fig(FIG / "fig2_random_raw.png", "Figure 2. Random samples per class (raw DICOM pixel arrays).", w=175)

    add_h("3. Data Preprocessing")
    add_p(
        "Methodology: DICOM images were converted to grayscale (if multi-channel, channels were averaged), resized to a fixed input size, and normalized "
        "to [0,1]. A patient-level stratified split (70/15/15) was used to create train/validation/test partitions."
    )
    add_p(
        "Business implication: Standardized preprocessing reduces spurious variation and improves reliability when images come from different acquisition settings."
    )
    add_fig(
        FIG / "fig3_before_after.png",
        "Figure 3. Example preprocessing (before vs after grayscale/resize/normalization).",
        w=175,
    )

    add_h("4. Model Building (CNN from scratch)")
    add_p(
        "Methodology: A compact CNN was implemented with convolution + batch normalization + max pooling blocks, and a dropout-regularized dense head. "
        "The model was trained using binary cross-entropy with logits and early stopping based on validation loss."
    )
    add_fig(FIG / "fig_training_curves.png", "Figure 4-5. Training dynamics (loss and validation accuracy).", w=175)

    add_h("5. Model Performance and Interpretation")
    add_p(
        "Methodology: Performance was evaluated on a held-out test set using confusion matrix, ROC-AUC, and precision-recall analysis. "
        "Because the data is imbalanced, the PR curve and threshold trade-offs provide a more decision-oriented view than accuracy alone."
    )
    add_fig(FIG / "fig_confusion_matrix.png", "Figure 6. Confusion matrix on the test split.", w=140)
    add_fig(FIG / "fig_roc.png", "Figure 7. ROC curve on the test split.", w=140)
    add_fig(FIG / "fig_pr_curve.png", "Figure 8. Precision–Recall curve on the test split.", w=140)

    thr_csv = FIG / "table_threshold_tradeoff.csv"
    if thr_csv.exists():
        df = pd.read_csv(thr_csv).round(4)
        add_table(df, "Table 1. Threshold trade-off summary (test).")

    add_h("Appendix")
    add_p(
        "A1. Code and full execution evidence: See executed HTML notebook: "
        "`A. Narendrababu_S_PneumoniaDetection_InterimNotebook.html`.\n"
        "A2. Saved artifacts: See `outputs/` for model weights, plots, and CSV tables."
    )

    pdf.output(str(OUT))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()

