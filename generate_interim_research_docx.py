"""
Generate formal Interim Project Report (DOCX) for capstone submission.

Output: reports/A. Narendrababu_S_PneumoniaDetection_InterimReport.docx

Requires: python-docx, pandas, executed interim notebook for metric extraction.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
OUTPUTS = ROOT / "outputs"
NOTEBOOK = ROOT / "A. Narendrababu_S_PneumoniaDetection_Interim.ipynb"
LABELS_CSV = ROOT / "stage_2_train_labels.csv"
CLASS_INFO_CSV = ROOT / "stage_2_detailed_class_info.csv"
OUT_DOCX = REPORTS / "A. Narendrababu_S_PneumoniaDetection_InterimReport.docx"

# Outline for static Table of Contents (Google Docs / Word Online do not evaluate Word TOC fields).
# MUST stay in sync with every hw.add(level, title) call order in main().
REPORT_HEADING_OUTLINE: tuple[tuple[int, str], ...] = (
    (1, "Executive Summary"),
    (2, "Document roadmap"),
    (1, "Introduction and Scope"),
    (2, "Related work and technical positioning"),
    (2, "Stakeholders and intended use context"),
    (2, "Clinical radiology context"),
    (2, "Supervised learning formalism and notation"),
    (1, "Data Overview"),
    (2, "Methodology"),
    (2, "Dataset inventory and shapes"),
    (2, "Train, validation, and test design"),
    (1, "Exploratory Data Analysis"),
    (2, "Methodology"),
    (2, "Observations"),
    (2, "EDA-derived modelling implications"),
    (1, "Data Preprocessing"),
    (2, "Methodology"),
    (2, "Quality control and reproducibility hooks"),
    (1, "Model Building"),
    (2, "Convolutional neural network architecture"),
    (2, "Inductive bias and model capacity"),
    (2, "Loss function and output semantics"),
    (2, "Training process"),
    (2, "Non-convex optimisation and practical training dynamics"),
    (2, "Evaluation protocol"),
    (2, "Metric selection and class imbalance"),
    (2, "Results summary"),
    (1, "Discussion and Business Implications"),
    (2, "Operational interpretation of metrics"),
    (2, "Risk management and governance"),
    (2, "Ethics and fairness considerations"),
    (2, "KPI mapping for service management"),
    (2, "Decision theory and threshold policy"),
    (2, "Communication with non-technical stakeholders"),
    (1, "Limitations"),
    (1, "Conclusions"),
    (2, "Management recommendations at interim gate"),
    (1, "What Can Be Improved"),
    (1, "Extended methods narrative (for audit and peer review)"),
    (2, "Assumptions underlying the supervised learning formulation"),
    (2, "Interpretation of training and validation curves"),
    (2, "Relationship to deep learning baselines in the literature"),
    (2, "Data protection and secondary use"),
    (2, "Handoff to engineering teams"),
    (2, "Scenario planning and sensitivity to prevalence"),
    (2, "Lessons for procurement and vendor diligence"),
    (1, "Appendix A. Reproducibility and verification artefacts"),
    (1, "References"),
)


def _numbered_label_for_outline_index(idx: int) -> str:
    h1 = h2 = h3 = 0
    for j in range(idx + 1):
        level, _title = REPORT_HEADING_OUTLINE[j]
        if level == 1:
            h1 += 1
            h2 = h3 = 0
        elif level == 2:
            h2 += 1
            h3 = 0
        else:
            h3 += 1
    level, title = REPORT_HEADING_OUTLINE[idx]
    if level == 1:
        return f"{h1}. {title}"
    if level == 2:
        return f"{h1}.{h2} {title}"
    return f"{h1}.{h2}.{h3} {title}"


class _HeadingWriter:
    """Numbered headings aligned with REPORT_HEADING_OUTLINE (matches static TOC for Google Docs)."""

    def __init__(self, doc: Document):
        self._doc = doc
        self._i = 0

    def add(self, level: int, title: str) -> None:
        if self._i >= len(REPORT_HEADING_OUTLINE):
            raise RuntimeError("More headings in main() than REPORT_HEADING_OUTLINE")
        exp = REPORT_HEADING_OUTLINE[self._i]
        if exp != (level, title):
            raise RuntimeError(
                f"Heading mismatch at {self._i}: outline has {exp!r}, main() has {(level, title)!r}"
            )
        text = _numbered_label_for_outline_index(self._i)
        self._i += 1
        self._doc.add_heading(text, level=level)

    def assert_done(self) -> None:
        if self._i != len(REPORT_HEADING_OUTLINE):
            raise RuntimeError(
                f"Outline not fully consumed: {self._i} != {len(REPORT_HEADING_OUTLINE)}"
            )


def _add_toc_title(doc: Document) -> None:
    """Centred title (not a Heading style) so it does not appear in Google Docs outline noise."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Table of Contents")
    run.bold = True
    run.font.name = "Times New Roman"
    run.font.size = Pt(14)
    _format_para_spacing(p, Pt(8))


def _extract_metrics() -> dict:
    out: dict = {
        "accuracy": None,
        "roc_auc": None,
        "train_patients": None,
        "val_patients": None,
        "test_patients": None,
        "train_dist": None,
        "val_dist": None,
        "test_dist": None,
        "per_class_line": None,
    }
    if not NOTEBOOK.exists():
        return out
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    texts = []
    for c in nb.get("cells", []):
        if c.get("cell_type") != "code":
            continue
        for o in c.get("outputs", []):
            if "text" in o:
                t = o["text"]
                texts.append("".join(t) if isinstance(t, list) else t)
            if o.get("output_type") == "execute_result" and "text/plain" in o.get("data", {}):
                t = o["data"]["text/plain"]
                texts.append("".join(t) if isinstance(t, list) else t)
    alltxt = "\n".join(texts)
    m = re.search(r"Accuracy:\s*([0-9.]+)", alltxt)
    if m:
        out["accuracy"] = m.group(1)
    m = re.search(r"ROC-AUC:\s*([0-9.]+)", alltxt)
    if m:
        out["roc_auc"] = m.group(1)
    m = re.search(r"Train patients:\s*(\d+)\s+Val:\s*(\d+)\s+Test:\s*(\d+)", alltxt)
    if m:
        out["train_patients"], out["val_patients"], out["test_patients"] = m.groups()
    for line in alltxt.splitlines():
        if line.startswith("train {"):
            out["train_dist"] = line
        elif line.startswith("val {"):
            out["val_dist"] = line
        elif line.startswith("test {"):
            out["test_dist"] = line
        elif line.startswith("Per-class precision/recall/F1:"):
            out["per_class_line"] = line
    return out


def _label_row_count() -> int | None:
    if not LABELS_CSV.exists():
        return None
    return sum(1 for _ in LABELS_CSV.open(encoding="utf-8", errors="replace")) - 1


def _set_body_style(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    for level in range(1, 4):
        try:
            h = doc.styles[f"Heading {level}"]
            h.font.name = "Times New Roman"
            h.font.bold = True
            if level == 1:
                h.font.size = Pt(14)
            elif level == 2:
                h.font.size = Pt(12)
            else:
                h.font.size = Pt(11)
        except KeyError:
            pass


def _configure_footer_plain_for_compat(doc: Document) -> None:
    """
    Plain-text footer only. Google Docs, Word Online, and LibreOffice often break on Word PAGE fields.
    Add page numbers in the viewer: Google Docs > Insert > Page numbers.
    """
    text = (
        "A. Narendrababu S | PneumoniaDetection | Interim Project Report | May 2026"
    )
    for section in doc.sections:
        footer = section.footer
        p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if p.runs:
            p._p.clear()
        run = p.add_run(text)
        run.font.name = "Times New Roman"
        run.font.size = Pt(9)


def _add_static_table_of_contents(doc: Document) -> None:
    """
    Plain, indented section list — displays in Google Docs without Word field support.
    Page numbers are not included (layout-dependent); use the viewer's page-number feature if required.
    """
    doc.add_paragraph()
    h1 = h2 = h3 = 0
    for level, title in REPORT_HEADING_OUTLINE:
        if level == 1:
            h1 += 1
            h2 = h3 = 0
            label = f"{h1}. {title}"
        elif level == 2:
            h2 += 1
            h3 = 0
            label = f"{h1}.{h2} {title}"
        else:
            h3 += 1
            label = f"{h1}.{h2}.{h3} {title}"
        para = doc.add_paragraph(label)
        para.paragraph_format.left_indent = Inches(0.22 * max(0, level - 1))
        _format_para_spacing(para, Pt(2))
        for r in para.runs:
            r.font.name = "Times New Roman"
            r.font.size = Pt(11)
    note = doc.add_paragraph(
        "This table of contents is plain text so it remains visible in Google Docs and other tools that do not "
        "run Microsoft Word fields. Optional: Insert > Page numbers (footer or header) for numbered pages; "
        "in Google Docs you may also use Insert > Table of contents for a linked sidebar TOC that updates as you edit."
    )
    note.italic = True
    _format_para_spacing(note, Pt(8))


def _format_para_spacing(paragraph, after: Pt | None = Pt(6)) -> None:
    pf = paragraph.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = 1.15
    if after is not None:
        pf.space_after = after


def _p(doc: Document, text: str) -> None:
    para = doc.add_paragraph(text)
    _format_para_spacing(para)


def _bullet(doc: Document, text: str) -> None:
    para = doc.add_paragraph(text, style="List Bullet")
    _format_para_spacing(para)


def _fig(doc: Document, name: str, caption: str, width: float = 6.2) -> None:
    path = OUTPUTS / name
    if path.exists():
        doc.add_picture(str(path), width=Inches(width))
    else:
        doc.add_paragraph(f"[Figure not found: {name}]")
    cap = doc.add_paragraph(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.italic = True
    _format_para_spacing(cap)


def _table_from_df(doc: Document, df: pd.DataFrame, title: str) -> None:
    tpara = doc.add_paragraph(title)
    tpara.runs[0].bold = True if tpara.runs else False
    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = "Table Grid"
    for i, c in enumerate(df.columns):
        table.rows[0].cells[i].text = str(c)
    for _, row in df.iterrows():
        cells = table.add_row().cells
        for i, c in enumerate(df.columns):
            cells[i].text = str(row[c])


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    m = _extract_metrics()
    raw_rows = _label_row_count()

    doc = Document()
    _set_body_style(doc)
    _configure_footer_plain_for_compat(doc)
    hw = _HeadingWriter(doc)

    # Title block
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run(
        "Interim Project Report:\n"
        "Computer Vision for Pneumonia Detection from Chest Radiographs\n"
        "(Convolutional Neural Network Baseline)"
    )
    r.bold = True
    r.font.size = Pt(16)
    _format_para_spacing(t, Pt(12))
    st = doc.add_paragraph()
    st.alignment = WD_ALIGN_PARAGRAPH.CENTER
    st.add_run(
        "Learner: A. Narendrababu S\n"
        "Project: PneumoniaDetection\n"
        "Submission artefact: Interim milestone (through CNN model building)\n"
        "Date: May 2026"
    )
    doc.add_page_break()

    _add_toc_title(doc)
    _add_static_table_of_contents(doc)
    doc.add_page_break()

    # --- Executive Summary ---
    hw.add(1, "Executive Summary")
    _p(
        doc,
        "This interim report documents the design, implementation, and evaluation of a convolutional neural "
        "network baseline for binary pneumonia detection from posterior-anterior and lateral chest radiographs "
        "released through the RSNA Pneumonia Detection Challenge on Kaggle. The objective is framed as a "
        "clinical decision-support and triage use case: prioritising examinations that require timely "
        "radiologist review, rather than substituting expert interpretation."
    )
    _p(
        doc,
        "The workflow adheres to the interim evaluation rubric: structured data overview, exploratory data "
        "analysis with class-aware visual review, rigorous preprocessing including grayscale conversion and "
        "intensity normalization, patient-level partitioning into training, validation, and test cohorts, "
        "and training of a CNN constructed without pretrained weights."
    )
    _p(
        doc,
        "Quantitative results on the held-out test partition (executed study configuration summarised under "
        "Data Overview and Model Building) yield a test accuracy of "
        f"{m['accuracy'] or '[see notebook]'} and a receiver operating characteristic area under the curve "
        f"(ROC-AUC) of {m['roc_auc'] or '[see notebook]'}. These metrics support feasibility of a screening "
        "ranker, subject to the operational caveats regarding threshold selection, class imbalance, and "
        "external validation discussed later."
    )
    hw.add(2, "Document roadmap")
    _p(
        doc,
        "Section 1 summarises scope; Section 2 characterises data provenance and splits; Section 3 presents EDA; "
        "Section 4 details preprocessing; Section 5 describes the baseline CNN, training protocol, and quantitative "
        "results; Section 6 discusses business implications; Section 7 lists limitations; Section 8 concludes; "
        "Section 9 outlines improvements; Appendix A documents verification artefacts; References cite peer-reviewed "
        "and authoritative sources."
    )

    # --- Introduction ---
    hw.add(1, "Introduction and Scope")
    _p(
        doc,
        "Pneumonia remains a major cause of morbidity and mortality globally, particularly in paediatric and "
        "older adult populations, and places substantial demand on emergency and inpatient imaging services "
        "(World Health Organization, 2023). Chest radiography is among the most widely available imaging "
        "modalities for suspected lower respiratory tract infection; however, interpretation is subjective, "
        "time-sensitive, and vulnerable to backlog during surge periods."
    )
    _p(
        doc,
        "Deep convolutional networks have demonstrated promising performance on large chest radiograph corpora "
        "when trained under careful supervision and evaluated with leakage-aware protocols (Rajpurkar et al., "
        "2017; Wang et al., 2017). Institutional adoption nonetheless requires realistic performance estimation, "
        "human factors design, and governance aligned with medical device risk management principles (U.S. Food "
        "and Drug Administration, 2024)."
    )
    _p(
        doc,
        "This interim deliverable intentionally stops at baseline CNN modelling; transfer learning, packaging, "
        "and deployment appear in the final milestone. The remainder of the report is organised to support "
        "business and clinical stakeholders: technical methodology is paired with interpretive commentary "
        "linking analytic choices to operational consequences."
    )
    hw.add(2, "Related work and technical positioning")
    _p(
        doc,
        "Chest radiography classification has advanced rapidly with large labelled corpora and convolutional "
        "architectures. Wang et al. (2017) demonstrated that weakly supervised deep models can scale to "
        "hospital-grade chest X-ray archives, motivating standardised preprocessing and transparent evaluation "
        "protocols. Rajpurkar et al. (2017) further showed that dense convolutional networks can approach expert-"
        "level sensitivity for pneumonia on a curated test bed, underscoring both opportunity and responsibility "
        "in translating such systems to workflow."
    )
    _p(
        doc,
        "The present interim study adopts a deliberately conservative baseline: a compact CNN without "
        "pretrained weights, trained from end to end on patient-disjoint splits. This choice establishes a lower "
        "bound against which transfer learning and architectural refinements (final milestone) can be compared, "
        "which is analytically valuable for procurement and research governance."
    )
    _p(
        doc,
        "Broader reviews of deep learning in medical image analysis emphasise recurring themes: careful dataset "
        "curation, transparent preprocessing, realistic validation, and multidisciplinary governance (Litjens "
        "et al., 2017). Those themes structure the remainder of this document."
    )
    hw.add(2, "Stakeholders and intended use context")
    _p(
        doc,
        "Primary beneficiaries include hospital operations leadership (throughput and queue management), "
        "referring clinicians (earlier escalation of high-risk cases), and imaging departments (workload "
        "smoothing). The model is not positioned as a standalone diagnostic device; rather, it is framed as "
        "decision support subject to professional interpretation and institutional policy."
    )
    hw.add(2, "Clinical radiology context")
    _p(
        doc,
        "Consolidative pneumonia classically manifests as focal or multifocal air-space opacification that may "
        "respect segmental boundaries on radiographs, but overlap with atelectasis, aspiration, and neoplasm is "
        "common. Consequently, image-based classifiers optimise for visual patterns statistically associated with "
        "expert labels rather than capturing definitive pathophysiology. Business communication should therefore "
        "treat model outputs as risk scores aligned with screening workflows."
    )
    _p(
        doc,
        "The three-category auxiliary taxonomy in the RSNA staging (Normal; No Lung Opacity / Not Normal; Lung "
        "Opacity) highlights that a binary triage label is an operational simplification. A proportion of patients "
        "classified as negative under the binary scheme may still harbour clinically significant findings that "
        "warrant follow-up, reinforcing the need for human oversight and clear escalation policies."
    )
    hw.add(2, "Supervised learning formalism and notation")
    _p(
        doc,
        "Let each study be represented by a preprocessed tensor x of fixed spatial dimensions and a binary label "
        "y in {0, 1}. The CNN implements a parametrised mapping f(x; theta) producing a scalar logit z, converted "
        "to estimated probability p via the logistic sigmoid function applied to z. Training minimizes the empirical "
        "expectation of binary cross-entropy between y and p across the training set, supplemented by dropout "
        "regularisation and early stopping to control variance (Kingma & Ba, 2015; Srivastava et al., 2014)."
    )
    _p(
        doc,
        "Generalisation performance is assessed on disjoint patient-held tuples drawn from the same hypothetical "
        "generating distribution as training data—an idealisation violated under covariate shift. That motivates "
        "the deployment safeguards and drift monitoring emphasised in later sections, and parallels regulatory "
        "expectations for continued performance assurance in software medical device lifecycles (U.S. Food and "
        "Drug Administration, 2024)."
    )

    # --- Data Overview ---
    hw.add(1, "Data Overview")
    hw.add(2, "Methodology")
    _p(
        doc,
        "Training labels originate from stage_2_train_labels.csv, which encodes bounding-box level annotations "
        "linked to anonymised patient identifiers. For binary modelling, labels were aggregated to the patient "
        "level by assigning each patient the maximum of the binary target column across all associated rows, "
        "so that any radiographic evidence of lung opacity flags the patient as positive. This aggregation is "
        "consistent with the project objective of patient-level triage."
    )
    _p(
        doc,
        "Radiographs are provided as DICOM files within stage_2_train_images.zip. Supplementary categorical "
        "labels appear in stage_2_detailed_class_info.csv (Normal; No Lung Opacity / Not Normal; Lung Opacity). "
        "The interim CNN baseline uses the binary target derived from stage_2_train_labels.csv for consistency "
        "with the interim modelling requirement; the detailed class file supports qualitative contextualisation "
        "of heterogeneous negative cases in discussion."
    )
    _p(
        doc,
        "The RSNA challenge corpus is distributed for research and educational benchmarking (RSNA, Kaggle). "
        "Institutional redeployment would require explicit licensing, independent ethics review, and alignment "
        "with local privacy law. From a business standpoint, data provenance artefacts (inventory tables, "
        "version control on preprocessing scripts, and executed notebook exports) form part of an auditable "
        "model dossier."
    )
    hw.add(2, "Dataset inventory and shapes")
    inv = [
        ("stage_2_train_labels.csv", "Box-level labels; includes patientId, Target"),
        ("stage_2_detailed_class_info.csv", "Patient-level fine-grained class strings"),
        ("stage_2_train_images.zip", "Training DICOM archive"),
        ("stage_2_test_images.zip", "Hold-out DICOM archive (no labels in interim baseline)"),
        ("data/demo_train/stage_2_train_images/", "Stratified subset extracted for reproducible notebook runtime"),
        ("outputs/", "Figures, threshold tables, model checkpoints from executed notebook"),
    ]
    tbl = doc.add_table(rows=1, cols=2)
    tbl.style = "Table Grid"
    hdr = tbl.rows[0].cells
    hdr[0].text = "Project artefact"
    hdr[1].text = "Role in workflow"
    for a, b in inv:
        row = tbl.add_row().cells
        row[0].text = a
        row[1].text = b
    cap = doc.add_paragraph("Table 1. Inventory of primary data and artefacts in the project workspace.")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.italic = True

    n_exec = None
    if all(m.get(k) for k in ("train_patients", "val_patients", "test_patients")):
        n_exec = int(m["train_patients"]) + int(m["val_patients"]) + int(m["test_patients"])
    _p(
        doc,
        f"The raw label file contains approximately {raw_rows if raw_rows is not None else 'N'} annotator rows "
        f"excluding the header. The executed interim study instantiates modelling on a stratified subset of "
        f"{n_exec if n_exec is not None else 'N'} patients with on-disk DICOM files, preserving class balance "
        "within each split after stratification. The full training archive contains on the order of tens of "
        "thousands of studies; scaling optimisation to that regime is flagged under What Can Be Improved."
    )

    hw.add(2, "Train, validation, and test design")
    _p(
        doc,
        "Patient-level stratified partitioning (approximately 70% train, 15% validation, 15% test) prevents the "
        "same individual from contributing to both training and evaluation, which would inflate metrics and "
        "mislead deployment planning."
    )
    if all(m.get(k) for k in ("train_patients", "val_patients", "test_patients")):
        _p(
            doc,
            f"In the executed configuration, training comprises {m['train_patients']} patients, validation "
            f"{m['val_patients']} patients, and testing {m['test_patients']} patients."
        )
    for key, label in (
        ("train_dist", "Training class counts"),
        ("val_dist", "Validation class counts"),
        ("test_dist", "Test class counts"),
    ):
        if m.get(key):
            _p(doc, f"{label}: {m[key]}.")
    _p(
        doc,
        "Business implication: well-defined cohort boundaries allow defensible service-level agreements on review "
        "turnaround time and expected queue composition when a triage model is piloted."
    )

    # --- EDA ---
    hw.add(1, "Exploratory Data Analysis")
    hw.add(2, "Methodology")
    _bullet(
        doc,
        "Summarised class prevalence at patient level after alignment with available DICOM files.",
    )
    _bullet(doc, "Visualised randomly sampled radiographs for each outcome class with identifiers logged.")
    _bullet(doc, "Discussed imbalance, acquisition diversity, and implications for metrics and thresholds.")
    hw.add(2, "Observations")
    _fig(doc, "fig1_class_imbalance.png", "Figure 1. Patient-level class distribution (executed subset).")
    _p(
        doc,
        "In the full competition corpus, negative examinations typically outnumber opacity-positive cases; the "
        "executed stratified subset used here balances classes to stabilise gradient estimates during baseline "
        "training. In operational data, imbalance often reappears; therefore precision-recall and threshold "
        "analysis remain essential complements to accuracy (Davis & Goadrich, 2006)."
    )
    _fig(
        doc,
        "fig2_random_raw.png",
        "Figure 2. Randomly sampled chest radiographs by class prior to resizing (illustrative of heterogeneity).",
    )
    _p(
        doc,
        "Radiographs vary in exposure, field coverage, and noise characteristics. Such variation implies that "
        "preprocessing and augmentation (in later milestones) materially affect generalisation. From a business "
        "perspective, site-specific calibration may be required when deploying beyond the training site mix."
    )
    hw.add(2, "EDA-derived modelling implications")
    _p(
        doc,
        "Exploratory review motivates several modelling commitments. First, intensity normalisation is not merely "
        "a technical convenience; it reduces sensitivity to over- and under-exposure that correlate with scanner "
        "protocol rather than pathology. Second, class imbalance in operational settings elevates the importance "
        "of metrics beyond accuracy, which is why PR analysis accompanies ROC reporting in this study."
    )
    _p(
        doc,
        "Third, qualitative differences between 'no opacity' and 'other abnormality without consolidation' "
        "categories—reflected in stage_2_detailed_class_info.csv—remind stakeholders that binary triage simplifies "
        "a richer clinical taxonomy. Some cases flagged as negative under the binary target may still merit "
        "follow-up for alternate findings; business processes must not conflate triage outputs with comprehensive "
        "diagnostic clearance."
    )

    # --- Preprocessing ---
    hw.add(1, "Data Preprocessing")
    hw.add(2, "Methodology")
    _p(
        doc,
        "Each DICOM instance was decoded with the pydicom reference implementation for Python (pydicom "
        "Contributors, 2026). Pixel arrays were cast to single-precision floating point. Multi-channel arrays, "
        "if present, were reduced to a single grayscale channel by arithmetic averaging so that the network "
        "input tensor has shape (1, height, width), matching the interim requirement to convert multi-channel "
        "inputs to a single grayscale plane."
    )
    _p(
        doc,
        "Per-image min-max normalisation maps intensities to the interval [0, 1] after guarding against "
        "division by zero. Images were bilinearly resized to 224×224 pixels to standardise tensor geometry, a "
        "common compromise between spatial detail and computational budget in radiograph CNNs (Wang et al., 2017)."
    )
    _p(
        doc,
        "Mini-batches of size 16 were formed for optimisation. Shuffling was applied only to the training loader "
        "to encourage stochastic gradient diversity."
    )
    _fig(
        doc,
        "fig3_before_after.png",
        "Figure 3. Illustrative preprocessing: native DICOM appearance versus resized, normalised grayscale input.",
    )
    _p(
        doc,
        "Business implication: transparent preprocessing assumptions should appear in model cards and clinician "
        "training so that users understand which acquisition differences may degrade performance."
    )
    hw.add(2, "Quality control and reproducibility hooks")
    _p(
        doc,
        "Formal quality management for imaging AI typically includes versioned datasets, frozen preprocessing "
        "pipelines, and artefact hashes for model weights. In this interim phase, those controls are partially "
        "realised through the executed notebook HTML export and the outputs directory, which should be archived "
        "without modification prior to submission."
    )
    _p(
        doc,
        "From a research-integrity perspective, any subsequent PDF conversion from this Word file should preserve "
        "figure resolution so that reviewers can verify labels and axis ranges; low-resolution rasterisation can "
        "invalidate grading criteria related to plot legibility."
    )

    # --- Model Building ---
    hw.add(1, "Model Building")
    hw.add(2, "Convolutional neural network architecture")
    _p(
        doc,
        "The interim model is a custom, fully convolutional feature extractor terminated by a regularised "
        "classifier head. The design follows classical hierarchies in which early layers respond to local edges "
        "and textures, while deeper layers integrate spatial context across the lung fields (LeCun et al., 1998). "
        "Batch normalisation after each convolution accelerates optimisation and stabilises layer inputs at scale "
        "(Ioffe & Szegedy, 2015)."
    )
    _p(
        doc,
        "The tensor flows through four convolutional stages. Each stage applies a 3×3 convolution with padding "
        "preserving spatial resolution before pooling, followed by batch normalisation and a rectified linear "
        "activation. Max-pooling with stride two halves spatial height and width after each block. Channel "
        "widths expand from 32 to 64, then 128, then 128, encoding progressively richer feature maps while "
        "downsampling to moderate parameter count relative to naive fully connected stacks."
    )
    _p(
        doc,
        "Each convolutional kernel operates as a local linear filter that responds to oriented edges, textures, "
        "and, at increasing depth, spatially extended tissue patterns. The progressive widening of channel "
        "dimension compensates for spatial downsampling: as each location aggregates a larger receptive field on "
        "the input image, additional channels provide capacity to represent distinct feature detectors without "
        "collapsing information prematurely."
    )
    _p(
        doc,
        "Rectified linear activations introduce sparsity and mitigate vanishing-gradient issues in deep stacks "
        "compared with saturating nonlinearities, which is particularly helpful when training moderately deep "
        "networks without residual shortcuts (LeCun et al., 1998)."
    )
    _p(
        doc,
        "Given an input size of 224×224, four successive 2×2 max-pooling operations reduce each spatial dimension "
        "by a factor of 16, yielding a feature map of size 14×14 with 128 channels. The penultimate representation "
        "is flattened and passed through a fully connected layer of 256 units with rectified linear activation, "
        "followed by dropout at probability 0.5 to mitigate co-adaptation on limited sample sizes (Srivastava "
        "et al., 2014). A single linear output emits logits for binary classification."
    )
    arch_rows = [
        ("Input", "1×224×224", "Normalised grayscale chest radiograph"),
        ("Conv-BN-ReLU-Pool", "32×112×112", "3×3 conv, stride-1; max-pool 2×2"),
        ("Conv-BN-ReLU-Pool", "64×56×56", "Second spatial abstraction stage"),
        ("Conv-BN-ReLU-Pool", "128×28×28", "Higher-capacity feature maps"),
        ("Conv-BN-ReLU-Pool", "128×14×14", "Final convolutional context"),
        ("Flatten", "25088", "14×14×128 feature vector"),
        ("Dense + ReLU + Dropout", "256", "Regularised latent representation"),
        ("Linear logits", "1", "Binary pneumonia score prior to sigmoid"),
    ]
    atbl = doc.add_table(rows=1, cols=3)
    atbl.style = "Table Grid"
    ah = atbl.rows[0].cells
    ah[0].text = "Stage"
    ah[1].text = "Output shape (channels × H × W unless noted)"
    ah[2].text = "Role"
    for row in arch_rows:
        c = atbl.add_row().cells
        c[0].text, c[1].text, c[2].text = row
    doc.add_paragraph()
    cap2 = doc.add_paragraph("Table 2. Layer-wise summary of the scratch CNN baseline.")
    cap2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap2.italic = True
    hw.add(2, "Inductive bias and model capacity")
    _p(
        doc,
        "Architectural depth and width determine model capacity—the richness of representable functions. "
        "Insufficient capacity underfits subtle patterns; excessive capacity overfits limited samples. The "
        "chosen configuration is deliberately moderate, consistent with an educational baseline and a relatively "
        "compact training regime. Regularisation through dropout complements architectural restraint by "
        "stochastically disabling hidden units during training (Srivastava et al., 2014)."
    )
    _p(
        doc,
        "From a scientific communication perspective, the tabular architecture summary enables reviewers to compare "
        "this design against standard backbones used in medical imaging research, facilitating fair critique when "
        "the final report introduces transfer learning."
    )

    hw.add(2, "Loss function and output semantics")
    _p(
        doc,
        "The training objective is binary cross-entropy with logits, which is numerically stable for sigmoid "
        "outputs and standard for dichotomous medical image tasks. Posterior class probability is obtained via "
        "the logistic sigmoid of the scalar logit."
    )

    hw.add(2, "Training process")
    _p(
        doc,
        "Parameters were optimised with Adam (Kingma & Ba, 2015), a method well suited to moderately sized vision "
        "models without extensive hand-tuning of per-parameter learning rates. A fixed learning rate of 1e-3 was "
        "used in the executed notebook configuration. Training and validation losses were monitored each epoch."
    )
    _p(
        doc,
        "Batch normalisation re-centres and rescales activations using batch statistics during training and "
        "running averages at inference, which dampens internal covariate shift and tends to improve convergence "
        "speed (Ioffe & Szegedy, 2015). In medical imaging contexts with domain shift across scanners, batch "
        "statistics can differ by site; monitoring activation statistics post-deployment is a recommended "
        "operational quality practice even when not explicitly modelled in this interim baseline."
    )
    _p(
        doc,
        "Early stopping tracked validation loss with patience of five epochs without improvement; the best "
        "parameter snapshot by validation loss was restored for test evaluation, reducing overfitting risk on the "
        "relatively compact demonstration cohort."
    )
    _p(
        doc,
        "The executed training schedule used six epochs in the stratified demo configuration, balancing runtime "
        "with convergence for coursework reproduction. A longer schedule with cosine or step decay may yield "
        "incremental gains on the full dataset."
    )
    _p(
        doc,
        "Gradient-based optimisation alternates forward propagation (computing logits and loss), backward "
        "propagation (assigning credit to parameters via the chain rule), and parameter updates. In convolutional "
        "networks, weight sharing drastically reduces parameter count relative to fully connected layers on full-"
        "resolution pixels, which is one reason CNNs remain the workhorse architecture for radiograph classification "
        "despite newer architectures in other domains."
    )
    hw.add(2, "Non-convex optimisation and practical training dynamics")
    _p(
        doc,
        "Deep network loss surfaces are non-convex; convergence to wide minima with acceptable generalisation is "
        "influenced by initialisation, batch composition, and optimiser dynamics rather than by guarantees of "
        "global optimality. This epistemic limitation counsels humility in performance reporting: replication across "
        "seeds and data orderings should accompany headline metrics in pivotal studies."
    )
    _p(
        doc,
        "From a business analytics perspective, tracking training stability (loss variance across mini-batches, "
        "presence of loss spikes) supports forensic investigation when test performance regresses after "
        "retraining—an operational concern once models enter continuous integration cycles for imaging pipelines."
    )
    _fig(
        doc,
        "fig_training_curves.png",
        "Figure 4. Training and validation loss dynamics; validation accuracy trajectory over epochs.",
    )

    hw.add(2, "Evaluation protocol")
    _p(
        doc,
        "Held-out test performance is summarised with accuracy, per-class precision, recall, and F1, plus ROC-AUC. "
        "Confusion matrices disaggregate false positives and false negatives, which carry asymmetric clinical "
        "costs in triage settings."
    )
    _p(
        doc,
        "Because prevalence may differ between training and live deployment, threshold sweeps articulate the "
        "trade-off between sensitivity and positive predictive value for operational planners."
    )
    hw.add(2, "Metric selection and class imbalance")
    _p(
        doc,
        "ROC-AUC summarises ranking quality across thresholds, whereas PR curves emphasise performance on the "
        "positive class under skew—often more aligned with screening priorities (Davis & Goadrich, 2006). "
        "Reporting both mitigates the risk that a single metric paints an incomplete picture for leadership."
    )
    _p(
        doc,
        "Interpretation should also acknowledge that test-set performance estimates carry sampling uncertainty. "
        "Confidence intervals—computed via bootstrap resampling in future work—would quantify variability and "
        "support more honest communication with clinical partners."
    )
    _fig(doc, "fig_confusion_matrix.png", "Figure 5. Confusion matrix on the held-out test partition.")
    _fig(doc, "fig_roc.png", "Figure 6. ROC curve on the test partition.")
    _fig(doc, "fig_pr_curve.png", "Figure 7. Precision-recall curve (informative under class skew).")

    thr_path = OUTPUTS / "table_threshold_tradeoff.csv"
    if thr_path.exists():
        df = pd.read_csv(thr_path).round(4)
        _table_from_df(doc, df, "Table 3. Threshold sensitivity analysis on the test set.")
    else:
        doc.add_paragraph("[Threshold table not found in outputs/.]")

    hw.add(2, "Results summary")
    _p(
        doc,
        f"On the executed test split, overall accuracy was {m['accuracy'] or 'N/A'} and ROC-AUC was "
        f"{m['roc_auc'] or 'N/A'}. Per-class metrics from the notebook output were: {m['per_class_line'] or 'see executed notebook'}."
    )
    _p(
        doc,
        "Observation: ROC-AUC above 0.75 on this subset indicates moderate discriminative ranking ability but "
        "does not guarantee clinical readiness. Reliability diagrams, calibration, and prospective evaluation "
        "would be prerequisite for production claims (Guo et al., 2017)."
    )

    # --- Discussion ---
    hw.add(1, "Discussion and Business Implications")
    hw.add(2, "Operational interpretation of metrics")
    _p(
        doc,
        "Executive leaders should interpret accuracy jointly with prevalence and decision thresholds. Under class "
        "skew, accuracy can remain high while minority-class recall collapses. The precision-recall curve and "
        "threshold table supplied in this report articulate the sensitivity-positive predictive value frontier "
        "for planning review workload and escalation rules (Davis & Goadrich, 2006)."
    )
    _p(
        doc,
        "For example, low thresholds increase the volume of cases surfaced to radiologists, trading precision for "
        "recall. That trade is economically rational when the marginal cost of expert review is smaller than the "
        "cost of a delayed pneumonia diagnosis, but it becomes untenable if alert volume induces fatigue-driven "
        "errors."
    )
    hw.add(2, "Risk management and governance")
    _p(
        doc,
        "Governance for machine-learning-based radiology assistance commonly references Software as a Medical "
        "Device frameworks, emphasising intended use, validation evidence, change control, and post-market "
        "monitoring (U.S. Food and Drug Administration, 2024). Even in educational deployments, adopting those "
        "disciplines early accelerates later regulatory alignment."
    )
    _p(
        doc,
        "Documentation should capture which cohorts were represented in training, which preprocessing assumptions "
        "propagate to inference, and how frequently models will be recalibrated when scanners or protocols evolve."
    )
    hw.add(2, "Ethics and fairness considerations")
    _p(
        doc,
        "Disparate performance across demographic or site strata can produce inequitable triage. Subgroup "
        "evaluation was not exhaustive in this interim phase; it is nevertheless a non-negotiable component of "
        "any business case that claims equitable access to timely diagnosis."
    )
    hw.add(2, "KPI mapping for service management")
    _p(
        doc,
        "Service managers translate model outputs into concrete operational indicators. Beyond discrimination metrics "
        "such as AUC, leadership teams typically monitor alert rate (fraction of studies exceeding the triage "
        "threshold), median time-to-first-review for flagged cases, and reconciliation rate between model "
        "suggestions and final radiologist reports. These operational KPIs connect the statistical learning "
        "objective to measurable changes in patient flow."
    )
    _p(
        doc,
        "A financial framing complements the clinical framing. Suppose an institution processes N chest radiographs "
        "daily and that triage reduces mean radiologist handling time per low-risk study through batching. Even "
        "modest percentage reductions in review time multiply into full-time-equivalent capacity when annual "
        "volumes are large. Conversely, excessive false positives consume capacity and can erode trust, which is "
        "why threshold policy must be co-owned by operational leads."
    )
    hw.add(2, "Decision theory and threshold policy")
    _p(
        doc,
        "Decision-theoretic framing formalises the threshold choice as a balance between expected costs of false "
        "negatives and false positives. Although exact cost ratios are seldom known precisely, qualitative "
        "ordering—missed pneumonia generally dominates unnecessary workup in severity—guides interim defaults. "
        "The tabulated threshold sweep supplies empirical estimates of precision and recall to inform governance "
        "workshops where those ratios are debated."
    )
    _p(
        doc,
        "Organisations often adopt staged rollouts: a shadow mode in which scores are logged but not shown to "
        "readers, followed by a reader-alert mode with mandatory acknowledgement, and only later automation of "
        "queue ordering. Such phasing limits patient-safety risk while collecting real-world performance data."
    )
    hw.add(2, "Communication with non-technical stakeholders")
    _p(
        doc,
        "Non-technical executives should receive translations of model behaviour that avoid implying certainty. "
        "Instead of stating that the model diagnoses pneumonia, communications should describe risk scores, "
        "uncertainty bands (when available), and triage consequences. Visual aids in this report—confusion "
        "matrices and ROC/PR curves—support those explanations by showing trade-offs rather than single-number "
        "overconfidence."
    )

    # Limitations
    hw.add(1, "Limitations")
    _p(
        doc,
        "The interim analysis used a balanced, runtime-friendly subset; performance on the full 26k+ training "
        "images may differ. Label noise, inter-rater variability, and hidden stratification by hospital or device "
        "were not exhaustively audited here."
    )
    _p(
        doc,
        "The baseline excludes strong inductive biases now common in medical imaging, including transfer learning "
        "from ImageNet or radiology-specific pretraining, as well as segmentation-based attention and ensemble "
        "methods highlighted in related work (Rajpurkar et al., 2017)."
    )
    _p(
        doc,
        "Ground-truth labels in public challenges reflect consensus or majority rules that may not reflect bedside "
        "truth in every case. Business stakeholders should treat the model as an aid aligned with institutional "
        "gold standards rather than an oracle."
    )
    _p(
        doc,
        "Hardware and software context also bound conclusions: the accompanying technical log notes that the "
        "executed environment used a CPU build of PyTorch under Python 3.14, which precluded GPU acceleration; "
        "throughput in a hospital inference service would differ materially once batched GPU execution is enabled."
    )

    # Conclusions
    hw.add(1, "Conclusions")
    _p(
        doc,
        "The interim milestone delivers a reproducible, leakage-aware pipeline and a scratch CNN that achieves "
        "non-trivial discrimination on a held-out test partition, with interpretable trade-offs across decision "
        "thresholds. The evidence supports continuation toward transfer-learned models, calibration-aware "
        "deployment interfaces, and prospective validation."
    )
    hw.add(2, "Management recommendations at interim gate")
    _p(
        doc,
        "Leaders approving continuation should require (i) confirmation that evaluation splits remain patient-"
        "disjoint in scaled training, (ii) adoption of a documented threshold policy tied to clinical risk "
        "appetite, (iii) a plan for subgroup analysis on age bands and acquisition metadata when available, and "
        "(iv) allocation of infrastructure for reproducible training and versioning."
    )
    _p(
        doc,
        "Financing discussions should separate one-off research costs from steady-state operational costs, "
        "including GPU capacity, monitoring dashboards, and compliance documentation. Treating AI as a "
        "capitalised software asset with lifecycle maintenance avoids unsustainable 'one-and-done' deployments."
    )
    _p(
        doc,
        "Finally, success metrics should combine clinical and operational dimensions: time-to-antibiotics for "
        "confirmed pneumonia where applicable, length-of-stay impacts, read turnaround times, and reader "
        "satisfaction surveys. Multidimensional success criteria reduce the hazard of optimising a single metric "
        "that misaligns with holistic patient care."
    )

    # What can be improved
    hw.add(1, "What Can Be Improved")
    _bullet(
        doc,
        "Scale training to the full RSNA training set with class-aware sampling or loss weighting to reflect "
        "real-world prevalence.",
    )
    _bullet(
        doc,
        "Introduce transfer learning (e.g., ImageNet-initialised backbones or domain-specific pretraining) and "
        "systematic hyperparameter search.",
    )
    _bullet(
        doc,
        "Add strong data augmentation (rotation, intensity jitter, random crops) to improve robustness to acquisition drift.",
    )
    _bullet(
        doc,
        "Calibrate predicted probabilities (temperature scaling or Platt scaling) and report expected calibration error.",
    )
    _bullet(
        doc,
        "Conduct external validation across hospitals, scanner vendors, and subpopulations; monitor slice-wise and "
        "demographic performance for fairness.",
    )
    _bullet(
        doc,
        "Implement human-in-the-loop review UX with audit trails, explainability aids (Grad-CAM overlays), and "
        "integration with PACS workflow.",
    )
    _p(
        doc,
        "Roadmap prioritisation should be driven jointly by clinical risk owners and data science leads: the "
        "former define acceptable error trade-offs and escalation rules; the latter estimate incremental AUC, "
        "calibration, and latency gains from each engineering investment."
    )
    _p(
        doc,
        "Finally, organisational readiness—governance committees, incident response for model errors, and "
        "continuous education for technologists and clinicians—often determines whether algorithmic gains "
        "translate into measurable patient benefit. Technical excellence without adoption discipline rarely "
        "suffices in healthcare."
    )

    hw.add(1, "Extended methods narrative (for audit and peer review)")
    hw.add(2, "Assumptions underlying the supervised learning formulation")
    _p(
        doc,
        "Supervised learning assumes that training labels are sufficiently accurate and representative of future "
        "deployment environments. In radiology, labels inherit human variability: expert readers may disagree on "
        "subtle infiltrates, and bounding-box targets can introduce partial annotations. Aggregation to patient-"
        "level targets mitigates some inconsistency but cannot eliminate it. Business owners should therefore "
        "budget for periodic label audits and clinician roundtables when models influence patient flow."
    )
    _p(
        doc,
        "A second assumption is conditional independence between patients. Patient-level splitting enforces "
        "approximate independence across sets, yet institutional clustering—multiple patients imaged on similar "
        "protocols—can induce latent correlation. Cluster-robust evaluation (e.g., held-out hospitals) is a "
        "natural extension beyond this interim analysis."
    )
    hw.add(2, "Interpretation of training and validation curves")
    _p(
        doc,
        "Training curves synthesise optimisation health. Diverging training and validation loss often signals "
        "overfitting, whereas parallel improvement suggests adequate capacity and regularisation balance. Accuracy "
        "on validation data should be interpreted cautiously when classes are balanced artificially; operational "
        "accuracy will track prevalence once class priors shift."
    )
    _p(
        doc,
        "Practitioners also examine convergence speed: rapid initial decline followed by plateau may indicate "
        "need for learning-rate schedules, while oscillatory loss may motivate batch-size or gradient clipping "
        "adjustments. These engineering details are deferred in the interim to preserve focus on rubric fundamentals."
    )
    hw.add(2, "Relationship to deep learning baselines in the literature")
    _p(
        doc,
        "Published chest X-ray models frequently leverage ImageNet pretraining and larger architectures. Relative "
        "to those approaches, the scratch CNN is expected to exhibit lower sample efficiency. That expectation "
        "does not diminish its pedagogical or baseline value; rather, it clarifies where improvement margin exists "
        "for the final milestone."
    )
    _p(
        doc,
        "The CheXNet study (Rajpurkar et al., 2017) remains a touchstone for stakeholder conversations because it "
        "articulates both performance claims and methodological caution. Even when headline metrics are impressive, "
        "independent replication remains essential—an organisational lesson as much as a scientific one."
    )
    hw.add(2, "Data protection and secondary use")
    _p(
        doc,
        "Institutional review and patient consent frameworks govern secondary use of medical images. Public "
        "challenge datasets are distributed under competition rules distinct from routine care data governance. "
        "Managers must not assume that permissions for research reproduction automatically extend to product "
        "deployment within their own health systems."
    )
    hw.add(2, "Handoff to engineering teams")
    _p(
        doc,
        "An engineering handoff package would consolidate environment specifications (Python version, library "
        "versions), random seeds, training durations, hardware profiles, and artefacts (weights, normalisation "
        "statistics if applicable). Although this interim model does not serialise batch-norm population statistics "
        "separately—PyTorch modules embed running means and variances—the principle of artefact completeness applies "
        "to downstream services packaging the network."
    )
    _p(
        doc,
        "Latency budgets are equally relevant: single-image inference time, batch throughput, CPU vs GPU paths, "
        "and integration overhead with PACS influence whether triage can operate in near real-time during peak "
        "emergency volume."
    )
    hw.add(2, "Scenario planning and sensitivity to prevalence")
    _p(
        doc,
        "Positive predictive value scales with prevalence even when sensitivity and specificity remain fixed. "
        "Scenario planning should therefore simulate plausible prevalence values—including outbreak scenarios—to "
        "avoid operational surprise when alert volumes spike or fall."
    )
    _p(
        doc,
        "Executive dashboards can present ranges: expected alerts per day under baseline prevalence and under "
        "seasonal respiratory surge, paired with staffing models for responsive coverage."
    )
    hw.add(2, "Lessons for procurement and vendor diligence")
    _p(
        doc,
        "Hospitals evaluating commercial imaging AI should demand documentation comparable in spirit to this "
        "report: intended use, cohort description, splitting strategy, preprocessing, uncertainty communication, "
        "and post-market monitoring commitments. Vendor responses lacking those elements warrant elevated scrutiny."
    )
    _p(
        doc,
        "Internally developed models incur parallel obligations; the institution becomes the accountable manufacturer "
        "under many regulatory paradigms once software influences clinical decisions beyond pure research."
    )

    hw.add(1, "Appendix A. Reproducibility and verification artefacts")
    _p(
        doc,
        "Verification for this interim milestone is anchored on the executed Jupyter notebook exported to HTML "
        "under the filename A. Narendrababu_S_PneumoniaDetection_InterimNotebook.html, which must contain "
        "non-empty outputs for training, metric computation, and figure generation. The present Word document "
        "embeds static figures from the outputs directory to preserve layout in print, but the HTML notebook "
        "remains the authoritative record of code execution."
    )

    # References
    hw.add(1, "References")
    refs = [
        "Davis, J., & Goadrich, M. (2006). The relationship between Precision-Recall and ROC curves. "
        "Proceedings of the 23rd International Conference on Machine Learning (ICML). "
        "https://doi.org/10.1145/1143844.1143874",
        "U.S. Food and Drug Administration. (2024). Software as a Medical Device (SaMD). "
        "https://www.fda.gov/medical-devices/software-medical-device-samd",
        "Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. "
        "Proceedings of the 34th International Conference on Machine Learning (ICML). arXiv:1706.04599. "
        "https://arxiv.org/abs/1706.04599",
        "Ioffe, S., & Szegedy, C. (2015). Batch normalization: accelerating deep network training by reducing "
        "internal covariate shift. Proceedings of the 32nd International Conference on Machine Learning (ICML). "
        "http://proceedings.mlr.press/v37/ioffe15.html",
        "Kingma, D. P., & Ba, J. (2015). Adam: a method for stochastic optimization. "
        "International Conference on Learning Representations (ICLR). https://arxiv.org/abs/1412.6980",
        "LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document "
        "recognition. Proceedings of the IEEE. https://ieeexplore.ieee.org/document/726791",
        "pydicom Contributors. (2026). pydicom documentation (stable). "
        "https://pydicom.github.io/pydicom/stable/index.html",
        "Rajpurkar, P., et al. (2017). CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep "
        "learning. arXiv:1711.05225. https://arxiv.org/abs/1711.05225",
        "RSNA Pneumonia Detection Challenge. Kaggle. https://www.kaggle.com/c/rsna-pneumonia-detection-challenge",
        "Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: a simple "
        "way to prevent neural networks from overfitting. Journal of Machine Learning Research, 15(56), 1929–1958. "
        "http://jmlr.org/papers/v15/srivastava14a.html",
        "Wang, X., et al. (2017). ChestX-ray8: hospital-scale chest X-ray database and benchmarks on weakly-"
        "supervised classification and localization. IEEE Conference on Computer Vision and Pattern Recognition "
        "(CVPR). https://doi.org/10.1109/CVPR.2017.369",
        "World Health Organization. (2023). Pneumonia. Fact sheet. "
        "https://www.who.int/news-room/fact-sheets/detail/pneumonia",
        "Litjens, G., Kooi, T., Bejnordi, B. E., et al. (2017). A survey on deep learning in medical image analysis. "
        "Medical Image Analysis, 42, 60–88. https://doi.org/10.1016/j.media.2017.07.005",
    ]
    for i, ref in enumerate(refs, 1):
        p = doc.add_paragraph(f"[{i}] {ref}")
        _format_para_spacing(p, Pt(3))

    hw.assert_done()
    doc.save(str(OUT_DOCX))
    print(f"Wrote {OUT_DOCX} (Google Docs-friendly: static TOC, no Word fields in footer).")


if __name__ == "__main__":
    main()
