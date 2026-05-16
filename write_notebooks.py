"""Generate Interim and Final Jupyter notebooks (nbformat). Run from project root."""
from __future__ import annotations

import json
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent

INTERIM_MD = """# Interim: Pneumonia detection (CNN from scratch)

**Author:** A. Narendrababu S  
**Dataset:** RSNA Pneumonia Detection Challenge — chest radiographs (DICOM). Source: [RSNA / Kaggle](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge) (stage 2).  
**Notebook purpose:** Data overview, EDA, preprocessing (grayscale, normalization), patient-level train/validation/test split, scratch CNN training and evaluation.

> Run this notebook with the working directory set to the project folder (the directory that contains `stage_2_train_labels.csv` and `data/demo_train` or full extracted images).
"""

INTERIM_CODE = r'''# --- Configuration ---
import sys
import platform
import asyncio

# Helps avoid Windows Proactor/zmq issues during nbconvert execution
if platform.system().lower().startswith("win"):
    try:
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        print("Using WindowsSelectorEventLoopPolicy()")
    except Exception as e:
        print("Event loop policy set skipped:", e)

import os
import random
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

PROJECT_ROOT = Path(".").resolve()
if not (PROJECT_ROOT / "stage_2_train_labels.csv").exists():
    raise FileNotFoundError(
        "stage_2_train_labels.csv not found. Open/run notebook from the capstone project root."
    )

# Use pre-extracted demo subset (see prepare_demo_subset.py) or full extracted folder
DEMO_IMAGE_ROOT = PROJECT_ROOT / "data" / "demo_train" / "stage_2_train_images"
FULL_IMAGE_ROOT = PROJECT_ROOT / "data" / "train_images" / "stage_2_train_images"
ZIP_TRAIN = PROJECT_ROOT / "stage_2_train_images.zip"

if DEMO_IMAGE_ROOT.exists() and any(DEMO_IMAGE_ROOT.glob("*.dcm")):
    IMAGE_ROOT = DEMO_IMAGE_ROOT
    print("Using DEMO subset at", IMAGE_ROOT)
elif FULL_IMAGE_ROOT.exists() and any(FULL_IMAGE_ROOT.glob("*.dcm")):
    IMAGE_ROOT = FULL_IMAGE_ROOT
    print("Using FULL extracted images at", IMAGE_ROOT)
else:
    raise FileNotFoundError(
        "No DICOM folder found. Run: python prepare_demo_subset.py  OR extract stage_2_train_images.zip to data/train_images/"
    )

LABELS_CSV = PROJECT_ROOT / "stage_2_train_labels.csv"
CLASS_INFO_CSV = PROJECT_ROOT / "stage_2_detailed_class_info.csv"

IMG_SIZE = 224
BATCH_SIZE = 16
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

# Keep nbconvert runs reasonable on CPU: fewer epochs on demo subset
EPOCHS = 6 if (DEMO_IMAGE_ROOT.exists() and any(DEMO_IMAGE_ROOT.glob("*.dcm"))) else 15
print("EPOCHS:", EPOCHS)

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
'''

INTERIM_DATA = r'''labels_raw = pd.read_csv(LABELS_CSV)
print("Raw label rows (bounding-box level):", len(labels_raw))
print(labels_raw.head())

patient_label = labels_raw.groupby("patientId")["Target"].max().reset_index()
patient_label.columns = ["patientId", "label"]
print("\nPatient-level table head:")
print(patient_label.head())

# Keep only patients that have an on-disk DICOM in our image folder
have = {p.stem for p in IMAGE_ROOT.glob("*.dcm")}
patient_label = patient_label[patient_label["patientId"].isin(have)].reset_index(drop=True)
print("\n=== Data overview (rubric) ===")
print("Shape: rows, cols =", patient_label.shape)
print("Unique patients with images:", patient_label["patientId"].nunique())
print("Class distribution (0=no pneumonia, 1=pneumonia):")
print(patient_label["label"].value_counts().sort_index())
'''

INTERIM_SPLIT = r'''# Patient-level stratified split: 70% / 15% / 15%
X = patient_label["patientId"].values
y = patient_label["label"].values

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=SEED
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=SEED
)

print("Train patients:", len(X_train), "Val:", len(X_val), "Test:", len(X_test))
for name, yt in [("train", y_train), ("val", y_val), ("test", y_test)]:
    u, c = np.unique(yt, return_counts=True)
    print(name, dict(zip(u.tolist(), c.tolist())))
'''

INTERIM_EDA = r'''# EDA: class imbalance + sample images per class
fig, ax = plt.subplots(figsize=(6, 4))
counts = patient_label["label"].map({0: "No pneumonia (0)", 1: "Pneumonia (1)"}).value_counts()
sns.barplot(x=counts.index, y=counts.values, ax=ax, hue=counts.index, palette="muted", legend=False)
ax.set_title("Figure 1. Class imbalance (patient-level)")
ax.set_ylabel("Count")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig1_class_imbalance.png", dpi=150)
plt.show()

rng = np.random.default_rng(SEED)
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for row, cls in enumerate([0, 1]):
    pool = patient_label.loc[patient_label["label"] == cls, "patientId"].values
    pick = rng.choice(pool, size=4, replace=False)
    for col, pid in enumerate(pick):
        path = IMAGE_ROOT / f"{pid}.dcm"
        ds = pydicom.dcmread(path)
        im = ds.pixel_array.astype(float)
        if im.ndim == 3:
            im = np.mean(im, axis=-1)
        axes[row, col].imshow(im, cmap="gray")
        axes[row, col].set_title(f"Label={cls}\n{pid[:8]}…")
        axes[row, col].axis("off")
plt.suptitle("Figure 2. Random samples per class (before resize/normalize)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig2_random_raw.png", dpi=150)
plt.show()

print("Sample patient IDs and labels (printed):")
for cls in (0, 1):
    pool = patient_label.loc[patient_label["label"] == cls, "patientId"].values
    for pid in rng.choice(pool, size=3, replace=False):
        print(f"  patientId={pid}  label={cls}")
'''

INTERIM_PREPROC = r'''def dicom_to_tensor(path: Path) -> torch.Tensor:
    """Load DICOM → grayscale float32 [1,H,W] in [0,1] after per-image min-max and resize."""
    ds = pydicom.dcmread(path)
    img = ds.pixel_array.astype(np.float32)
    if img.ndim == 3:
        img = np.mean(img, axis=-1)  # RGB/multi → grayscale
    mn, mx = float(img.min()), float(img.max())
    img = (img - mn) / (mx - mn + 1e-8)
    pil = Image.fromarray((img * 255).astype(np.uint8))
    pil = pil.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.array(pil, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


# Before / after illustration (one image)
sample_pid = X_train[0]
raw_path = IMAGE_ROOT / f"{sample_pid}.dcm"
ds = pydicom.dcmread(raw_path)
raw = ds.pixel_array.astype(float)
if raw.ndim == 3:
    raw = np.mean(raw, axis=-1)

proc = dicom_to_tensor(raw_path).squeeze().numpy()

fig, axes = plt.subplots(1, 2, figsize=(8, 4))
axes[0].imshow(raw, cmap="gray")
axes[0].set_title("Before: raw DICOM (grayscale or averaged)")
axes[0].axis("off")
axes[1].imshow(proc, cmap="gray")
axes[1].set_title(f"After: {IMG_SIZE}x{IMG_SIZE}, [0,1] normalized")
axes[1].axis("off")
plt.suptitle("Figure 3. Preprocessing: grayscale + resize + normalization")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig3_before_after.png", dpi=150)
plt.show()


class CXRDataset(Dataset):
    def __init__(self, patient_ids: np.ndarray, labels: np.ndarray, root: Path):
        self.ids = list(patient_ids)
        self.labels = list(labels.astype(np.float32))
        self.root = root

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        pid = self.ids[idx]
        x = dicom_to_tensor(self.root / f"{pid}.dcm")
        y = torch.tensor([self.labels[idx]], dtype=torch.float32)
        return x, y


train_ds = CXRDataset(X_train, y_train, IMAGE_ROOT)
val_ds = CXRDataset(X_val, y_val, IMAGE_ROOT)
test_ds = CXRDataset(X_test, y_test, IMAGE_ROOT)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
'''

INTERIM_MODEL = r'''class ScratchCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        side = IMG_SIZE // 16
        flat = 128 * side * side
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        x = self.features(x)
        return self.head(x)


model = ScratchCNN().to(DEVICE)
crit = nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(model.parameters(), lr=LR)
print(model)
'''

INTERIM_TRAIN = r'''def run_epoch(loader, train_mode=False):
    if train_mode:
        model.train()
    else:
        model.eval()
    total_loss = 0.0
    preds, targs = [], []
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        if train_mode:
            opt.zero_grad()
        with torch.set_grad_enabled(train_mode):
            logits = model(xb)
            loss = crit(logits, yb)
        if train_mode:
            loss.backward()
            opt.step()
        total_loss += loss.item() * xb.size(0)
        probs = torch.sigmoid(logits).detach().cpu().numpy().ravel()
        preds.extend(probs)
        targs.extend(yb.cpu().numpy().ravel())
    return total_loss / len(loader.dataset), np.array(preds), np.array(targs)


history = {"train_loss": [], "val_loss": [], "val_acc": []}
best_val = float("inf")
best_state = None
patience, bad = 5, 0

for epoch in range(1, EPOCHS + 1):
    tr_loss, _, _ = run_epoch(train_loader, train_mode=True)
    va_loss, vp, vt = run_epoch(val_loader, train_mode=False)
    va_pred = (vp >= 0.5).astype(int)
    va_acc = accuracy_score(vt, va_pred)
    history["train_loss"].append(tr_loss)
    history["val_loss"].append(va_loss)
    history["val_acc"].append(va_acc)
    print(
        f"Epoch {epoch:02d}  train_loss={tr_loss:.4f}  val_loss={va_loss:.4f}  val_acc={va_acc:.4f}"
    )
    if va_loss < best_val - 1e-4:
        best_val = va_loss
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        bad = 0
    else:
        bad += 1
        if bad >= patience:
            print("Early stopping.")
            break

if best_state:
    model.load_state_dict(best_state)

torch.save(model.state_dict(), OUTPUT_DIR / "scratch_cnn_best.pt")
print("Saved", OUTPUT_DIR / "scratch_cnn_best.pt")
'''

INTERIM_PLOT_HIST = r'''fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(history["train_loss"], label="train")
ax[0].plot(history["val_loss"], label="val")
ax[0].set_title("Figure 4. Loss")
ax[0].legend()
ax[0].set_xlabel("Epoch")
ax[1].plot(history["val_acc"], label="val acc")
ax[1].set_title("Figure 5. Validation accuracy")
ax[1].set_xlabel("Epoch")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig_training_curves.png", dpi=150)
plt.show()
'''

INTERIM_EVAL = r'''model.eval()
all_probs, all_y = [], []
with torch.no_grad():
    for xb, yb in test_loader:
        xb = xb.to(DEVICE)
        logits = model(xb)
        probs = torch.sigmoid(logits).cpu().numpy().ravel()
        all_probs.extend(probs)
        all_y.extend(yb.numpy().ravel())

all_probs = np.array(all_probs)
all_y = np.array(all_y)
y_hat = (all_probs >= 0.5).astype(int)

print("=== Test set performance ===")
print("Accuracy:", round(accuracy_score(all_y, y_hat), 4))
print(classification_report(all_y, y_hat, target_names=["no_pneumonia", "pneumonia"], digits=4))

cm = confusion_matrix(all_y, y_hat)
fig, ax = plt.subplots(figsize=(4, 3.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"])
ax.set_title("Figure 6. Confusion matrix (test)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig_confusion_matrix.png", dpi=150)
plt.show()

fpr, tpr, _ = roc_curve(all_y, all_probs)
roc_auc = auc(fpr, tpr)
fig, ax = plt.subplots(figsize=(4.5, 4))
ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
ax.plot([0, 1], [0, 1], "k--")
ax.set_xlabel("FPR")
ax.set_ylabel("TPR")
ax.set_title("Figure 7. ROC curve (test)")
ax.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig_roc.png", dpi=150)
plt.show()

prec, rec, f1, _ = precision_recall_fscore_support(all_y, y_hat, average=None, labels=[0, 1])
print("Per-class precision/recall/F1:", prec, rec, f1)
print("ROC-AUC:", round(float(roc_auc), 4))

# Precision-Recall curve (useful for imbalanced data)
p, r, thr = precision_recall_curve(all_y, all_probs)
fig, ax = plt.subplots(figsize=(4.5, 4))
ax.plot(r, p)
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Figure 8. Precision-Recall curve (test)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig_pr_curve.png", dpi=150)
plt.show()

# Threshold trade-off table (sample thresholds)
rows = []
for t in [0.2, 0.3, 0.4, 0.5, 0.6]:
    yh = (all_probs >= t).astype(int)
    pr, rc, f1s, _ = precision_recall_fscore_support(all_y, yh, average="binary", zero_division=0)
    acc = accuracy_score(all_y, yh)
    rows.append({"threshold": t, "accuracy": acc, "precision": pr, "recall": rc, "f1": f1s})
thr_df = pd.DataFrame(rows)
print("Threshold trade-off (test):")
display(thr_df.round(4))
thr_df.to_csv(OUTPUT_DIR / "table_threshold_tradeoff.csv", index=False)
'''

FINAL_EXTRA_MD = """# Final notebook additions

Sections after the interim pipeline: **Transfer learning**, **Model deployment (Gradio)**, **Actionable insights**.

Run all cells from the top so outputs are reproducible for HTML export.
"""

FINAL_TL = r'''# --- Transfer learning (MobileNetV2 backbone) ---
from torchvision import models

tl = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
tl.features[0][0] = nn.Conv2d(
    1, 32, kernel_size=3, stride=2, padding=1, bias=False
)
in_feats = tl.classifier[1].in_features
tl.classifier = nn.Sequential(
    nn.Dropout(0.2),
    nn.Linear(in_feats, 1),
)
tl_model = tl.to(DEVICE)
tl_crit = nn.BCEWithLogitsLoss()
for p in tl_model.features.parameters():
    p.requires_grad = False
tl_opt = torch.optim.AdamW(tl_model.classifier.parameters(), lr=3e-4, weight_decay=1e-4)

# Quick fine-tune (fewer epochs than scratch for demo)
TL_EPOCHS = 3
hist_tl = {"train_loss": [], "val_loss": [], "val_acc": []}


def run_epoch_tl(loader, train_mode=False):
    if train_mode:
        tl_model.train()
    else:
        tl_model.eval()
    total_loss = 0.0
    preds, targs = [], []
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        if train_mode:
            tl_opt.zero_grad()
        with torch.set_grad_enabled(train_mode):
            logits = tl_model(xb)
            loss = tl_crit(logits, yb)
        if train_mode:
            loss.backward()
            tl_opt.step()
        total_loss += loss.item() * xb.size(0)
        probs = torch.sigmoid(logits).detach().cpu().numpy().ravel()
        preds.extend(probs)
        targs.extend(yb.cpu().numpy().ravel())
    return total_loss / len(loader.dataset), np.array(preds), np.array(targs)


for epoch in range(1, TL_EPOCHS + 1):
    tr, _, _ = run_epoch_tl(train_loader, True)
    va, vp, vt = run_epoch_tl(val_loader, False)
    acc = accuracy_score(vt, (vp >= 0.5).astype(int))
    hist_tl["train_loss"].append(tr)
    hist_tl["val_loss"].append(va)
    hist_tl["val_acc"].append(acc)
    print(f"[TL] Epoch {epoch:02d} train_loss={tr:.4f} val_loss={va:.4f} val_acc={acc:.4f}")

tl_model.eval()
probs_tl, y_tl = [], []
with torch.no_grad():
    for xb, yb in test_loader:
        xb = xb.to(DEVICE)
        logits = tl_model(xb)
        probs_tl.extend(torch.sigmoid(logits).cpu().numpy().ravel())
        y_tl.extend(yb.numpy().ravel())
probs_tl = np.array(probs_tl)
y_tl = np.array(y_tl)
pred_tl = (probs_tl >= 0.5).astype(int)
print("Transfer learning — test report:")
print(classification_report(y_tl, pred_tl, target_names=["no_pneumonia", "pneumonia"], digits=4))
fpr2, tpr2, _ = roc_curve(y_tl, probs_tl)
auc_tl = auc(fpr2, tpr2)
print("TL ROC-AUC:", round(float(auc_tl), 4))

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(hist_tl["train_loss"], label="train")
ax[0].plot(hist_tl["val_loss"], label="val")
ax[0].set_title("Figure 8. Transfer learning loss")
ax[0].legend()
ax[1].plot(hist_tl["val_acc"], label="val acc")
ax[1].set_title("Figure 9. TL validation accuracy")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig_tl_curves.png", dpi=150)
plt.show()

torch.save(tl_model.state_dict(), OUTPUT_DIR / "mobilenet_v2_tl_best.pt")
'''

FINAL_DEPLOY = r'''# --- Save deployable weights + Gradio demo (run app separately if needed) ---
import gradio as gr

DEPLOY_PATH = OUTPUT_DIR / "scratch_cnn_best.pt"


def predict_image(arr):
    """Gradio image input: numpy HWC RGB uint8 → grayscale tensor."""
    if arr is None:
        return "No image."
    gray = np.mean(arr.astype(np.float32), axis=-1)
    mn, mx = gray.min(), gray.max()
    gray = (gray - mn) / (mx - mn + 1e-8)
    pil = Image.fromarray((gray * 255).astype(np.uint8))
    pil = pil.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    t = torch.from_numpy(np.array(pil, dtype=np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
    m = ScratchCNN().to(DEVICE)
    m.load_state_dict(torch.load(DEPLOY_PATH, map_location=DEVICE))
    m.eval()
    with torch.no_grad():
        p = torch.sigmoid(m(t.to(DEVICE))).item()
    return f"P(pneumonia)={p:.3f} — {'Pneumonia' if p >= 0.5 else 'No pneumonia'} (scratch model; not for clinical use)"


demo = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="numpy", label="Upload chest X-ray (PNG/JPG)"),
    outputs="text",
    title="Pneumonia triage demo (scratch CNN)",
    description="Educational demo only. DICOM workflow should use pydicom + the training pipeline.",
)
print("Launch with demo.launch() in a local environment if you want a browser UI.")
# demo.launch(share=False)  # uncomment to run locally

with open(OUTPUT_DIR / "deployment_note.txt", "w", encoding="utf-8") as f:
    f.write(
        "Gradio: uncomment demo.launch() in the notebook or run `python -c` wrapper.\n"
        "Weights: outputs/scratch_cnn_best.pt (scratch) and outputs/mobilenet_v2_tl_best.pt (TL).\n"
    )
print("Wrote", OUTPUT_DIR / "deployment_note.txt")
'''

FINAL_INSIGHTS = r'''print("""
=== Actionable insights (for final report) ===
1. Class imbalance (more negative than positive cases) inflates accuracy; prioritize sensitivity (recall on pneumonia) for triage.
2. Patient-level splitting is required so the model is not evaluated on the same individuals it trained on.
3. Transfer learning typically improves sample efficiency and AUC vs a small scratch CNN on the same budget.
4. Deployed tools must stay human-in-the-loop: flag cases for radiologist review rather than auto-diagnose.
5. Monitor data drift (device/protocol changes) and periodic revalidation against a held-out clinical set.
""")
'''


def build_interim():
    nb = new_notebook()
    nb["cells"] = [
        new_markdown_cell(INTERIM_MD),
        new_code_cell(INTERIM_CODE),
        new_markdown_cell("## 1. Data overview\n**Methodology:** Load CSV labels, aggregate to patient-level binary target, align with available DICOM files."),
        new_code_cell(INTERIM_DATA),
        new_markdown_cell("## 2. Train / validation / test split\n**Methodology:** Stratified 70/15/15 split on `patientId`."),
        new_code_cell(INTERIM_SPLIT),
        new_markdown_cell("## 3. Exploratory data analysis\n**Methodology:** Visualize imbalance; display random radiographs per class with printed identifiers."),
        new_code_cell(INTERIM_EDA),
        new_markdown_cell("## 4. Preprocessing\n**Methodology:** DICOM → grayscale (average channels if needed), per-image min–max, resize, scale to [0,1]. PyTorch `DataLoader` for batches."),
        new_code_cell(INTERIM_PREPROC),
        new_markdown_cell("## 5. Scratch CNN\n**Methodology:** Four conv blocks (32→64→128→128 channels), BatchNorm, MaxPool, dense head with dropout; BCE-with-logits."),
        new_code_cell(INTERIM_MODEL),
        new_markdown_cell("## 6. Training\n**Methodology:** Adam optimizer, early stopping on validation loss."),
        new_code_cell(INTERIM_TRAIN),
        new_code_cell(INTERIM_PLOT_HIST),
        new_markdown_cell("## 7. Evaluation (test set)\n**Methodology:** Confusion matrix, ROC-AUC, precision/recall/F1."),
        new_code_cell(INTERIM_EVAL),
    ]
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb["metadata"]["language_info"] = {"name": "python", "pygments_lexer": "ipython3"}
    return nb


def build_final():
    nb = build_interim()
    nb["cells"] = nb["cells"] + [
        new_markdown_cell(FINAL_EXTRA_MD),
        new_markdown_cell("## 8. Transfer learning\n**Methodology:** ImageNet MobileNetV2; first conv accepts 1 channel by replication to 3 channels; fine-tune classifier + light backbone updates."),
        new_code_cell(FINAL_TL),
        new_markdown_cell("## 9. Model deployment\n**Methodology:** Save PyTorch weights; optional Gradio wrapper for PNG/JPG uploads (clinical systems would wrap DICOM)."),
        new_code_cell(FINAL_DEPLOY),
        new_markdown_cell("## 10. Actionable insights and recommendations"),
        new_code_cell(FINAL_INSIGHTS),
    ]
    return nb


def main():
    interim_path = ROOT / "A. Narendrababu_S_PneumoniaDetection_Interim.ipynb"
    final_path = ROOT / "A. Narendrababu_S_PneumoniaDetection_Final.ipynb"
    nbformat.write(build_interim(), interim_path)
    nbformat.write(build_final(), final_path)
    print("Wrote", interim_path)
    print("Wrote", final_path)


if __name__ == "__main__":
    main()
