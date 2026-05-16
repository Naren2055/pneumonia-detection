"""Extract a stratified subset of DICOMs from stage_2_train_images.zip for faster notebook runs."""
from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
ZIP_PATH = ROOT / "stage_2_train_images.zip"
LABELS = ROOT / "stage_2_train_labels.csv"
DEST_PARENT = ROOT / "data" / "demo_train"
# Per-class caps after stratified split (train/val/test proportions applied inside notebook)
MAX_PER_CLASS_TOTAL = 800  # ~400 train / ~200 val / ~200 test if 70/15/15

SEED = 42


def main() -> None:
    labels = pd.read_csv(LABELS)
    pl = labels.groupby("patientId")["Target"].max().reset_index()
    pl.columns = ["patientId", "label"]

    with zipfile.ZipFile(ZIP_PATH) as z:
        available = {
            Path(n).stem
            for n in z.namelist()
            if n.endswith(".dcm")
            and "stage_2_train_images" in n.replace("\\", "/")
            and "__MACOSX" not in n
        }

    pl = pl[pl["patientId"].isin(available)]
    zeros = pl[pl["label"] == 0]
    ones = pl[pl["label"] == 1]
    z_s = zeros.sample(n=min(MAX_PER_CLASS_TOTAL, len(zeros)), random_state=SEED)
    o_s = ones.sample(n=min(MAX_PER_CLASS_TOTAL, len(ones)), random_state=SEED)
    subset = pd.concat([z_s, o_s], axis=0).sample(frac=1.0, random_state=SEED)

    train_ids, temp_ids, _, y_temp = train_test_split(
        subset["patientId"],
        subset["label"],
        test_size=0.3,
        stratify=subset["label"],
        random_state=SEED,
    )
    val_ids, test_ids, _, _ = train_test_split(
        temp_ids,
        y_temp,
        test_size=0.5,
        stratify=y_temp,
        random_state=SEED,
    )

    to_extract = set(train_ids.tolist()) | set(val_ids.tolist()) | set(test_ids.tolist())
    member_prefix = "stage_2_train_images/"

    DEST_PARENT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH) as z:
        for pid in to_extract:
            name = f"{member_prefix}{pid}.dcm"
            if name not in z.namelist():
                continue
            z.extract(name, DEST_PARENT)

    print(f"Extracted {len(to_extract)} patients to {DEST_PARENT / 'stage_2_train_images'}")
    print(f"train={len(train_ids)} val={len(val_ids)} test={len(test_ids)}")


if __name__ == "__main__":
    main()
