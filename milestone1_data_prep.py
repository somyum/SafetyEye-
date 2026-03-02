"""
SafetyEye - Milestone 1: Data Preparation (Fixed)
==================================================
The dataset is already split by Roboflow into train/valid/test.
This script uses that structure directly and generates data.yaml.
"""

import os
import cv2
import yaml
import shutil
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

# ─── Configuration ────────────────────────────────────────────────────────────

RAW_DIR    = Path("data/raw/css-data")
OUTPUT_DIR = Path("data/processed")

CLASS_NAMES = [
    "Hardhat", "Mask", "NO-Hardhat", "NO-Mask",
    "NO-Safety Vest", "Person", "Safety Cone",
    "Safety Vest", "machinery", "vehicle"
]

VIOLATION_CLASSES = {2: "NO-Hardhat", 3: "NO-Mask", 4: "NO-Safety Vest"}

def verify_source():
    print("\n[1/4] Verifying source dataset...")
    for split in ["train", "valid", "test"]:
        img_dir = RAW_DIR / split / "images"
        lbl_dir = RAW_DIR / split / "labels"
        imgs = list(img_dir.glob("*.*")) if img_dir.exists() else []
        lbls = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
        print(f"  {split:6s} -> {len(imgs):4d} images, {len(lbls):4d} labels")
    print("  OK Source verified.")

def copy_to_processed():
    print("\n[2/4] Copying to data/processed/...")
    split_map = {"train": "train", "valid": "val", "test": "test"}
    for src_split, dst_split in split_map.items():
        src_img = RAW_DIR / src_split / "images"
        src_lbl = RAW_DIR / src_split / "labels"
        dst_img = OUTPUT_DIR / dst_split / "images"
        dst_lbl = OUTPUT_DIR / dst_split / "labels"
        dst_img.mkdir(parents=True, exist_ok=True)
        dst_lbl.mkdir(parents=True, exist_ok=True)
        imgs = list(src_img.glob("*.*")) if src_img.exists() else []
        for img in tqdm(imgs, desc=f"  Copying {dst_split:5s}"):
            shutil.copy2(img, dst_img / img.name)
            lbl = src_lbl / img.with_suffix(".txt").name
            if lbl.exists():
                shutil.copy2(lbl, dst_lbl / lbl.name)
        print(f"  {dst_split:5s} -> {len(imgs)} images copied")
    print("  OK Copy complete.")

def generate_yaml():
    print("\n[3/4] Generating data.yaml...")
    yaml_content = {
        "path":  str(OUTPUT_DIR.resolve()),
        "train": "train/images",
        "val":   "val/images",
        "test":  "test/images",
        "nc":    len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    yaml_path = OUTPUT_DIR / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)
    print(f"  OK Saved: {yaml_path}")
    return yaml_path

def print_stats():
    print("\n[4/4] Dataset statistics...")
    class_counts = defaultdict(int)
    for lbl in (OUTPUT_DIR / "train" / "labels").glob("*.txt"):
        with open(lbl) as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    class_counts[int(parts[0])] += 1
    print("\n  Class distribution (train set):")
    total = sum(class_counts.values())
    for cls_id, count in sorted(class_counts.items()):
        name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"class_{cls_id}"
        pct  = count / max(total, 1) * 100
        bar  = "=" * int(pct / 2)
        viol = " VIOLATION" if cls_id in VIOLATION_CLASSES else ""
        print(f"    [{cls_id}] {name:<20} {count:>5} ({pct:4.1f}%)  {bar}{viol}")

def main():
    print("=" * 60)
    print("  SafetyEye - Milestone 1: Data Preparation (Fixed)")
    print("=" * 60)
    if not RAW_DIR.exists():
        print(f"\n  ERROR: Raw data not found at: {RAW_DIR}")
        return
    verify_source()
    copy_to_processed()
    yaml_path = generate_yaml()
    print_stats()
    print("\n" + "=" * 60)
    print("  Milestone 1 Complete!")
    print(f"  Dataset : {OUTPUT_DIR.resolve()}")
    print(f"  YAML    : {yaml_path.resolve()}")
    print("  Next    : python milestone2_train.py --quick-test")
    print("=" * 60)

if __name__ == "__main__":
    main()