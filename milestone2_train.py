"""
SafetyEye - Milestone 2: YOLOv8 Model Training
===============================================
Trains a YOLOv8 model on the Construction Site Safety dataset.
Optimized for CPU training with smaller model size and reduced epochs.

Requirements:
    pip install ultralytics torch torchvision tqdm pyyaml

Usage:
    python milestone2_train.py               # full training
    python milestone2_train.py --quick-test  # 2-epoch sanity check
    python milestone2_train.py --resume      # resume interrupted run
"""

import os
import sys
import yaml
import argparse
import json
import shutil
from pathlib import Path
from datetime import datetime

# ─── Configuration ────────────────────────────────────────────────────────────

DATA_YAML      = Path("data/processed/data.yaml")
MODELS_DIR     = Path("models")
RUNS_DIR       = Path("runs/train")

# YOLOv8n (nano) — smallest & fastest, best for CPU
MODEL_SIZE     = "yolov8n.pt"

# CPU-friendly hyperparameters
HYPERPARAMS = {
    "epochs":      50,        # Reduce to 20-30 if too slow on CPU
    "imgsz":       416,       # Smaller image = faster on CPU (default 640)
    "batch":       8,         # Small batch for CPU RAM
    "workers":     2,         # CPU worker threads
    "device":      "cpu",
    "patience":    10,        # Early stopping patience
    "lr0":         0.01,      # Initial learning rate
    "lrf":         0.01,      # Final lr = lr0 * lrf
    "momentum":    0.937,
    "weight_decay":0.0005,
    "warmup_epochs":3,
    "box":         7.5,       # Box loss gain
    "cls":         0.5,       # Class loss gain
    "dfl":         1.5,       # DFL loss gain
    # Data augmentation
    "hsv_h":       0.015,
    "hsv_s":       0.7,
    "hsv_v":       0.4,
    "flipud":      0.0,
    "fliplr":      0.5,
    "mosaic":      1.0,
    "mixup":       0.1,
}

# ─── Helpers ──────────────────────────────────────────────────────────────────

def check_dependencies():
    """Ensure required packages are installed."""
    print("[Check] Verifying dependencies...")
    try:
        from ultralytics import YOLO
        import torch
        print(f"  ✓ Ultralytics YOLO ready")
        print(f"  ✓ PyTorch {torch.__version__}")
        print(f"  ✓ Training device: CPU")
        return YOLO
    except ImportError as e:
        print(f"  ✗ Missing package: {e}")
        print("  Run: pip install ultralytics torch torchvision")
        sys.exit(1)


def check_dataset():
    """Verify dataset is prepared (Milestone 1 must run first)."""
    print("\n[Check] Verifying dataset...")
    if not DATA_YAML.exists():
        print(f"  ✗ data.yaml not found at {DATA_YAML}")
        print("  → Run milestone1_data_prep.py first!")
        sys.exit(1)

    with open(DATA_YAML) as f:
        cfg = yaml.safe_load(f)

    nc    = cfg.get("nc", 0)
    names = cfg.get("names", [])
    base  = Path(cfg.get("path", "."))

    train_count = len(list((base / "train/images").glob("*.*")))
    val_count   = len(list((base / "val/images").glob("*.*")))
    test_count  = len(list((base / "test/images").glob("*.*")))

    print(f"  ✓ Classes   : {nc}")
    print(f"  ✓ Train     : {train_count} images")
    print(f"  ✓ Val       : {val_count} images")
    print(f"  ✓ Test      : {test_count} images")

    return cfg


def estimate_time(train_count, epochs, imgsz):
    """Rough CPU training time estimate."""
    # ~0.5s per image per epoch at 416px on modern CPU
    seconds_per_epoch = train_count * 0.5
    total_hours = (seconds_per_epoch * epochs) / 3600
    print(f"\n  ⏱  Estimated training time: {total_hours:.1f}h")
    print(f"     (CPU training is slow — consider Google Colab for GPU)")
    if total_hours > 5:
        print(f"     Tip: Use --quick-test first, or reduce epochs in HYPERPARAMS")


# ─── Training ─────────────────────────────────────────────────────────────────

def train_model(YOLO, quick_test=False, resume=False):
    """Train the YOLOv8 model."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    run_name = f"safetyeye_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    params = HYPERPARAMS.copy()
    if quick_test:
        params["epochs"] = 2
        params["imgsz"]  = 320
        params["batch"]  = 4
        print("\n[Mode] Quick test: 2 epochs @ 320px")
    else:
        print(f"\n[Mode] Full training: {params['epochs']} epochs @ {params['imgsz']}px")

    print("\n[Train] Loading YOLOv8 model...")
    model = YOLO(MODEL_SIZE)

    if resume:
        last_ckpt = RUNS_DIR / "last.pt"
        if last_ckpt.exists():
            print(f"  ↺ Resuming from {last_ckpt}")
            model = YOLO(str(last_ckpt))
            params["resume"] = True
        else:
            print("  ! No checkpoint found — starting fresh")

    print("\n[Train] Starting training... (this will take a while on CPU)\n")

    results = model.train(
        data     = str(DATA_YAML),
        project  = str(RUNS_DIR),
        name     = run_name,
        exist_ok = True,
        verbose  = True,
        **params
    )

    return model, results, RUNS_DIR / run_name


# ─── Evaluation ───────────────────────────────────────────────────────────────

def evaluate_model(YOLO, run_dir):
    """Evaluate on the test set and print metrics."""
    print("\n[Eval] Evaluating on test set...")

    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.exists():
        print(f"  ✗ best.pt not found at {best_pt}")
        return None

    model = YOLO(str(best_pt))

    metrics = model.val(
        data    = str(DATA_YAML),
        split   = "test",
        device  = "cpu",
        imgsz   = HYPERPARAMS["imgsz"],
        batch   = HYPERPARAMS["batch"],
        verbose = True,
    )

    # Print key metrics
    print("\n  ── Evaluation Results ──────────────────")
    try:
        box = metrics.box
        print(f"  mAP@0.5       : {box.map50:.4f}")
        print(f"  mAP@0.5:0.95  : {box.map:.4f}")
        print(f"  Precision     : {box.mp:.4f}")
        print(f"  Recall        : {box.mr:.4f}")

        # Per-class breakdown
        print("\n  Per-class mAP@0.5:")
        for i, (name, ap) in enumerate(zip(metrics.names.values(), box.ap50)):
            bar = "█" * int(ap * 20)
            print(f"    {name:<22} {ap:.3f}  {bar}")

        # Save metrics to JSON
        metrics_dict = {
            "mAP50":      float(box.map50),
            "mAP50_95":   float(box.map),
            "precision":  float(box.mp),
            "recall":     float(box.mr),
        }
        metrics_path = run_dir / "test_metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics_dict, f, indent=2)
        print(f"\n  ✓ Metrics saved: {metrics_path}")

    except Exception as e:
        print(f"  ! Could not parse metrics: {e}")

    return metrics


# ─── Export Best Model ────────────────────────────────────────────────────────

def export_model(YOLO, run_dir):
    """Copy best.pt to models/ for use by Milestones 3 & 4."""
    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.exists():
        print("  ! best.pt not found — skipping export")
        return

    dest = MODELS_DIR / "safetyeye_best.pt"
    shutil.copy2(best_pt, dest)

    # Save model metadata
    meta = {
        "model_path":   str(dest.resolve()),
        "source_run":   str(run_dir),
        "class_names":  [
            "Hardhat", "Mask", "NO-Hardhat", "NO-Mask",
            "NO-Safety Vest", "Person", "Safety Cone",
            "Safety Vest", "machinery", "vehicle"
        ],
        "imgsz":        HYPERPARAMS["imgsz"],
        "trained_at":   datetime.now().isoformat(),
    }
    meta_path = MODELS_DIR / "model_meta.json"
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"\n  ✓ Best model saved : {dest}")
    print(f"  ✓ Metadata saved   : {meta_path}")
    print(f"  → Use this path in milestone3_detection.py")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SafetyEye – Milestone 2 Training")
    parser.add_argument("--quick-test", action="store_true",
                        help="Run 2 epochs for a sanity check (fast)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from last checkpoint")
    parser.add_argument("--skip-eval", action="store_true",
                        help="Skip test evaluation after training")
    args = parser.parse_args()

    print("=" * 60)
    print("  SafetyEye – Milestone 2: YOLOv8 Model Training")
    print("=" * 60)

    YOLO = check_dependencies()
    cfg  = check_dataset()

    with open(DATA_YAML) as f:
        d = yaml.safe_load(f)
    train_count = len(list((Path(d["path"]) / "train/images").glob("*.*")))
    estimate_time(train_count, HYPERPARAMS["epochs"], HYPERPARAMS["imgsz"])

    if not args.quick_test:
        ans = input("\n  Proceed with training? [y/N]: ").strip().lower()
        if ans != 'y':
            print("  Aborted.")
            sys.exit(0)

    model, results, run_dir = train_model(YOLO, args.quick_test, args.resume)

    if not args.skip_eval:
        evaluate_model(YOLO, run_dir)

    export_model(YOLO, run_dir)

    print("\n" + "=" * 60)
    print("  ✓ Milestone 2 Complete!")
    print(f"  Model: models/safetyeye_best.pt")
    print("  Next step: Run milestone3_detection.py")
    print("=" * 60)


if __name__ == "__main__":
    main()