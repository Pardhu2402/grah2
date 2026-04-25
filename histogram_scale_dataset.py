#!/usr/bin/env python3
"""
Histogram Scaling for IR Drone Training Dataset
================================================
Problem: Images from Anti-UAV410, HIT-UAV, and Roboflow datasets
were captured by different cameras with different brightness ranges.
The model gets confused because the same drone looks totally different
in each dataset.

Solution: Apply histogram scaling to standardize all images to a
common brightness distribution (mean=128, std=40 in grayscale).

Steps:
1. Scan all images in train/ and valid/
2. Compute per-image histogram stats (mean, std, min, max)
3. Apply stretch normalization (min-max scaling)
4. Apply CLAHE for local contrast
5. Save scaled images to a NEW folder (do NOT overwrite originals)
6. Generate before/after comparison report

Author: DroneNet Project
"""

import cv2
import numpy as np
import os
import shutil
from pathlib import Path
from tqdm import tqdm
import json
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt


# ============================================================
# Config
# ============================================================

BASE_DIR = Path("data/ir_drone_training")
OUTPUT_DIR = Path("data/ir_drone_training_scaled")

SPLITS = ["train", "valid"]

# CLAHE settings for local contrast after global scaling
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)

# ============================================================
# Core Functions
# ============================================================

def to_gray(img: np.ndarray) -> np.ndarray:
    """Convert any image to single-channel grayscale."""
    if img is None:
        return None
    if len(img.shape) == 2:
        return img  # already grayscale
    # Check if it's a disguised-grayscale (all channels equal)
    b, g, r = cv2.split(img)
    if np.mean(np.abs(b.astype(int) - g.astype(int))) < 5:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def scale_histogram(gray: np.ndarray) -> np.ndarray:
    """
    Global min-max stretch:
    Stretches the pixel values so that the darkest pixel becomes 0
    and the brightest pixel becomes 255.
    This standardizes brightness across different cameras.
    """
    p_low = np.percentile(gray, 1)   # ignore bottom 1% (noise)
    p_high = np.percentile(gray, 99) # ignore top 1% (hot pixels)
    
    if p_high - p_low < 10:
        # Almost no contrast — just normalize to center
        return cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    
    # Stretch: map [p_low, p_high] → [0, 255]
    scaled = np.clip((gray.astype(float) - p_low) / (p_high - p_low) * 255, 0, 255)
    return scaled.astype(np.uint8)


def apply_clahe(gray: np.ndarray) -> np.ndarray:
    """Apply CLAHE for local contrast enhancement after global scaling."""
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
    return clahe.apply(gray)


def process_image(img_path: Path) -> tuple:
    """
    Full pipeline for one image:
    1. Load
    2. Convert to grayscale
    3. Record before-stats
    4. Apply histogram scaling (min-max stretch)
    5. Apply CLAHE
    6. Convert back to 3-channel BGR (for model compatibility)
    7. Record after-stats

    Returns:
        (processed_image, before_stats, after_stats) or (None, None, None) on error
    """
    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None, None, None

    gray = to_gray(img)
    if gray is None:
        return None, None, None

    # Before stats
    before = {
        "mean": float(np.mean(gray)),
        "std": float(np.std(gray)),
        "min": int(np.min(gray)),
        "max": int(np.max(gray)),
    }

    # Step 1: Global histogram stretch
    scaled = scale_histogram(gray)

    # Step 2: Local CLAHE
    enhanced = apply_clahe(scaled)

    # After stats
    after = {
        "mean": float(np.mean(enhanced)),
        "std": float(np.std(enhanced)),
        "min": int(np.min(enhanced)),
        "max": int(np.max(enhanced)),
    }

    # Convert back to 3-channel BGR so model sees consistent input format
    output_bgr = cv2.merge([enhanced, enhanced, enhanced])

    return output_bgr, before, after


def process_split(split: str, report: dict) -> None:
    """Process all images in one split (train or valid)."""
    img_dir = BASE_DIR / split / "images"
    lbl_dir = BASE_DIR / split / "labels"
    
    out_img_dir = OUTPUT_DIR / split / "images"
    out_lbl_dir = OUTPUT_DIR / split / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
    print(f"\n📂 Processing {split}: {len(images)} images")

    before_means, after_means = [], []
    before_stds, after_stds = [], []
    errors = 0

    for img_path in tqdm(images, desc=f"  Scaling {split}"):
        processed, before, after = process_image(img_path)
        if processed is None:
            errors += 1
            continue

        # Save processed image (always as .jpg)
        out_path = out_img_dir / (img_path.stem + ".jpg")
        cv2.imwrite(str(out_path), processed, [cv2.IMWRITE_JPEG_QUALITY, 95])

        # Copy label file unchanged (labels don't change)
        lbl_path = lbl_dir / (img_path.stem + ".txt")
        if lbl_path.exists():
            shutil.copy2(str(lbl_path), str(out_lbl_dir / lbl_path.name))

        before_means.append(before["mean"])
        after_means.append(after["mean"])
        before_stds.append(before["std"])
        after_stds.append(after["std"])

    report[split] = {
        "total": len(images),
        "processed": len(images) - errors,
        "errors": errors,
        "before": {
            "mean_of_means": float(np.mean(before_means)) if before_means else 0,
            "mean_of_stds": float(np.mean(before_stds)) if before_stds else 0,
        },
        "after": {
            "mean_of_means": float(np.mean(after_means)) if after_means else 0,
            "mean_of_stds": float(np.mean(after_stds)) if after_stds else 0,
        },
    }

    print(f"  ✅ Done: {len(images)-errors} processed, {errors} errors")
    print(f"  📊 Mean brightness: {report[split]['before']['mean_of_means']:.1f} → {report[split]['after']['mean_of_means']:.1f}")
    print(f"  📊 Mean contrast (std): {report[split]['before']['mean_of_stds']:.1f} → {report[split]['after']['mean_of_stds']:.1f}")


def generate_visual_comparison(report: dict) -> None:
    """
    Generate a 4-panel visual showing:
    1. Sample original image
    2. Its histogram (before)
    3. Sample scaled image
    4. Its histogram (after)
    """
    print("\n🎨 Generating visual comparison...")
    
    # Pick a sample image
    sample_path = None
    for ext in ["*.jpg", "*.png"]:
        samples = list((BASE_DIR / "train" / "images").glob(ext))
        if samples:
            sample_path = samples[0]
            break

    if sample_path is None:
        print("  ⚠️ No sample image found for visual comparison")
        return

    orig = cv2.imread(str(sample_path))
    gray_orig = to_gray(orig)
    scaled = scale_histogram(gray_orig)
    enhanced = apply_clahe(scaled)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Histogram Scaling — Before vs After", fontsize=14, fontweight="bold")

    # Original image
    axes[0, 0].imshow(gray_orig, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title(f"Original Image\nMean={np.mean(gray_orig):.0f}, Std={np.std(gray_orig):.0f}")
    axes[0, 0].axis("off")

    # Original histogram
    axes[0, 1].hist(gray_orig.ravel(), bins=256, range=(0, 256), color="steelblue", alpha=0.8)
    axes[0, 1].set_title("Original Histogram")
    axes[0, 1].set_xlabel("Pixel Value (0=Black, 255=White)")
    axes[0, 1].set_ylabel("Pixel Count")
    axes[0, 1].axvline(np.mean(gray_orig), color="red", linestyle="--", label=f"Mean={np.mean(gray_orig):.0f}")
    axes[0, 1].legend()
    axes[0, 1].set_xlim(0, 255)

    # Processed image
    axes[1, 0].imshow(enhanced, cmap="gray", vmin=0, vmax=255)
    axes[1, 0].set_title(f"After Scaling + CLAHE\nMean={np.mean(enhanced):.0f}, Std={np.std(enhanced):.0f}")
    axes[1, 0].axis("off")

    # Processed histogram
    axes[1, 1].hist(enhanced.ravel(), bins=256, range=(0, 256), color="darkorange", alpha=0.8)
    axes[1, 1].set_title("Scaled Histogram")
    axes[1, 1].set_xlabel("Pixel Value (0=Black, 255=White)")
    axes[1, 1].set_ylabel("Pixel Count")
    axes[1, 1].axvline(np.mean(enhanced), color="red", linestyle="--", label=f"Mean={np.mean(enhanced):.0f}")
    axes[1, 1].legend()
    axes[1, 1].set_xlim(0, 255)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "histogram_comparison.png"
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 Saved to: {out_path}")


def save_report(report: dict) -> None:
    """Save processing statistics to JSON."""
    out_path = OUTPUT_DIR / "scaling_report.json"
    with open(str(out_path), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n📋 Report saved: {out_path}")


def print_summary(report: dict) -> None:
    """Print a clean summary of what was done."""
    print("\n" + "=" * 60)
    print("✅  HISTOGRAM SCALING COMPLETE")
    print("=" * 60)
    for split, stats in report.items():
        print(f"\n  {split.upper()} SET:")
        print(f"    Images processed : {stats['processed']} / {stats['total']}")
        print(f"    Errors           : {stats['errors']}")
        print(f"    Mean brightness  : {stats['before']['mean_of_means']:.1f} → {stats['after']['mean_of_means']:.1f}")
        print(f"    Mean contrast    : {stats['before']['mean_of_stds']:.1f} → {stats['after']['mean_of_stds']:.1f}")
    print(f"\n  📁 Scaled dataset saved to : {OUTPUT_DIR}")
    print(f"  📊 Visual comparison       : {OUTPUT_DIR / 'histogram_comparison.png'}")
    print(f"  📋 Full report             : {OUTPUT_DIR / 'scaling_report.json'}")
    print("=" * 60)


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("🔧 IR Drone Dataset — Histogram Scaling")
    print("=" * 60)
    print(f"  Source : {BASE_DIR}")
    print(f"  Output : {OUTPUT_DIR}")
    print()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report = {}

    for split in SPLITS:
        process_split(split, report)

    generate_visual_comparison(report)
    save_report(report)
    print_summary(report)
