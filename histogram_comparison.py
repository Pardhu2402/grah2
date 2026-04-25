#!/usr/bin/env python3
"""
Histogram Comparison: RGB -> Grayscale -> IR
============================================
Shows how pixel distribution (histogram) changes at each stage
of our image preprocessing pipeline.

Stages:
  1. Original RGB image (3 channels: R, G, B)
  2. Grayscale conversion (1 channel, averaged)
  3. Histogram scaled (min-max stretch)
  4. Final IR (after CLAHE — what the model actually sees)

Output:
  - Multi-panel comparison plots for multiple sample images
  - Overlapping histogram comparison chart
  - Average histogram across all images per stage
  - Saved to data/histogram_analysis/
"""

import cv2
import numpy as np
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tqdm import tqdm
import random

# ============================================================
# Config
# ============================================================

DATASET_DIR = Path("data/ir_drone_training/train/images")
OUTPUT_DIR = Path("data/histogram_analysis")
NUM_SAMPLES = 6          # Individual sample images to show in detail
NUM_FOR_AVERAGE = 200    # Images to compute the average histogram from
SEED = 42

random.seed(SEED)

# ============================================================
# Conversion Pipeline
# ============================================================

def stage1_rgb(img_bgr: np.ndarray) -> np.ndarray:
    """Stage 1: Original image as-is (BGR stored but shown as RGB)."""
    return img_bgr


def stage2_grayscale(img_bgr: np.ndarray) -> np.ndarray:
    """Stage 2: Convert to grayscale — average of R, G, B channels."""
    if len(img_bgr.shape) == 2:
        return img_bgr  # already grayscale
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)


def stage3_scaled(gray: np.ndarray) -> np.ndarray:
    """Stage 3: Min-max histogram stretch (percentile-based)."""
    p_low = np.percentile(gray, 1)
    p_high = np.percentile(gray, 99)
    if p_high - p_low < 10:
        return cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    scaled = np.clip(
        (gray.astype(float) - p_low) / (p_high - p_low) * 255, 0, 255
    )
    return scaled.astype(np.uint8)


def stage4_ir_clahe(scaled: np.ndarray) -> np.ndarray:
    """Stage 4: CLAHE — final IR-ready image that model sees."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(scaled)


def get_histogram(img: np.ndarray, channel=None) -> np.ndarray:
    """Return 256-bin histogram for a given image or channel."""
    if channel is not None:
        data = img[:, :, channel]
    else:
        data = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([data], [0], None, [256], [0, 256])
    return hist.flatten()


# ============================================================
# Plot 1: Detailed sample panels (1 per image)
# ============================================================

def plot_sample_detail(img_bgr: np.ndarray, img_path: Path, save_path: Path):
    """
    For one image: show all 4 stages visually + their histograms side by side.
    """
    gray   = stage2_grayscale(img_bgr)
    scaled = stage3_scaled(gray)
    ir     = stage4_ir_clahe(scaled)

    stages_img   = [img_bgr, gray, scaled, ir]
    stage_labels = ["Stage 1: Original RGB", "Stage 2: Grayscale",
                    "Stage 3: Histogram Scaled", "Stage 4: IR (CLAHE)"]
    colors       = ["purple", "gray", "steelblue", "darkorange"]

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    fig.suptitle(f"RGB → Grayscale → IR Pipeline\n{img_path.name}",
                 fontsize=13, fontweight="bold")

    for i, (img, label, color) in enumerate(zip(stages_img, stage_labels, colors)):
        # Top row: images
        ax_img = axes[0, i]
        if i == 0:  # RGB
            ax_img.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            ax_img.imshow(img, cmap="gray", vmin=0, vmax=255)
        mean_val = np.mean(img)
        std_val  = np.std(img)
        ax_img.set_title(f"{label}\nMean={mean_val:.0f}  Std={std_val:.0f}", fontsize=9)
        ax_img.axis("off")

        # Bottom row: histograms
        ax_hist = axes[1, i]
        if i == 0:  # Show all 3 RGB channels
            for ch, ch_color, ch_name in zip([0, 1, 2],
                                              ["blue", "green", "red"],
                                              ["B", "G", "R"]):
                h = get_histogram(img, channel=ch)
                ax_hist.plot(h, color=ch_color, alpha=0.7, label=ch_name, linewidth=1.2)
            ax_hist.legend(fontsize=8)
        else:
            h = get_histogram(img)
            ax_hist.fill_between(range(256), h, color=color, alpha=0.6)
            ax_hist.plot(h, color=color, linewidth=1.0)
            ax_hist.axvline(np.mean(img), color="red", linestyle="--",
                            linewidth=1.0, label=f"Mean={np.mean(img):.0f}")
            ax_hist.legend(fontsize=8)

        ax_hist.set_xlim(0, 255)
        ax_hist.set_xlabel("Pixel Value", fontsize=8)
        ax_hist.set_ylabel("Count", fontsize=8)
        ax_hist.tick_params(labelsize=7)

    plt.tight_layout()
    plt.savefig(str(save_path), dpi=130, bbox_inches="tight")
    plt.close()


# ============================================================
# Plot 2: Overlapping comparison — all 4 stages on one chart
# ============================================================

def plot_overlay_comparison(all_hists: dict, save_path: Path):
    """
    One chart with average histograms from all 200 images,
    4 lines showing each stage's distribution.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_title("Average Pixel Distribution Across 200 Images — All Stages",
                 fontsize=13, fontweight="bold")

    style = [
        ("Stage 1: RGB (Gray equiv.)", "purple",     "-",   2.0),
        ("Stage 2: Grayscale",         "gray",        "--",  1.8),
        ("Stage 3: Histogram Scaled",  "steelblue",   "-.",  2.0),
        ("Stage 4: IR / CLAHE",        "darkorange",  "-",   2.2),
    ]

    for (label, color, ls, lw), key in zip(style, all_hists):
        h = all_hists[key]
        h = h / h.max()  # normalize to 0-1 for fair comparison
        ax.plot(h, color=color, linestyle=ls, linewidth=lw, label=label, alpha=0.85)

    ax.set_xlabel("Pixel Value  (0 = Black  →  255 = White)", fontsize=11)
    ax.set_ylabel("Normalized Frequency", fontsize=11)
    ax.set_xlim(0, 255)
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(True, alpha=0.3)

    # Annotations
    ax.annotate("Narrow spread = low contrast\n(most pixels bunched together)",
                xy=(128, 0.45), fontsize=9, ha="center", color="gray",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
    ax.annotate("Wide spread = high contrast\n(good for detection)",
                xy=(128, 0.15), fontsize=9, ha="center", color="darkorange",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

    plt.tight_layout()
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 Overlay comparison saved: {save_path}")


# ============================================================
# Plot 3: Stats summary bar chart
# ============================================================

def plot_stats_summary(all_stats: dict, save_path: Path):
    """Bar chart comparing mean/std across all 4 stages."""
    stages = list(all_stats.keys())
    means  = [all_stats[s]["mean"] for s in stages]
    stds   = [all_stats[s]["std"]  for s in stages]

    x     = np.arange(len(stages))
    width = 0.35
    colors = ["purple", "gray", "steelblue", "darkorange"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Pixel Statistics Across All 4 Stages (avg over 200 images)",
                 fontsize=12, fontweight="bold")

    bars1 = ax1.bar(x, means, width, color=colors, alpha=0.8, edgecolor="black")
    ax1.set_title("Mean Brightness (avg pixel value)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["RGB", "Gray", "Scaled", "IR/CLAHE"], fontsize=9)
    ax1.set_ylabel("Mean Pixel Value (0–255)")
    ax1.set_ylim(0, 255)
    ax1.axhline(128, color="red", linestyle="--", alpha=0.5, label="Ideal center (128)")
    ax1.legend(fontsize=8)
    for bar, val in zip(bars1, means):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                 f"{val:.0f}", ha="center", va="bottom", fontsize=9)

    bars2 = ax2.bar(x, stds, width, color=colors, alpha=0.8, edgecolor="black")
    ax2.set_title("Contrast (Std Dev of pixel values)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["RGB", "Gray", "Scaled", "IR/CLAHE"], fontsize=9)
    ax2.set_ylabel("Std Dev (higher = more contrast)")
    ax2.set_ylim(0, max(stds) * 1.3)
    for bar, val in zip(bars2, stds):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"{val:.1f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 Stats summary saved: {save_path}")


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 60)
    print("📊 Histogram Comparison: RGB → Grayscale → IR")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    samples_dir = OUTPUT_DIR / "samples"
    samples_dir.mkdir(exist_ok=True)

    all_images = list(DATASET_DIR.glob("*.jpg")) + list(DATASET_DIR.glob("*.png"))
    if not all_images:
        print(f"❌ No images found in {DATASET_DIR}")
        return

    print(f"  Found {len(all_images)} images")
    print(f"  Using {NUM_SAMPLES} for detailed samples, {NUM_FOR_AVERAGE} for averages")

    selected_samples = random.sample(all_images, min(NUM_SAMPLES, len(all_images)))
    selected_avg     = random.sample(all_images, min(NUM_FOR_AVERAGE, len(all_images)))

    # ── Detailed sample plots ─────────────────────────────
    print(f"\n🖼️  Generating {NUM_SAMPLES} detailed sample panels...")
    for i, img_path in enumerate(selected_samples):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        out = samples_dir / f"sample_{i+1:02d}_{img_path.stem[:30]}.png"
        plot_sample_detail(img, img_path, out)
        print(f"  [{i+1}/{NUM_SAMPLES}] {img_path.name[:50]}")

    # ── Average histograms across 200 images ─────────────
    print(f"\n📈 Computing average histograms from {NUM_FOR_AVERAGE} images...")
    sum_hists = {
        "rgb_gray": np.zeros(256),
        "grayscale": np.zeros(256),
        "scaled": np.zeros(256),
        "ir_clahe": np.zeros(256),
    }
    all_stats = {
        "RGB (gray equiv)": {"mean": [], "std": []},
        "Grayscale":        {"mean": [], "std": []},
        "Scaled":           {"mean": [], "std": []},
        "IR / CLAHE":       {"mean": [], "std": []},
    }

    for img_path in tqdm(selected_avg, desc="  Computing"):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        gray   = stage2_grayscale(img)
        scaled = stage3_scaled(gray)
        ir     = stage4_ir_clahe(scaled)

        # RGB as gray equivalent for fair comparison
        rgb_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

        sum_hists["rgb_gray"]  += get_histogram(rgb_gray)
        sum_hists["grayscale"] += get_histogram(gray)
        sum_hists["scaled"]    += get_histogram(scaled)
        sum_hists["ir_clahe"]  += get_histogram(ir)

        all_stats["RGB (gray equiv)"]["mean"].append(float(np.mean(rgb_gray)))
        all_stats["RGB (gray equiv)"]["std"].append(float(np.std(rgb_gray)))
        all_stats["Grayscale"]["mean"].append(float(np.mean(gray)))
        all_stats["Grayscale"]["std"].append(float(np.std(gray)))
        all_stats["Scaled"]["mean"].append(float(np.mean(scaled)))
        all_stats["Scaled"]["std"].append(float(np.std(scaled)))
        all_stats["IR / CLAHE"]["mean"].append(float(np.mean(ir)))
        all_stats["IR / CLAHE"]["std"].append(float(np.std(ir)))

    # Average the histograms
    avg_hists = {k: v / NUM_FOR_AVERAGE for k, v in sum_hists.items()}
    avg_stats  = {k: {"mean": float(np.mean(v["mean"])),
                      "std":  float(np.mean(v["std"]))}
                  for k, v in all_stats.items()}

    # ── Overlay comparison plot ───────────────────────────
    print("\n🎨 Generating comparison charts...")
    plot_overlay_comparison(avg_hists, OUTPUT_DIR / "overlay_comparison.png")
    plot_stats_summary(avg_stats, OUTPUT_DIR / "stats_summary.png")

    # ── Print final numbers ───────────────────────────────
    print("\n" + "=" * 60)
    print("✅  HISTOGRAM COMPARISON COMPLETE")
    print("=" * 60)
    print(f"\n{'Stage':<20} {'Mean':>8} {'Std Dev':>10} {'Contrast Change':>16}")
    print("-" * 58)
    base_std = avg_stats["RGB (gray equiv)"]["std"]
    for stage, stats in avg_stats.items():
        change = ((stats["std"] - base_std) / base_std * 100) if base_std > 0 else 0
        sign   = "+" if change >= 0 else ""
        print(f"  {stage:<20} {stats['mean']:>7.1f} {stats['std']:>10.1f}   {sign}{change:.0f}%")

    print(f"\n  📁 Output folder  : {OUTPUT_DIR}")
    print(f"  🖼️  Sample panels  : {samples_dir}/")
    print(f"  📊 Overlay chart  : {OUTPUT_DIR}/overlay_comparison.png")
    print(f"  📊 Stats chart    : {OUTPUT_DIR}/stats_summary.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
