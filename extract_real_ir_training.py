#!/usr/bin/env python3
"""
Extract Real IR Training Data from User Videos
================================================
Uses background subtraction (MOG2) to auto-detect moving drones
in IR videos and extract labeled training frames.

Output: YOLO-format labels + images in data/real_ir_training/
"""

import cv2
import numpy as np
import os
import argparse
from pathlib import Path


def extract_training_frames(
    video_path: str,
    output_dir: str,
    sample_every: int = 3,
    min_area: int = 10,
    max_area: int = 2000,
    history: int = 200,
    var_threshold: int = 50,
    prefix: str = "real_ir",
):
    """
    Extract frames with moving objects (drones) from an IR video.

    Uses MOG2 background subtraction to find moving objects,
    filters by size and shape, then saves frames + YOLO labels.

    Args:
        video_path: Path to input IR video
        output_dir: Output directory for images/labels
        sample_every: Extract every Nth frame (to avoid redundancy)
        min_area: Minimum contour area (pixels) for a valid detection
        max_area: Maximum contour area (pixels)
        history: MOG2 history length
        var_threshold: MOG2 variance threshold
        prefix: Filename prefix
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ❌ Cannot open {video_path}")
        return 0, 0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"  📹 {video_path}")
    print(f"     {width}x{height} | {fps:.0f}fps | {total_frames} frames")

    # Create output dirs
    img_dir = os.path.join(output_dir, "images")
    lbl_dir = os.path.join(output_dir, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    # Background subtractor — tuned for IR drone footage
    bg_sub = cv2.createBackgroundSubtractorMOG2(
        history=history,
        varThreshold=var_threshold,
        detectShadows=False,
    )

    # Morphology kernels
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    # Let background model warm up for 30 frames
    warmup_frames = min(30, total_frames // 4)

    saved_count = 0
    drone_frames = 0
    frame_idx = 0

    # ── Crosshair / HUD suppression ──
    # Track positions that appear in >60% of frames = static HUD elements
    position_hits = {}
    GRID = 8

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        # Convert to grayscale
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.copy()

        # Apply background subtraction
        fg_mask = bg_sub.apply(gray)

        # Skip warmup
        if frame_idx <= warmup_frames:
            continue

        # Only sample every Nth frame
        if frame_idx % sample_every != 0:
            continue

        # Morphological cleanup — remove noise, connect nearby blobs
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel_open, iterations=1)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)

        # Threshold to binary
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        # Find contours
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Filter contours to find drone candidates
        detections = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)

            # Aspect ratio filter — drones are roughly square-ish
            aspect = max(w, h) / max(min(w, h), 1)
            if aspect > 5.0:
                continue

            # Minimum size
            if w < 5 or h < 5:
                continue

            # ── Static position suppression ──
            cx, cy = x + w // 2, y + h // 2
            grid_pos = (round(cx / GRID) * GRID, round(cy / GRID) * GRID)
            position_hits[grid_pos] = position_hits.get(grid_pos, 0) + 1

            # If this position has been hit too many times, it's a HUD element
            max_expected = (frame_idx - warmup_frames) // sample_every
            if max_expected > 20 and position_hits[grid_pos] > max_expected * 0.5:
                continue  # Skip — this is a crosshair or fixed overlay

            # Add padding around detection (10% of bbox)
            pad_x = max(int(w * 0.15), 3)
            pad_y = max(int(h * 0.15), 3)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(width, x + w + pad_x)
            y2 = min(height, y + h + pad_y)

            detections.append((x1, y1, x2, y2, area))

        if len(detections) == 0:
            # No drone in this frame — save as negative example (no label file)
            # But only save 1 in 10 negatives to keep dataset balanced
            if frame_idx % (sample_every * 10) == 0:
                fname = f"{prefix}_{frame_idx:06d}"
                # Apply histogram scaling before saving
                scaled = histogram_scale(gray)
                cv2.imwrite(os.path.join(img_dir, f"{fname}.jpg"), scaled)
                # No label file = negative example
                saved_count += 1
            continue

        # Save frame with detections
        drone_frames += 1
        fname = f"{prefix}_{frame_idx:06d}"

        # Apply histogram scaling (match training preprocessing)
        scaled = histogram_scale(gray)
        cv2.imwrite(os.path.join(img_dir, f"{fname}.jpg"), scaled)

        # Write YOLO-format labels
        # Format: class_id cx cy w h (all normalized 0-1)
        with open(os.path.join(lbl_dir, f"{fname}.txt"), "w") as f:
            for x1, y1, x2, y2, area in detections:
                cx = ((x1 + x2) / 2) / width
                cy = ((y1 + y2) / 2) / height
                bw = (x2 - x1) / width
                bh = (y2 - y1) / height
                f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

        saved_count += 1

    cap.release()
    print(f"     ✅ Saved {saved_count} frames ({drone_frames} with drones)")
    return saved_count, drone_frames


def histogram_scale(gray):
    """Apply histogram scaling to match training preprocessing."""
    p_low = np.percentile(gray, 1)
    p_high = np.percentile(gray, 99)
    if p_high - p_low < 10:
        scaled = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    else:
        scaled = np.clip(
            (gray.astype(np.float32) - p_low) / (p_high - p_low) * 255,
            0, 255
        ).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(scaled)
    return enhanced


def create_train_val_split(output_dir, val_ratio=0.15):
    """Split extracted data into train/val sets."""
    img_dir = os.path.join(output_dir, "images")
    lbl_dir = os.path.join(output_dir, "labels")

    images = sorted([f for f in os.listdir(img_dir) if f.endswith(".jpg")])
    np.random.seed(42)
    np.random.shuffle(images)

    split_idx = int(len(images) * (1 - val_ratio))
    train_imgs = images[:split_idx]
    val_imgs = images[split_idx:]

    # Create train/valid directories
    for split, split_imgs in [("train", train_imgs), ("valid", val_imgs)]:
        split_img_dir = os.path.join(output_dir, split, "images")
        split_lbl_dir = os.path.join(output_dir, split, "labels")
        os.makedirs(split_img_dir, exist_ok=True)
        os.makedirs(split_lbl_dir, exist_ok=True)

        for img_name in split_imgs:
            src_img = os.path.join(img_dir, img_name)
            dst_img = os.path.join(split_img_dir, img_name)

            # Copy image
            if not os.path.exists(dst_img):
                os.link(src_img, dst_img)

            # Copy label if exists
            lbl_name = img_name.replace(".jpg", ".txt")
            src_lbl = os.path.join(lbl_dir, lbl_name)
            dst_lbl = os.path.join(split_lbl_dir, lbl_name)
            if os.path.exists(src_lbl) and not os.path.exists(dst_lbl):
                os.link(src_lbl, dst_lbl)

    print(f"\n📊 Split: {len(train_imgs)} train / {len(val_imgs)} val")
    return len(train_imgs), len(val_imgs)


def main():
    parser = argparse.ArgumentParser(description="Extract real IR training data")
    parser.add_argument("--videos", nargs="+", required=True, help="Video paths")
    parser.add_argument("--output", default="data/real_ir_training", help="Output dir")
    parser.add_argument("--sample-every", type=int, default=3, help="Sample every N frames")
    args = parser.parse_args()

    print("=" * 60)
    print("🎯 Extracting Real IR Training Data")
    print("=" * 60)

    total_saved = 0
    total_drone = 0

    for i, video_path in enumerate(args.videos, 1):
        print(f"\n[{i}/{len(args.videos)}]")
        vname = os.path.basename(video_path).replace(".mp4", "").replace(" ", "_")
        prefix = f"real_ir_{vname}"
        saved, drones = extract_training_frames(
            video_path=video_path,
            output_dir=args.output,
            sample_every=args.sample_every,
            prefix=prefix,
        )
        total_saved += saved
        total_drone += drones

    print(f"\n{'=' * 60}")
    print(f"📦 Total: {total_saved} frames ({total_drone} with drones)")

    # Create train/val split
    create_train_val_split(args.output)

    print(f"\n✅ Real IR training data ready at: {args.output}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
