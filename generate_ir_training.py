#!/usr/bin/env python3
"""
Generate Realistic IR Drone Training Data
==========================================
Creates high-quality thermal IR simulation from RGB drone images.

Unlike simple grayscale conversion, this applies:
1. Thermal luminance mapping (different weights for thermal emission)
2. Thermal noise (sensor noise patterns)
3. Hot-object glow effect (drones appear as bright spots)
4. Sky gradient (cooler sky, warmer ground)
5. Reduced contrast (real IR has less contrast than visible)
6. Hard negative examples from non-drone footage

This produces training data much closer to real IR camera output.
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path
import shutil
import random
from concurrent.futures import ProcessPoolExecutor, as_completed


def rgb_to_thermal(img, method='realistic'):
    """
    Convert RGB image to realistic thermal IR appearance.
    
    Real thermal cameras detect emitted/reflected infrared radiation.
    Different materials and temperatures produce different thermal signatures.
    """
    h, w = img.shape[:2]
    
    # Step 1: Thermal luminance (NOT standard grayscale)
    # In thermal IR, the weighting is different from human vision
    # Metal/plastic (drones) tend to have different emissivity than sky/vegetation
    b, g, r = img[:,:,0].astype(np.float32), img[:,:,1].astype(np.float32), img[:,:,2].astype(np.float32)
    
    if method == 'realistic':
        # Thermal emission weighted: emphasize warm objects (reddish tones = warm)
        thermal = 0.35 * r + 0.35 * g + 0.30 * b
    elif method == 'hot_white':
        # Hot = white (standard polarity)
        thermal = 0.40 * r + 0.35 * g + 0.25 * b
    elif method == 'hot_black':
        # Hot = black (reverse polarity)
        thermal = 255.0 - (0.40 * r + 0.35 * g + 0.25 * b)
    else:
        thermal = 0.33 * r + 0.33 * g + 0.34 * b
    
    # Step 2: Reduce contrast (real IR has lower contrast than visible)
    mean_val = thermal.mean()
    contrast_factor = random.uniform(0.5, 0.8)  # Reduce contrast
    thermal = mean_val + (thermal - mean_val) * contrast_factor
    
    # Step 3: Add thermal noise (sensor noise)
    noise_level = random.uniform(2, 8)
    noise = np.random.normal(0, noise_level, thermal.shape).astype(np.float32)
    thermal = thermal + noise
    
    # Step 4: Add slight blur (IR cameras have lower spatial resolution)
    blur_size = random.choice([1, 3, 3])
    if blur_size > 1:
        thermal = cv2.GaussianBlur(thermal, (blur_size, blur_size), 0)
    
    # Step 5: Sky gradient (sky is cooler = darker in hot-white polarity)
    if method != 'hot_black':
        gradient = np.linspace(0.85, 1.0, h).reshape(-1, 1).astype(np.float32)
        gradient = np.repeat(gradient, w, axis=1)
        # Add slight randomness to gradient
        gradient += np.random.normal(0, 0.02, gradient.shape).astype(np.float32)
        thermal = thermal * gradient
    
    # Step 6: Normalize to 0-255
    thermal = np.clip(thermal, 0, 255).astype(np.uint8)
    
    return thermal


def add_drone_glow(thermal_img, labels, glow_intensity=None):
    """
    Add a subtle thermal glow around drone locations.
    Real drones emit heat from motors/batteries, creating a slight glow in IR.
    """
    if glow_intensity is None:
        glow_intensity = random.uniform(10, 40)
    
    h, w = thermal_img.shape[:2]
    result = thermal_img.astype(np.float32)
    
    for label in labels:
        parts = label.strip().split()
        if len(parts) < 5:
            continue
        cls, cx, cy, bw, bh = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        
        # Convert normalized coords to pixel coords
        px = int(cx * w)
        py = int(cy * h)
        pw = int(bw * w)
        ph = int(bh * h)
        
        # Create glow mask (Gaussian blob at drone location)
        glow_radius = max(pw, ph) * 2
        y_coords, x_coords = np.ogrid[max(0, py - glow_radius):min(h, py + glow_radius),
                                        max(0, px - glow_radius):min(w, px + glow_radius)]
        
        if y_coords.size == 0 or x_coords.size == 0:
            continue
            
        dist = np.sqrt((x_coords - px)**2 + (y_coords - py)**2).astype(np.float32)
        glow = np.exp(-dist**2 / (2 * (glow_radius/3)**2)) * glow_intensity
        
        # Add glow to thermal image
        y_start = max(0, py - glow_radius)
        y_end = min(h, py + glow_radius)
        x_start = max(0, px - glow_radius)
        x_end = min(w, px + glow_radius)
        
        result[y_start:y_end, x_start:x_end] += glow
    
    return np.clip(result, 0, 255).astype(np.uint8)


def generate_negative_from_video(video_path, output_dir, max_frames=200):
    """Extract negative examples (no drones) from security camera footage."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_interval = max(total_frames // max_frames, 1)
    
    count = 0
    for i in range(0, total_frames, sample_interval):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert to thermal-like appearance
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Save image (no label = negative example)
        out_name = f"negative_{Path(video_path).stem}_{count:04d}.jpg"
        cv2.imwrite(str(output_dir / out_name), gray)
        count += 1
        
        if count >= max_frames:
            break
    
    cap.release()
    return count


def process_single_image(args):
    """Process a single image (for parallel execution)."""
    img_path, label_path, out_img_dir, out_label_dir, method = args
    
    img = cv2.imread(str(img_path))
    if img is None:
        return 0
    
    # Read labels
    labels = []
    if label_path.exists():
        with open(label_path) as f:
            labels = f.readlines()
    
    # Convert to thermal IR
    thermal = rgb_to_thermal(img, method=method)
    
    # Add drone glow effect
    if labels:
        thermal = add_drone_glow(thermal, labels)
    
    # Convert to 3-channel for model compatibility
    thermal_bgr = cv2.cvtColor(thermal, cv2.COLOR_GRAY2BGR)
    
    # Save
    suffix = f"_thermal_{method}"
    out_name = f"{img_path.stem}{suffix}.jpg"
    cv2.imwrite(str(out_img_dir / out_name), thermal_bgr)
    
    # Copy label with same name
    if labels:
        label_out = out_label_dir / f"{img_path.stem}{suffix}.txt"
        with open(label_out, 'w') as f:
            # Ensure class is 0 (drone) for all labels
            for line in labels:
                parts = line.strip().split()
                if len(parts) >= 5:
                    f.write(f"0 {parts[1]} {parts[2]} {parts[3]} {parts[4]}\n")
    
    return 1


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate Realistic IR Drone Training Data")
    parser.add_argument("--src", type=str, default="data/drone_dataset/train",
                       help="Source RGB drone dataset directory")
    parser.add_argument("--src-valid", type=str, default="data/drone_dataset/valid",
                       help="Source RGB validation directory")
    parser.add_argument("--output", type=str, default="data/ir_drone_training",
                       help="Output directory for IR training data")
    parser.add_argument("--neg-video", type=str, default=None,
                       help="Video file for negative examples")
    parser.add_argument("--methods", type=str, nargs="+",
                       default=["realistic", "hot_white", "hot_black"],
                       help="IR simulation methods to use")
    parser.add_argument("--workers", type=int, default=4)
    
    args = parser.parse_args()
    
    src_dir = Path(args.src)
    out_dir = Path(args.output)
    
    print("\n" + "=" * 60)
    print("🔥 Generating Realistic IR Drone Training Data")
    print("=" * 60)
    
    # Create output directories
    for split in ['train', 'valid']:
        (out_dir / split / 'images').mkdir(parents=True, exist_ok=True)
        (out_dir / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Process training data
    for split, src_path in [('train', src_dir), ('valid', Path(args.src_valid))]:
        images_dir = src_path / 'images'
        labels_dir = src_path / 'labels'
        
        if not images_dir.exists():
            print(f"⚠️ {images_dir} not found, skipping {split}")
            continue
        
        out_img = out_dir / split / 'images'
        out_lbl = out_dir / split / 'labels'
        
        # Collect all image paths
        img_files = sorted(list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png')))
        
        # Filter out existing IR/augmented images — only process original RGB
        original_imgs = [f for f in img_files if '_ir_' not in f.name 
                        and '_aug_' not in f.name
                        and 'negative_' not in f.name]
        
        print(f"\n📁 Processing {split}: {len(original_imgs)} original images × {len(args.methods)} methods")
        
        # Prepare tasks
        tasks = []
        for img_path in original_imgs:
            label_path = labels_dir / f"{img_path.stem}.txt"
            for method in args.methods:
                tasks.append((img_path, label_path, out_img, out_lbl, method))
        
        # Process in parallel
        completed = 0
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(process_single_image, task) for task in tasks]
            for future in as_completed(futures):
                completed += future.result()
                if completed % 1000 == 0:
                    print(f"   {completed}/{len(tasks)} processed...", flush=True)
        
        print(f"   ✅ {split}: {completed} thermal IR images generated")
    
    # Generate negative examples
    neg_count = 0
    if args.neg_video and os.path.exists(args.neg_video):
        print(f"\n📹 Generating negative examples from {args.neg_video}...")
        neg_count = generate_negative_from_video(
            args.neg_video,
            out_dir / 'train' / 'images',
            max_frames=500,
        )
        print(f"   ✅ {neg_count} negative examples added (no label = background)")
    
    # Also add negatives from security camera if available
    for vid_path in Path('sample_videos').glob('*.mov'):
        print(f"\n📹 Negative examples from {vid_path.name}...")
        nc = generate_negative_from_video(
            vid_path,
            out_dir / 'train' / 'images',
            max_frames=200,
        )
        neg_count += nc
        print(f"   ✅ {nc} negatives from {vid_path.name}")
    
    # Summary
    train_imgs = len(list((out_dir / 'train' / 'images').glob('*.jpg')))
    train_labels = len(list((out_dir / 'train' / 'labels').glob('*.txt')))
    valid_imgs = len(list((out_dir / 'valid' / 'images').glob('*.jpg')))
    
    print("\n" + "=" * 60)
    print("✅ IR Training Data Generation Complete!")
    print("=" * 60)
    print(f"   Train images:     {train_imgs} ({train_labels} with drone labels)")
    print(f"   Valid images:     {valid_imgs}")
    print(f"   Negative images:  {neg_count} (no drones)")
    print(f"   Output:           {out_dir}")
    print(f"\n🚀 Next: python3 train_ir_fast.py --data-dir {out_dir} --epochs 100")


if __name__ == "__main__":
    main()
