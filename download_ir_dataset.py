#!/usr/bin/env python3
"""
IR Drone Detection Dataset Download Script
===========================================
Downloads and prepares infrared drone detection datasets for training.

Datasets:
1. Anti-UAV410: 410 thermal IR videos, 438K+ annotations
   - Manual download required from Google Drive
   
2. Roboflow IR Drone Dataset: 5,654 IR images
   - Can be downloaded via Roboflow API

Usage:
    python download_ir_dataset.py --dataset roboflow
    python download_ir_dataset.py --prepare-antiuav --antiuav-path /path/to/AntiUAV410
"""

import os
import sys
import argparse
import shutil
import json
import zipfile
import random
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import urllib.request

try:
    import cv2
    import numpy as np
except ImportError:
    print("Please install opencv-python: pip install opencv-python numpy")
    sys.exit(1)


# ============================================================
# Anti-UAV410 Dataset Preparation
# ============================================================

def extract_frames_from_video(
    video_path: Path,
    output_dir: Path,
    frame_interval: int = 5,
    max_frames: int = 50,
) -> List[Tuple[Path, int]]:
    """
    Extract frames from a video file.
    
    Args:
        video_path: Path to video file
        output_dir: Directory to save frames
        frame_interval: Extract every Nth frame
        max_frames: Maximum frames to extract per video
    
    Returns:
        List of (frame_path, frame_idx) tuples
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  ⚠️ Could not open video: {video_path}")
        return []
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    output_dir.mkdir(parents=True, exist_ok=True)
    
    extracted = []
    frame_idx = 0
    saved_count = 0
    
    while cap.isOpened() and saved_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_idx % frame_interval == 0:
            video_name = video_path.stem
            frame_name = f"{video_name}_frame_{frame_idx:06d}.jpg"
            frame_path = output_dir / frame_name
            cv2.imwrite(str(frame_path), frame)
            extracted.append((frame_path, frame_idx))
            saved_count += 1
        
        frame_idx += 1
    
    cap.release()
    return extracted


def parse_antiuav_annotation(
    anno_path: Path,
    frame_idx: int,
    img_width: int,
    img_height: int,
) -> Optional[str]:
    """
    Parse Anti-UAV410 annotation file and return YOLO format annotation.
    
    Anti-UAV410 format: gt_rect per frame [x, y, w, h] or exist flag
    
    Returns:
        YOLO format annotation string or None if no valid bbox
    """
    if not anno_path.exists():
        return None
    
    try:
        with open(anno_path, 'r') as f:
            data = json.load(f)
    except (json.JSONDecodeError, Exception) as e:
        # Try line-by-line format
        try:
            with open(anno_path, 'r') as f:
                lines = f.readlines()
            
            if frame_idx >= len(lines):
                return None
            
            line = lines[frame_idx].strip()
            parts = line.split(',')
            
            if len(parts) < 4:
                return None
            
            x, y, w, h = map(float, parts[:4])
            
            # Skip invalid boxes
            if w <= 0 or h <= 0:
                return None
            
            # Convert to YOLO format (normalized cx, cy, w, h)
            cx = (x + w / 2) / img_width
            cy = (y + h / 2) / img_height
            nw = w / img_width
            nh = h / img_height
            
            # Clamp to valid range
            cx = max(0, min(1, cx))
            cy = max(0, min(1, cy))
            nw = max(0, min(1, nw))
            nh = max(0, min(1, nh))
            
            return f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
            
        except Exception:
            return None
    
    # JSON format
    if 'gt_rect' in data:
        rects = data['gt_rect']
        if frame_idx < len(rects):
            rect = rects[frame_idx]
            if len(rect) >= 4:
                x, y, w, h = rect[:4]
                if w > 0 and h > 0:
                    cx = (x + w / 2) / img_width
                    cy = (y + h / 2) / img_height
                    nw = w / img_width
                    nh = h / img_height
                    return f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
    
    return None


def prepare_antiuav410_dataset(
    antiuav_path: Path,
    output_dir: Path,
    frame_interval: int = 10,
    max_frames_per_video: int = 30,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
):
    """
    Prepare Anti-UAV410 dataset for training.
    
    Args:
        antiuav_path: Path to extracted Anti-UAV410 dataset
        output_dir: Output directory for processed dataset
        frame_interval: Extract every Nth frame
        max_frames_per_video: Max frames per video
        train_ratio: Training set ratio
        val_ratio: Validation set ratio (rest is test)
    """
    print("\n" + "=" * 60)
    print("🛸 Preparing Anti-UAV410 Dataset")
    print("=" * 60)
    
    antiuav_path = Path(antiuav_path)
    output_dir = Path(output_dir)
    
    # Find all video sequences
    all_samples = []
    
    for split in ['train', 'val', 'test']:
        split_dir = antiuav_path / split
        if not split_dir.exists():
            continue
        
        print(f"\n📁 Processing {split} split...")
        
        for video_dir in sorted(split_dir.iterdir()):
            if not video_dir.is_dir():
                continue
            
            # Find video file (could be .avi, .mp4, etc.)
            video_files = list(video_dir.glob("*.avi")) + \
                         list(video_dir.glob("*.mp4")) + \
                         list(video_dir.glob("*.AVI"))
            
            # Also check for image sequence
            img_files = sorted(video_dir.glob("*.jpg")) + sorted(video_dir.glob("*.png"))
            
            # Find annotation
            anno_files = list(video_dir.glob("**/groundtruth*.txt")) + \
                        list(video_dir.glob("**/IR*.txt")) + \
                        list(video_dir.glob("groundtruth.txt"))
            
            if video_files:
                video_path = video_files[0]
                anno_path = anno_files[0] if anno_files else None
                
                # Extract frames
                temp_dir = output_dir / "temp" / video_dir.name
                extracted = extract_frames_from_video(
                    video_path,
                    temp_dir,
                    frame_interval=frame_interval,
                    max_frames=max_frames_per_video,
                )
                
                if extracted and anno_path:
                    # Get frame dimensions from first frame
                    first_frame = cv2.imread(str(extracted[0][0]))
                    if first_frame is not None:
                        h, w = first_frame.shape[:2]
                        
                        for frame_path, frame_idx in extracted:
                            yolo_anno = parse_antiuav_annotation(
                                anno_path, frame_idx, w, h
                            )
                            if yolo_anno:
                                all_samples.append((frame_path, yolo_anno))
                
                print(f"  ✓ {video_dir.name}: {len(extracted)} frames")
            
            elif img_files:
                # Image sequence
                anno_path = anno_files[0] if anno_files else None
                
                if anno_path:
                    for idx, img_path in enumerate(img_files[::frame_interval]):
                        if idx >= max_frames_per_video:
                            break
                        
                        img = cv2.imread(str(img_path))
                        if img is not None:
                            h, w = img.shape[:2]
                            yolo_anno = parse_antiuav_annotation(
                                anno_path, idx * frame_interval, w, h
                            )
                            if yolo_anno:
                                # Copy image to temp
                                temp_path = output_dir / "temp" / video_dir.name / img_path.name
                                temp_path.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copy(img_path, temp_path)
                                all_samples.append((temp_path, yolo_anno))
                
                print(f"  ✓ {video_dir.name}: {len(img_files)} images")
    
    print(f"\n📊 Total samples collected: {len(all_samples)}")
    
    if not all_samples:
        print("❌ No samples found! Check the dataset path.")
        return
    
    # Shuffle and split
    random.shuffle(all_samples)
    
    n_total = len(all_samples)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    train_samples = all_samples[:n_train]
    val_samples = all_samples[n_train:n_train + n_val]
    test_samples = all_samples[n_train + n_val:]
    
    print(f"\n📦 Splitting dataset:")
    print(f"   Train: {len(train_samples)}")
    print(f"   Val:   {len(val_samples)}")
    print(f"   Test:  {len(test_samples)}")
    
    # Create output directories and copy files
    for split_name, samples in [
        ("train", train_samples),
        ("valid", val_samples),
        ("test", test_samples),
    ]:
        img_dir = output_dir / split_name / "images"
        lbl_dir = output_dir / split_name / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        
        for idx, (img_path, yolo_anno) in enumerate(samples):
            # Copy image
            new_img_name = f"ir_{split_name}_{idx:06d}.jpg"
            new_img_path = img_dir / new_img_name
            shutil.copy(img_path, new_img_path)
            
            # Write label
            new_lbl_path = lbl_dir / new_img_name.replace(".jpg", ".txt")
            with open(new_lbl_path, 'w') as f:
                f.write(yolo_anno + "\n")
    
    # Cleanup temp directory
    temp_dir = output_dir / "temp"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    
    print(f"\n✅ Dataset prepared at: {output_dir}")
    print(f"   Structure:")
    print(f"   {output_dir}/")
    print(f"   ├── train/images/ ({len(train_samples)} images)")
    print(f"   ├── train/labels/")
    print(f"   ├── valid/images/ ({len(val_samples)} images)")
    print(f"   ├── valid/labels/")
    print(f"   ├── test/images/ ({len(test_samples)} images)")
    print(f"   └── test/labels/")


# ============================================================
# Roboflow Dataset Download
# ============================================================

def download_roboflow_ir_dataset(
    output_dir: Path,
    api_key: Optional[str] = None,
):
    """
    Download IR drone dataset from Roboflow.
    
    Note: Requires Roboflow account and API key for full dataset.
    This function provides instructions for manual download.
    """
    print("\n" + "=" * 60)
    print("📥 Roboflow IR Drone Dataset")
    print("=" * 60)
    
    print("""
To download the Roboflow IR Drone Dataset:

1. Visit: https://universe.roboflow.com/object-detection-uav/infrared-imaging-based-drone-detection

2. Create a free Roboflow account if you don't have one

3. Click "Download" and select:
   - Format: YOLO v5 PyTorch
   - Download type: zip
   
4. Extract the downloaded zip to:
   {output_dir}/roboflow_ir/

5. Run this script with --merge-datasets to combine all datasets

Alternative: Use Roboflow Python SDK:
    
    pip install roboflow
    
    from roboflow import Roboflow
    rf = Roboflow(api_key="YOUR_API_KEY")
    project = rf.workspace("object-detection-uav").project("infrared-imaging-based-drone-detection")
    dataset = project.version(1).download("yolov5")
""".format(output_dir=output_dir))
    
    output_dir = Path(output_dir)
    roboflow_dir = output_dir / "roboflow_ir"
    roboflow_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n📁 Created directory: {roboflow_dir}")
    print("   Place downloaded dataset here after manual download.")


# ============================================================
# Dataset Merging
# ============================================================

def merge_datasets(
    output_dir: Path,
    source_dirs: List[Path],
    existing_dataset: Optional[Path] = None,
):
    """
    Merge multiple IR datasets into one unified dataset.
    Optionally merges with existing RGB dataset.
    """
    print("\n" + "=" * 60)
    print("🔀 Merging IR Datasets")
    print("=" * 60)
    
    output_dir = Path(output_dir)
    merged_dir = output_dir / "ir_merged"
    
    for split in ["train", "valid", "test"]:
        img_dir = merged_dir / split / "images"
        lbl_dir = merged_dir / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
    
    total_copied = {"train": 0, "valid": 0, "test": 0}
    
    for src_dir in source_dirs:
        src_dir = Path(src_dir)
        if not src_dir.exists():
            print(f"  ⚠️ Source not found: {src_dir}")
            continue
        
        print(f"\n📁 Processing: {src_dir.name}")
        
        for split in ["train", "valid", "test"]:
            src_img_dir = src_dir / split / "images"
            src_lbl_dir = src_dir / split / "labels"
            
            if not src_img_dir.exists():
                continue
            
            for img_path in src_img_dir.glob("*"):
                if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                    continue
                
                # Generate unique name
                new_name = f"{src_dir.name}_{img_path.name}"
                
                # Copy image
                dst_img = merged_dir / split / "images" / new_name
                shutil.copy(img_path, dst_img)
                
                # Copy label
                lbl_path = src_lbl_dir / (img_path.stem + ".txt")
                if lbl_path.exists():
                    dst_lbl = merged_dir / split / "labels" / (new_name.rsplit(".", 1)[0] + ".txt")
                    shutil.copy(lbl_path, dst_lbl)
                
                total_copied[split] += 1
    
    # Merge with existing RGB dataset if provided
    if existing_dataset:
        existing_dataset = Path(existing_dataset)
        if existing_dataset.exists():
            print(f"\n📁 Merging with existing RGB dataset: {existing_dataset}")
            
            for split in ["train", "valid"]:
                src_img_dir = existing_dataset / split / "images"
                src_lbl_dir = existing_dataset / split / "labels"
                
                if not src_img_dir.exists():
                    continue
                
                for img_path in src_img_dir.glob("*"):
                    if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                        continue
                    
                    new_name = f"rgb_{img_path.name}"
                    
                    dst_img = merged_dir / split / "images" / new_name
                    shutil.copy(img_path, dst_img)
                    
                    lbl_path = src_lbl_dir / (img_path.stem + ".txt")
                    if lbl_path.exists():
                        dst_lbl = merged_dir / split / "labels" / (new_name.rsplit(".", 1)[0] + ".txt")
                        shutil.copy(lbl_path, dst_lbl)
                    
                    total_copied[split] += 1
    
    print(f"\n✅ Merged dataset created at: {merged_dir}")
    print(f"   Train: {total_copied['train']} images")
    print(f"   Valid: {total_copied['valid']} images")
    print(f"   Test:  {total_copied['test']} images")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Download IR Drone Datasets")
    
    parser.add_argument("--output-dir", type=str,
                       default="data/ir_dataset",
                       help="Output directory for datasets")
    
    parser.add_argument("--dataset", type=str,
                       choices=["roboflow", "antiuav"],
                       help="Which dataset to download/prepare")
    
    parser.add_argument("--prepare-antiuav", action="store_true",
                       help="Prepare Anti-UAV410 dataset")
    
    parser.add_argument("--antiuav-path", type=str,
                       help="Path to extracted Anti-UAV410 dataset")
    
    parser.add_argument("--merge-datasets", action="store_true",
                       help="Merge all available IR datasets")
    
    parser.add_argument("--existing-rgb", type=str,
                       default="data/drone_dataset",
                       help="Path to existing RGB dataset to merge")
    
    parser.add_argument("--frame-interval", type=int, default=10,
                       help="Extract every Nth frame from videos")
    
    parser.add_argument("--max-frames", type=int, default=30,
                       help="Max frames per video")
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "=" * 60)
    print("🛸 IR Drone Detection Dataset Downloader")
    print("=" * 60)
    
    # Show download instructions
    if not args.prepare_antiuav and not args.merge_datasets and not args.dataset:
        print("""
This script helps you download and prepare IR drone detection datasets.

STEP 1: Download Anti-UAV410 Dataset (Recommended)
================================================
Download from Google Drive:
  https://drive.google.com/file/d/1zsdazmKS3mHaEZWS2BnqbYHPEcIaH5WR/view

After downloading, extract and run:
  python download_ir_dataset.py --prepare-antiuav --antiuav-path /path/to/AntiUAV410

STEP 2: (Optional) Download Roboflow IR Dataset
==================================================
  python download_ir_dataset.py --dataset roboflow

STEP 3: Merge Datasets
======================
  python download_ir_dataset.py --merge-datasets --existing-rgb data/drone_dataset
""")
        return
    
    if args.dataset == "roboflow":
        download_roboflow_ir_dataset(output_dir)
    
    if args.prepare_antiuav:
        if not args.antiuav_path:
            print("❌ Please provide --antiuav-path")
            return
        
        prepare_antiuav410_dataset(
            Path(args.antiuav_path),
            output_dir / "antiuav410",
            frame_interval=args.frame_interval,
            max_frames_per_video=args.max_frames,
        )
    
    if args.merge_datasets:
        source_dirs = [
            output_dir / "antiuav410",
            output_dir / "roboflow_ir",
        ]
        
        existing = Path(args.existing_rgb) if args.existing_rgb else None
        
        merge_datasets(output_dir, source_dirs, existing)
    
    print("\n🎉 Done!")


if __name__ == "__main__":
    main()
