#!/usr/bin/env python3
"""
Anti-UAV410 Dataset Downloader
==============================
Downloads the Anti-UAV410 thermal infrared dataset for drone detection/tracking.

This dataset contains:
- 410 IR thermal video sequences of drones flying in the sky
- 438,000+ manually annotated bounding boxes
- Diverse environments: forests, mountains, lakes, urban areas
- Train/Val/Test splits

Download link (Google Drive):
https://drive.google.com/file/d/1zsdazmKS3mHaEZWS2BnqbYHPEcIaH5WR/view

This is the CORRECT dataset for detecting DRONES in IR imagery
(as opposed to HIT-UAV which detects objects FROM drone cameras)
"""

import os
import sys
import subprocess
from pathlib import Path

# Configuration
DATASET_DIR = Path("data/anti_uav_dataset")
GOOGLE_DRIVE_ID = "1zsdazmKS3mHaEZWS2BnqbYHPEcIaH5WR"


def check_gdown():
    """Check if gdown is installed for Google Drive downloads."""
    try:
        import gdown
        return True
    except ImportError:
        print("Installing gdown for Google Drive downloads...")
        subprocess.run([sys.executable, "-m", "pip", "install", "gdown", "-q"])
        return True


def download_anti_uav410():
    """Download the Anti-UAV410 dataset from Google Drive."""
    
    print("\n" + "=" * 60)
    print("📥 Downloading Anti-UAV410 Dataset")
    print("=" * 60)
    print("\nThis dataset contains thermal IR images of DRONES in the sky")
    print("for drone detection and tracking applications.\n")
    
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    
    output_file = DATASET_DIR / "AntiUAV410.zip"
    
    if output_file.exists():
        print(f"✓ Dataset already downloaded: {output_file}")
        print("  Run with --extract to extract it")
        return True
    
    check_gdown()
    import gdown
    
    print(f"⬇️ Downloading from Google Drive...")
    print(f"   File ID: {GOOGLE_DRIVE_ID}")
    print(f"   Output: {output_file}")
    print("\nThis may take a while (~30GB dataset)...\n")
    
    try:
        url = f"https://drive.google.com/uc?id={GOOGLE_DRIVE_ID}"
        gdown.download(url, str(output_file), quiet=False)
        print(f"\n✓ Download complete: {output_file}")
        return True
    except Exception as e:
        print(f"\n❌ Download failed: {e}")
        print("\nManual download instructions:")
        print("1. Go to: https://drive.google.com/file/d/1zsdazmKS3mHaEZWS2BnqbYHPEcIaH5WR/view")
        print("2. Click 'Download' button")
        print(f"3. Save to: {output_file}")
        return False


def extract_dataset():
    """Extract the downloaded dataset."""
    import zipfile
    
    zip_file = DATASET_DIR / "AntiUAV410.zip"
    
    if not zip_file.exists():
        print(f"❌ Dataset not found: {zip_file}")
        print("   Run download first: python download_anti_uav.py --download")
        return False
    
    print(f"\n📦 Extracting {zip_file}...")
    
    with zipfile.ZipFile(zip_file, 'r') as zf:
        zf.extractall(DATASET_DIR)
    
    print(f"✓ Extracted to: {DATASET_DIR}")
    return True


def prepare_for_detection():
    """
    Convert tracking dataset to detection format.
    
    The Anti-UAV410 is a tracking dataset (video sequences).
    This function extracts frames and annotations for detection training.
    """
    import json
    import shutil
    
    print("\n" + "=" * 60)
    print("📋 Converting Tracking Dataset to Detection Format")
    print("=" * 60)
    
    src_dir = DATASET_DIR / "AntiUAV410"
    out_dir = DATASET_DIR / "detection"
    
    if not src_dir.exists():
        print(f"❌ Dataset not found at {src_dir}")
        print("   Run --download and --extract first")
        return False
    
    # Create output directories
    for split in ['train', 'valid', 'test']:
        (out_dir / split / 'images').mkdir(parents=True, exist_ok=True)
        (out_dir / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    split_mapping = {'train': 'train', 'val': 'valid', 'test': 'test'}
    
    total_images = 0
    total_annotations = 0
    
    for src_split, dst_split in split_mapping.items():
        split_dir = src_dir / src_split
        if not split_dir.exists():
            continue
        
        print(f"\n📁 Processing {src_split} split...")
        
        # Each subdirectory is a video sequence
        for video_dir in sorted(split_dir.iterdir()):
            if not video_dir.is_dir():
                continue
            
            # Load annotations
            anno_file = video_dir / "IR_label.json"
            if not anno_file.exists():
                continue
            
            with open(anno_file, 'r') as f:
                annotations = json.load(f)
            
            gt_rect = annotations.get('gt_rect', [])
            exist_flags = annotations.get('exist', [])
            
            # Get image files
            img_dir = video_dir / "ir"
            if not img_dir.exists():
                continue
            
            img_files = sorted(img_dir.glob("*.jpg"))
            
            # Sample every Nth frame to avoid too many similar images
            sample_rate = 5  # Take every 5th frame
            
            for i, img_path in enumerate(img_files):
                if i % sample_rate != 0:
                    continue
                
                if i >= len(gt_rect) or i >= len(exist_flags):
                    continue
                
                # Skip if target doesn't exist in frame
                if not exist_flags[i]:
                    continue
                
                bbox = gt_rect[i]
                if not bbox or len(bbox) != 4:
                    continue
                
                x, y, w, h = bbox
                if w <= 0 or h <= 0:
                    continue
                
                # Copy image
                out_name = f"{video_dir.name}_{img_path.name}"
                dst_img = out_dir / dst_split / 'images' / out_name
                shutil.copy2(img_path, dst_img)
                total_images += 1
                
                # Get actual image dimensions
                import cv2
                img = cv2.imread(str(dst_img))
                if img is None:
                    continue
                img_h, img_w = img.shape[:2]
                
                # Convert to YOLO format (class, x_center, y_center, width, height) normalized
                x_center = (x + w/2) / img_w
                y_center = (y + h/2) / img_h
                w_norm = w / img_w
                h_norm = h / img_h
                
                # Clamp values
                x_center = max(0, min(1, x_center))
                y_center = max(0, min(1, y_center))
                w_norm = max(0, min(1, w_norm))
                h_norm = max(0, min(1, h_norm))
                
                # Write YOLO label
                label_name = out_name.replace('.jpg', '.txt')
                dst_label = out_dir / dst_split / 'labels' / label_name
                with open(dst_label, 'w') as f:
                    f.write(f"0 {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")
                total_annotations += 1
        
        img_count = len(list((out_dir / dst_split / 'images').glob('*.jpg')))
        print(f"   ✓ {dst_split}: {img_count} images")
    
    # Create dataset.yaml
    yaml_content = f"""# Anti-UAV410 Detection Dataset
path: {out_dir.absolute()}
train: train/images
val: valid/images
test: test/images

# Classes
names:
  0: drone

# Dataset Info:
# - Converted from Anti-UAV410 tracking benchmark
# - Thermal IR imagery of drones in the sky
# - Sampled every 5th frame from video sequences
"""
    
    yaml_path = out_dir / "dataset.yaml"
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    
    print("\n" + "=" * 60)
    print("✅ Conversion Complete!")
    print("=" * 60)
    print(f"\nTotal images: {total_images}")
    print(f"Total annotations: {total_annotations}")
    print(f"Dataset config: {yaml_path}")
    
    print("\n🚀 Next steps:")
    print(f"   python train_ir_dronenet.py --data-dir {out_dir} --epochs 100")
    
    return True


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Anti-UAV410 Dataset Downloader")
    parser.add_argument("--download", action="store_true", help="Download the dataset")
    parser.add_argument("--extract", action="store_true", help="Extract the dataset")
    parser.add_argument("--prepare", action="store_true", help="Convert to detection format")
    parser.add_argument("--all", action="store_true", help="Download, extract, and prepare")
    
    args = parser.parse_args()
    
    if args.all or args.download:
        download_anti_uav410()
    
    if args.all or args.extract:
        extract_dataset()
    
    if args.all or args.prepare:
        prepare_for_detection()
    
    if not any([args.download, args.extract, args.prepare, args.all]):
        print(__doc__)
        print("\nUsage:")
        print("  python download_anti_uav.py --download  # Download dataset (~30GB)")
        print("  python download_anti_uav.py --extract   # Extract zip file")
        print("  python download_anti_uav.py --prepare   # Convert to detection format")
        print("  python download_anti_uav.py --all       # Do all steps")
