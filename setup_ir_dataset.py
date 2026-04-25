#!/usr/bin/env python3
"""
Automated IR Dataset Downloader and Preparer
=============================================
Downloads IR drone/UAV detection datasets automatically without manual intervention.

Supports:
- HIT-UAV: 2,898 infrared thermal images (Kaggle)
- FLIR Thermal Dataset: Thermal camera images
- Synthetic IR generation from existing RGB data

Usage:
    python setup_ir_dataset.py --download-all
    python setup_ir_dataset.py --download-hituav
    python setup_ir_dataset.py --generate-synthetic
"""

import os
import sys
import json
import shutil
import random
import argparse
import subprocess
from pathlib import Path
from typing import List, Tuple, Optional
import urllib.request
import zipfile
import tarfile

import numpy as np
import cv2

# Configuration
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
IR_DATASET_DIR = DATA_DIR / "ir_dataset"


def check_kaggle_installed() -> bool:
    """Check if kaggle CLI is available."""
    try:
        result = subprocess.run(["kaggle", "--version"], capture_output=True, text=True)
        return result.returncode == 0
    except FileNotFoundError:
        return False


def install_kaggle():
    """Install kaggle CLI."""
    print("📦 Installing Kaggle CLI...")
    subprocess.run([sys.executable, "-m", "pip", "install", "kaggle", "--quiet"])


def setup_kaggle_credentials():
    """Check if Kaggle credentials are configured."""
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"
    
    if kaggle_json.exists():
        return True
    
    print("\n⚠️ Kaggle API credentials not found!")
    print("\nTo set up Kaggle API credentials:")
    print("1. Go to https://www.kaggle.com/settings")
    print("2. Scroll to 'API' section and click 'Create New Token'")
    print("3. Download kaggle.json")
    print("4. Place it in ~/.kaggle/kaggle.json")
    print("5. Run: chmod 600 ~/.kaggle/kaggle.json")
    
    return False


def download_hituav_kaggle() -> bool:
    """Download HIT-UAV dataset from Kaggle."""
    print("\n" + "=" * 60)
    print("📥 Downloading HIT-UAV Dataset from Kaggle")
    print("=" * 60)
    
    if not check_kaggle_installed():
        install_kaggle()
    
    if not setup_kaggle_credentials():
        return False
    
    output_dir = IR_DATASET_DIR / "hituav"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Download the dataset
    print("\n⬇️ Downloading HIT-UAV dataset...")
    try:
        subprocess.run([
            "kaggle", "datasets", "download", "-d",
            "suojiashun/hit-uav-a-high-altitude-infrared-thermal-dataset",
            "-p", str(output_dir), "--unzip"
        ], check=True)
        print("✓ Download complete!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Kaggle download failed: {e}")
        return False


def download_hituav_github() -> bool:
    """Download HIT-UAV dataset from GitHub releases."""
    print("\n" + "=" * 60)
    print("📥 Downloading HIT-UAV Dataset from GitHub")
    print("=" * 60)
    
    output_dir = IR_DATASET_DIR / "hituav"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Clone the repository (lighter weight than zip)
    print("\n⬇️ Cloning HIT-UAV repository...")
    
    try:
        subprocess.run([
            "git", "clone", "--depth", "1",
            "https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset.git",
            str(output_dir / "HIT-UAV")
        ], check=True)
        print("✓ Repository cloned!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Git clone failed: {e}")
        return False


def generate_synthetic_ir_from_rgb(
    rgb_dir: Path,
    output_dir: Path,
    num_samples: int = None,
) -> int:
    """
    Generate synthetic IR images from RGB images.
    Uses advanced techniques to simulate thermal characteristics.
    """
    print("\n" + "=" * 60)
    print("🔧 Generating Synthetic IR Images from RGB")
    print("=" * 60)
    
    images_dir = rgb_dir / "images" if (rgb_dir / "images").exists() else rgb_dir
    labels_dir = rgb_dir / "labels" if (rgb_dir / "labels").exists() else rgb_dir.parent / "labels"
    
    if not images_dir.exists():
        print(f"❌ RGB images directory not found: {images_dir}")
        return 0
    
    # Find all images
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png']:
        image_files.extend(list(images_dir.glob(ext)))
    
    if not image_files:
        print(f"❌ No images found in {images_dir}")
        return 0
    
    if num_samples:
        image_files = random.sample(image_files, min(num_samples, len(image_files)))
    
    print(f"   Found {len(image_files)} RGB images")
    
    # Output directories
    ir_images_dir = output_dir / "images"
    ir_labels_dir = output_dir / "labels"
    ir_images_dir.mkdir(parents=True, exist_ok=True)
    ir_labels_dir.mkdir(parents=True, exist_ok=True)
    
    converted = 0
    
    for img_path in image_files:
        try:
            # Load image
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            # Apply IR simulation
            ir_img = rgb_to_ir_advanced(img)
            
            # Save IR image
            output_path = ir_images_dir / f"ir_{img_path.name}"
            cv2.imwrite(str(output_path), ir_img)
            
            # Copy label if exists
            label_path = labels_dir / f"{img_path.stem}.txt"
            if label_path.exists():
                shutil.copy(label_path, ir_labels_dir / f"ir_{img_path.stem}.txt")
            
            converted += 1
            
            if converted % 100 == 0:
                print(f"   Converted {converted}/{len(image_files)} images...")
                
        except Exception as e:
            print(f"   Warning: Failed to convert {img_path.name}: {e}")
            continue
    
    print(f"✓ Generated {converted} synthetic IR images")
    return converted


def rgb_to_ir_advanced(image: np.ndarray) -> np.ndarray:
    """
    Advanced RGB to IR conversion using thermal simulation.
    
    Simulates infrared thermal characteristics:
    - Hotter objects (people, vehicles) appear brighter
    - Temperature gradients
    - Thermal noise patterns
    """
    # Convert to grayscale with weighted channels
    # In thermal imaging, red objects tend to be warm
    b, g, r = cv2.split(image)
    
    # Weight red channel higher (simulates heat)
    gray = (0.2 * b + 0.3 * g + 0.5 * r).astype(np.uint8)
    
    # Apply CLAHE for better contrast (common in thermal processing)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Add thermal noise (salt and pepper style)
    noise_level = 0.02
    noise = np.random.random(enhanced.shape)
    enhanced = np.where(noise < noise_level / 2, 0, enhanced)
    enhanced = np.where(noise > 1 - noise_level / 2, 255, enhanced)
    enhanced = enhanced.astype(np.uint8)
    
    # Simulate different thermal palette randomly
    palette_choice = random.choice(['white_hot', 'black_hot', 'iron'])
    
    if palette_choice == 'white_hot':
        # Standard thermal: hot = bright
        result = enhanced
    elif palette_choice == 'black_hot':
        # Inverted: hot = dark
        result = 255 - enhanced
    else:
        # Iron palette simulation
        result = cv2.applyColorMap(enhanced, cv2.COLORMAP_HOT)
        result = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    
    # Convert back to 3 channels for consistency
    result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
    
    return result


def prepare_hituav_dataset(hituav_dir: Path, output_dir: Path) -> int:
    """
    Prepare HIT-UAV dataset for DroneNet training.
    Converts XML annotations to YOLO-style format.
    """
    print("\n" + "=" * 60)
    print("📋 Preparing HIT-UAV Dataset for Training")
    print("=" * 60)
    
    # Find the dataset structure
    images_path = None
    labels_path = None
    
    # Search for images and annotations
    for root, dirs, files in os.walk(hituav_dir):
        root_path = Path(root)
        
        # Look for image directories
        if any(f.endswith(('.jpg', '.jpeg', '.png')) for f in files):
            if images_path is None:
                images_path = root_path
        
        # Look for XML annotations
        if 'normal_xml' in dirs or any(f.endswith('.xml') for f in files):
            if labels_path is None:
                if (root_path / 'normal_xml').exists():
                    labels_path = root_path / 'normal_xml'
                else:
                    labels_path = root_path
    
    if images_path is None:
        print(f"❌ Could not find images in {hituav_dir}")
        return 0
    
    print(f"   Found images at: {images_path}")
    print(f"   Found labels at: {labels_path}")
    
    # Output directories
    train_images = output_dir / "train" / "images"
    train_labels = output_dir / "train" / "labels"
    valid_images = output_dir / "valid" / "images"
    valid_labels = output_dir / "valid" / "labels"
    
    for d in [train_images, train_labels, valid_images, valid_labels]:
        d.mkdir(parents=True, exist_ok=True)
    
    # Get all image files
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png']:
        image_files.extend(list(images_path.glob(ext)))
    
    print(f"   Found {len(image_files)} images")
    
    # Shuffle and split
    random.shuffle(image_files)
    split_idx = int(len(image_files) * 0.8)
    train_files = image_files[:split_idx]
    valid_files = image_files[split_idx:]
    
    processed = 0
    
    for files, img_dir, lbl_dir in [
        (train_files, train_images, train_labels),
        (valid_files, valid_images, valid_labels)
    ]:
        for img_path in files:
            try:
                # Copy image
                shutil.copy(img_path, img_dir / img_path.name)
                
                # Find and convert annotation
                xml_path = labels_path / f"{img_path.stem}.xml"
                if xml_path.exists():
                    boxes = parse_xml_annotation(xml_path)
                    if boxes:
                        # Get image dimensions
                        img = cv2.imread(str(img_path))
                        if img is not None:
                            h, w = img.shape[:2]
                            
                            # Write YOLO-style label
                            label_path = lbl_dir / f"{img_path.stem}.txt"
                            with open(label_path, 'w') as f:
                                for box in boxes:
                                    # Convert to normalized format
                                    x1, y1, x2, y2, cls = box
                                    cx = (x1 + x2) / 2 / w
                                    cy = (y1 + y2) / 2 / h
                                    bw = (x2 - x1) / w
                                    bh = (y2 - y1) / h
                                    
                                    # Class 0 = drone/target
                                    f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
                
                processed += 1
                
                if processed % 200 == 0:
                    print(f"   Processed {processed}/{len(image_files)} images...")
                    
            except Exception as e:
                print(f"   Warning: Failed to process {img_path.name}: {e}")
    
    print(f"✓ Prepared {processed} images")
    print(f"   Train: {len(train_files)} images")
    print(f"   Valid: {len(valid_files)} images")
    
    return processed


def parse_xml_annotation(xml_path: Path) -> List[Tuple]:
    """Parse XML annotation file (Pascal VOC style)."""
    import xml.etree.ElementTree as ET
    
    boxes = []
    
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        for obj in root.findall('object'):
            name = obj.find('name').text if obj.find('name') is not None else "object"
            bbox = obj.find('bndbox')
            
            if bbox is not None:
                x1 = float(bbox.find('xmin').text)
                y1 = float(bbox.find('ymin').text)
                x2 = float(bbox.find('xmax').text)
                y2 = float(bbox.find('ymax').text)
                
                # Map class names to IDs
                cls = 0  # All objects mapped to class 0 (target)
                boxes.append((x1, y1, x2, y2, cls))
    except Exception as e:
        pass  # Silently handle parse errors
    
    return boxes


def merge_datasets(datasets: List[Path], output_dir: Path) -> int:
    """Merge multiple IR datasets into one unified dataset."""
    print("\n" + "=" * 60)
    print("🔀 Merging IR Datasets")
    print("=" * 60)
    
    train_images = output_dir / "train" / "images"
    train_labels = output_dir / "train" / "labels"
    valid_images = output_dir / "valid" / "images"
    valid_labels = output_dir / "valid" / "labels"
    
    for d in [train_images, train_labels, valid_images, valid_labels]:
        d.mkdir(parents=True, exist_ok=True)
    
    total_copied = 0
    
    for dataset_dir in datasets:
        if not dataset_dir.exists():
            continue
        
        print(f"\n   Merging from: {dataset_dir}")
        
        for split in ['train', 'valid', 'test']:
            src_images = dataset_dir / split / "images"
            src_labels = dataset_dir / split / "labels"
            
            if not src_images.exists():
                continue
            
            # Determine destination
            if split == 'test':
                dst_images = valid_images
                dst_labels = valid_labels
            elif split == 'train':
                dst_images = train_images
                dst_labels = train_labels
            else:
                dst_images = valid_images
                dst_labels = valid_labels
            
            # Copy files
            for img_path in src_images.glob('*'):
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    shutil.copy(img_path, dst_images / img_path.name)
                    
                    label_path = src_labels / f"{img_path.stem}.txt"
                    if label_path.exists():
                        shutil.copy(label_path, dst_labels / f"{img_path.stem}.txt")
                    
                    total_copied += 1
    
    # Count final dataset
    train_count = len(list(train_images.glob('*')))
    valid_count = len(list(valid_images.glob('*')))
    
    print(f"\n✓ Merged dataset created:")
    print(f"   Train images: {train_count}")
    print(f"   Valid images: {valid_count}")
    print(f"   Location: {output_dir}")
    
    return total_copied


def main():
    parser = argparse.ArgumentParser(description="IR Dataset Setup")
    
    parser.add_argument("--download-hituav", action="store_true",
                       help="Download HIT-UAV dataset from Kaggle")
    parser.add_argument("--download-github", action="store_true",
                       help="Clone HIT-UAV from GitHub (alternative to Kaggle)")
    parser.add_argument("--generate-synthetic", action="store_true",
                       help="Generate synthetic IR from existing RGB data")
    parser.add_argument("--prepare", action="store_true",
                       help="Prepare downloaded dataset for training")
    parser.add_argument("--merge", action="store_true",
                       help="Merge all available IR datasets")
    parser.add_argument("--rgb-dir", type=str, default="data/drone_dataset/train",
                       help="RGB dataset directory for synthetic generation")
    parser.add_argument("--num-synthetic", type=int, default=1000,
                       help="Number of synthetic IR images to generate")
    parser.add_argument("--all", action="store_true",
                       help="Run complete setup (download + prepare + merge)")
    
    args = parser.parse_args()
    
    IR_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    
    if not any([args.download_hituav, args.download_github, 
                args.generate_synthetic, args.prepare, args.merge, args.all]):
        # Show help
        print("\n" + "=" * 60)
        print("🛸 IR Dataset Setup for DroneNet")
        print("=" * 60)
        print("\nOptions:")
        print("  --download-hituav    Download HIT-UAV from Kaggle (requires API key)")
        print("  --download-github    Clone HIT-UAV from GitHub (no API needed)")
        print("  --generate-synthetic Generate IR from existing RGB images")
        print("  --prepare            Prepare downloaded data for training")
        print("  --merge             Merge all IR datasets")
        print("  --all               Complete setup")
        print("\nRecommended flow:")
        print("  python setup_ir_dataset.py --download-github --prepare --merge")
        print("\nOr with synthetic data:")
        print("  python setup_ir_dataset.py --generate-synthetic --num-synthetic 2000")
        return
    
    if args.all or args.download_github:
        download_hituav_github()
    
    if args.all or args.download_hituav:
        download_hituav_kaggle()
    
    if args.all or args.generate_synthetic:
        rgb_dir = Path(args.rgb_dir)
        if rgb_dir.exists():
            synthetic_dir = IR_DATASET_DIR / "synthetic"
            generate_synthetic_ir_from_rgb(rgb_dir, synthetic_dir, args.num_synthetic)
        else:
            print(f"⚠️ RGB directory not found: {rgb_dir}")
            print("   Skipping synthetic generation")
    
    if args.all or args.prepare:
        hituav_dir = IR_DATASET_DIR / "hituav" / "HIT-UAV"
        if hituav_dir.exists():
            prepare_hituav_dataset(hituav_dir, IR_DATASET_DIR / "prepared_hituav")
    
    if args.all or args.merge:
        datasets = [
            IR_DATASET_DIR / "prepared_hituav",
            IR_DATASET_DIR / "synthetic",
        ]
        merge_datasets(datasets, IR_DATASET_DIR / "ir_merged")
    
    print("\n" + "=" * 60)
    print("✅ IR Dataset Setup Complete!")
    print("=" * 60)
    print("\nNext step - start training:")
    print("  python train_ir_dronenet.py --data-dir data/ir_dataset/ir_merged --epochs 100")


if __name__ == "__main__":
    main()
