#!/usr/bin/env python3
"""
HIT-UAV Dataset Preparation Script
====================================
Prepares the HIT-UAV infrared thermal dataset for training with DroneNet.

The HIT-UAV dataset structure:
- normal_json/train/  (2029 images)
- normal_json/val/    (290 images)  
- normal_json/test/   (579 images)
- yolo_labels/        (2898 YOLO-format labels)
"""

import os
import shutil
from pathlib import Path

# Configuration
HITUAV_DIR = Path("data/ir_dataset/hituav/HIT-UAV")
OUTPUT_DIR = Path("data/ir_dataset/prepared")


def prepare_hituav_dataset():
    """Prepare HIT-UAV dataset by organizing images with their YOLO labels."""
    
    print("\n" + "=" * 60)
    print("📦 Preparing HIT-UAV Dataset for DroneNet Training")
    print("=" * 60)
    
    # Source directories
    normal_json = HITUAV_DIR / "normal_json"
    yolo_labels = HITUAV_DIR / "yolo_labels"
    
    if not normal_json.exists():
        print(f"❌ Dataset not found at {normal_json}")
        print("   Run: python setup_ir_dataset.py --download-github")
        return False
    
    if not yolo_labels.exists():
        print(f"❌ YOLO labels not found at {yolo_labels}")
        return False
    
    # Create output directories
    splits = ['train', 'valid', 'test']
    for split in splits:
        (OUTPUT_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / split / "labels").mkdir(parents=True, exist_ok=True)
    
    # Map source splits to output splits
    split_mapping = {
        'train': 'train',
        'val': 'valid',
        'test': 'test'
    }
    
    total_images = 0
    total_labels = 0
    stats = {s: {'images': 0, 'labels': 0} for s in splits}
    
    for src_split, dst_split in split_mapping.items():
        src_dir = normal_json / src_split
        
        if not src_dir.exists():
            print(f"   Warning: {src_dir} not found, skipping...")
            continue
        
        print(f"\n📁 Processing {src_split} split...")
        
        # Find all images
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            image_files.extend(list(src_dir.glob(ext)))
        
        for img_path in image_files:
            # Source label path
            label_path = yolo_labels / f"{img_path.stem}.txt"
            
            # Destination paths
            dst_img = OUTPUT_DIR / dst_split / "images" / img_path.name
            dst_lbl = OUTPUT_DIR / dst_split / "labels" / f"{img_path.stem}.txt"
            
            # Copy image
            if not dst_img.exists():
                shutil.copy2(img_path, dst_img)
            total_images += 1
            stats[dst_split]['images'] += 1
            
            # Copy label if exists
            if label_path.exists():
                if not dst_lbl.exists():
                    shutil.copy2(label_path, dst_lbl)
                total_labels += 1
                stats[dst_split]['labels'] += 1
        
        print(f"   ✓ Processed {len(image_files)} images")
    
    # Print summary
    print("\n" + "=" * 60)
    print("✅ Dataset Preparation Complete!")
    print("=" * 60)
    print(f"\nDataset location: {OUTPUT_DIR}")
    print(f"Total images: {total_images}")
    print(f"Total labels: {total_labels}")
    print("\nBreakdown by split:")
    for split in splits:
        print(f"   {split}: {stats[split]['images']} images, {stats[split]['labels']} labels")
    
    # Create dataset.yaml for training
    yaml_content = f"""# HIT-UAV Dataset Config
path: {OUTPUT_DIR.absolute()}
train: train/images
val: valid/images
test: test/images

# Classes
names:
  0: target  # All objects mapped to single target class

# Notes:
# - Original HIT-UAV classes: Person, Car, Bicycle, OtherVehicle
# - All mapped to class 0 (target) for drone detection task
"""
    
    yaml_path = OUTPUT_DIR / "dataset.yaml"
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    print(f"\nDataset config saved to: {yaml_path}")
    
    print("\n🚀 Next steps:")
    print(f"   python train_ir_dronenet.py --data-dir {OUTPUT_DIR} --epochs 100")
    
    return True


def analyze_labels():
    """Analyze the label distribution in the dataset."""
    
    print("\n📊 Analyzing Label Distribution...")
    
    yolo_labels = HITUAV_DIR / "yolo_labels"
    if not yolo_labels.exists():
        print("Labels directory not found")
        return
    
    class_counts = {}
    total_objects = 0
    
    for label_file in yolo_labels.glob("*.txt"):
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    cls = int(parts[0])
                    class_counts[cls] = class_counts.get(cls, 0) + 1
                    total_objects += 1
    
    print(f"\nTotal objects annotated: {total_objects}")
    print("Class distribution:")
    for cls in sorted(class_counts.keys()):
        pct = class_counts[cls] / total_objects * 100
        print(f"   Class {cls}: {class_counts[cls]} ({pct:.1f}%)")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Prepare HIT-UAV Dataset")
    parser.add_argument("--analyze", action="store_true", help="Analyze label distribution")
    parser.add_argument("--hituav-dir", type=str, default=str(HITUAV_DIR),
                       help="Path to HIT-UAV dataset")
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR),
                       help="Output directory for prepared dataset")
    
    args = parser.parse_args()
    
    HITUAV_DIR = Path(args.hituav_dir)
    OUTPUT_DIR = Path(args.output_dir)
    
    if args.analyze:
        analyze_labels()
    else:
        prepare_hituav_dataset()
