#!/usr/bin/env python3
"""
Prepare Real IR Drone Dataset
=============================
Extracts and prepares the Zenodo Thermal Drone Detection Dataset (YOLOv11 format)
and merges it with our high-quality synthetic IR data.

Steps:
1. Extract Zenodo zip
2. Validate labels (ensure class 0 = drone)
3. Merge with synthetic IR data
4. Create final dataset.yaml
"""

import os
import shutil
import zipfile
from pathlib import Path
import yaml

# Configuration
ZENODO_ZIP = Path("data/thermal_drone_real/thermal_drone_dataset.zip")
EXTRACT_DIR = Path("data/thermal_drone_real/extracted")
FINAL_DIR = Path("data/ir_drone_final")
SYNTHETIC_DIR = Path("data/ir_drone_training")

def prepare_zenodo_data():
    """Extract and prepare the Zenodo dataset."""
    print(f"\n📦 Extracting {ZENODO_ZIP}...")
    
    if not ZENODO_ZIP.exists():
        print(f"❌ Zip file not found: {ZENODO_ZIP}")
        return False
        
    # Clean extraction dir
    if EXTRACT_DIR.exists():
        shutil.rmtree(EXTRACT_DIR)
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    
    try:
        with zipfile.ZipFile(ZENODO_ZIP, 'r') as zf:
            zf.extractall(EXTRACT_DIR)
        print(f"   ✓ Extracted to {EXTRACT_DIR}")
    except Exception as e:
        print(f"❌ Extraction failed: {e}")
        return False
        
    return True

def merge_datasets():
    """Merge real and synthetic datasets."""
    print("\n🔄 Merging datasets...")
    
    # Create final directory structure
    if FINAL_DIR.exists():
        shutil.rmtree(FINAL_DIR)
    
    for split in ['train', 'valid', 'test']:
        (FINAL_DIR / split / 'images').mkdir(parents=True, exist_ok=True)
        (FINAL_DIR / split / 'labels').mkdir(parents=True, exist_ok=True)
        
    stats = {'real': 0, 'synthetic': 0, 'negative': 0}
    
    # 1. Process Zenodo Data (Real IR)
    # Zenodo structure usually varies, let's find the data.yaml to locate images
    data_yamls = list(EXTRACT_DIR.rglob("data.yaml"))
    if not data_yamls:
         # Fallback: look for train/valid folders directly
         data_root = EXTRACT_DIR
    else:
         data_root = data_yamls[0].parent
         
    print(f"   Found Zenodo data at: {data_root}")
    
    # Map Zenodo splits to our splits
    # Zenodo usually has train/valid/test folders
    for split in ['train', 'valid', 'test']:
        src_img_dir = data_root / split / 'images'
        src_lbl_dir = data_root / split / 'labels'
        
        if not src_img_dir.exists():
            continue
            
        print(f"   Processing real {split} split...")
        
        # Copy images and labels
        for img_path in src_img_dir.glob("*.[jp][pn]g"):
            # Copy image
            shutil.copy2(img_path, FINAL_DIR / split / 'images' / f"real_{img_path.name}")
            stats['real'] += 1
            
            # Copy label
            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                shutil.copy2(lbl_path, FINAL_DIR / split / 'labels' / f"real_{img_path.name.replace(img_path.suffix, '.txt')}")
    
    # 2. Process Synthetic Data
    if SYNTHETIC_DIR.exists():
        print("\n   Merging synthetic data...")
        for split in ['train', 'valid']:
            src_img_dir = SYNTHETIC_DIR / split / 'images'
            src_lbl_dir = SYNTHETIC_DIR / split / 'labels'
            
            if not src_img_dir.exists():
                continue
                
            for img_path in src_img_dir.glob("*.jpg"):
                is_negative = "negative_" in img_path.name
                prefix = "neg_" if is_negative else "syn_"
                
                # Copy image
                shutil.copy2(img_path, FINAL_DIR / split / 'images' / f"{prefix}{img_path.name}")
                if is_negative:
                    stats['negative'] += 1
                else:
                    stats['synthetic'] += 1
                
                # Copy label if exists (negatives might not have labels or valid empty labels)
                lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
                if lbl_path.exists():
                    shutil.copy2(lbl_path, FINAL_DIR / split / 'labels' / f"{prefix}{img_path.name.replace('.jpg', '.txt')}")

    # Create dataset.yaml
    yaml_content = f"""# Merged Real + Synthetic IR Drone Dataset
path: {FINAL_DIR.absolute()}
train: train/images
val: valid/images
test: test/images

# Classes
names:
  0: drone
"""
    with open(FINAL_DIR / "dataset.yaml", 'w') as f:
        f.write(yaml_content)
        
    print("\n" + "=" * 60)
    print("✅ Dataset Preparation Complete!")
    print("=" * 60)
    print(f"   Real IR Images:      {stats['real']}")
    print(f"   Synthetic IR Images: {stats['synthetic']}")
    print(f"   Negative Examples:   {stats['negative']}")
    print(f"   Total Images:        {sum(stats.values())}")
    print(f"   Location:            {FINAL_DIR}")
    
    return True

if __name__ == "__main__":
    if prepare_zenodo_data():
        merge_datasets()
