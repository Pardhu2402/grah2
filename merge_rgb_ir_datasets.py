#!/usr/bin/env python3
"""
Merge RGB and Grayscale IR datasets for mixed training.
This allows the model to learn both RGB and IR drone detection.
"""

import shutil
from pathlib import Path
from tqdm import tqdm

def merge_datasets():
    """
    Merge RGB and IR datasets into a single mixed training set.
    """
    base_dir = Path('data/drone_dataset')
    
    # Source directories
    rgb_images = base_dir / 'train' / 'images'
    rgb_labels = base_dir / 'train' / 'labels'
    ir_images = base_dir / 'train_ir' / 'images'
    ir_labels = base_dir / 'train_ir' / 'labels'
    
    # Output directory for mixed dataset
    mixed_images = base_dir / 'train_mixed' / 'images'
    mixed_labels = base_dir / 'train_mixed' / 'labels'
    
    # Create output directories
    mixed_images.mkdir(parents=True, exist_ok=True)
    mixed_labels.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Merging RGB + Grayscale IR Datasets")
    print("=" * 60)
    print()
    
    total_copied = 0
    
    # Copy RGB images (prefix with 'rgb_')
    print("📦 Copying RGB images...")
    rgb_image_files = list(rgb_images.glob('*.jpg')) + list(rgb_images.glob('*.png'))
    for img in tqdm(rgb_image_files, desc="RGB images"):
        # Copy image with 'rgb_' prefix
        dest_img = mixed_images / f"rgb_{img.name}"
        shutil.copy(img, dest_img)
        
        # Copy label
        label = rgb_labels / img.with_suffix('.txt').name
        if label.exists():
            dest_label = mixed_labels / f"rgb_{label.name}"
            shutil.copy(label, dest_label)
        
        total_copied += 1
    
    print(f"   ✓ Copied {len(rgb_image_files)} RGB images")
    print()
    
    # Copy IR images (prefix with 'ir_')
    print("📦 Copying Grayscale IR images...")
    ir_image_files = list(ir_images.glob('*.jpg')) + list(ir_images.glob('*.png'))
    for img in tqdm(ir_image_files, desc="IR images"):
        # Copy image with 'ir_' prefix
        dest_img = mixed_images / f"ir_{img.name}"
        shutil.copy(img, dest_img)
        
        # Copy label
        label = ir_labels / img.with_suffix('.txt').name
        if label.exists():
            dest_label = mixed_labels / f"ir_{label.name}"
            shutil.copy(label, dest_label)
        
        total_copied += 1
    
    print(f"   ✓ Copied {len(ir_image_files)} IR images")
    print()
    
    print("=" * 60)
    print("✅ Dataset Merge Complete!")
    print("=" * 60)
    print(f"   Total images: {total_copied}")
    print(f"   - RGB: {len(rgb_image_files)}")
    print(f"   - IR (grayscale): {len(ir_image_files)}")
    print(f"   Mixed dataset: {mixed_images}")
    print()
    
    return True

if __name__ == "__main__":
    success = merge_datasets()
    
    if success:
        print("📋 Next Steps:")
        print("   1. Update training to use mixed dataset")
        print("   2. Retrain DroneNet for 50 epochs")
        print("   3. Test on both RGB and IR images")
