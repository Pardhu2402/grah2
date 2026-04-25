#!/usr/bin/env python3
"""
Convert RGB drone dataset to grayscale IR format.
This creates black & white IR-style training images to match the user's IR camera format.
"""

import cv2
import numpy as np
from pathlib import Path
import shutil
from tqdm import tqdm

def convert_to_ir_style(rgb_image):
    """
    Convert RGB image to grayscale IR style.
    Simulates black & white IR camera output.
    """
    # Convert to grayscale
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2GRAY)
    
    # Apply contrast enhancement (CLAHE) to simulate IR contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)
    
    # Convert back to 3-channel (BGR) for model compatibility
    # All channels will be identical (pure grayscale)
    ir_image = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    
    return ir_image

def create_grayscale_ir_dataset():
    """
    Convert existing RGB drone dataset to grayscale IR format.
    """
    # Paths
    base_dir = Path('data/drone_dataset')
    train_images = base_dir / 'train' / 'images'
    train_labels = base_dir / 'train' / 'labels'
    
    # Output directory
    ir_train_images = base_dir / 'train_ir' / 'images'
    ir_train_labels = base_dir / 'train_ir' / 'labels'
    
    # Create output directories
    ir_train_images.mkdir(parents=True, exist_ok=True)
    ir_train_labels.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Converting RGB Drone Dataset to Grayscale IR Format")
    print("=" * 60)
    print(f"Source: {train_images}")
    print(f"Output: {ir_train_images}")
    print()
    
    # Get all images
    image_files = list(train_images.glob('*.jpg')) + list(train_images.glob('*.png'))
    
    if not image_files:
        print("❌ No RGB images found in training set!")
        print(f"   Check: {train_images}")
        return False
    
    print(f"Found {len(image_files)} RGB images")
    print("Converting to grayscale IR format...")
    print()
    
    converted_count = 0
    
    for img_path in tqdm(image_files, desc="Converting images"):
        # Read RGB image
        rgb_img = cv2.imread(str(img_path))
        
        if rgb_img is None:
            print(f"⚠️  Failed to read: {img_path.name}")
            continue
        
        # Convert to IR style (grayscale)
        ir_img = convert_to_ir_style(rgb_img)
        
        # Save IR image
        output_path = ir_train_images / img_path.name
        cv2.imwrite(str(output_path), ir_img)
        
        # Copy corresponding label file
        label_file = train_labels / img_path.with_suffix('.txt').name
        if label_file.exists():
            target_label = ir_train_labels / label_file.name
            shutil.copy(label_file, target_label)
        
        converted_count += 1
    
    print()
    print("=" * 60)
    print("✅ Conversion Complete!")
    print("=" * 60)
    print(f"   Converted: {converted_count} images")
    print(f"   Saved to: {ir_train_images}")
    print()
    
    # Verify sample
    if converted_count > 0:
        sample_ir = cv2.imread(str(list(ir_train_images.glob('*.jpg'))[0]))
        if sample_ir is not None:
            # Check if truly grayscale (all channels identical)
            channels_same = np.allclose(sample_ir[:,:,0], sample_ir[:,:,1]) and \
                          np.allclose(sample_ir[:,:,1], sample_ir[:,:,2])
            print(f"   Format check: {'✓ Pure grayscale' if channels_same else '✗ Not pure grayscale'}")
    
    return True

if __name__ == "__main__":
    success = create_grayscale_ir_dataset()
    
    if success:
        print("\n📋 Next Steps:")
        print("   1. Merge RGB + IR datasets for mixed training")
        print("   2. Retrain model with both formats")
        print("   3. Test on your IR image (original.jpg)")
    else:
        print("\n❌ Conversion failed. Check the dataset path.")
