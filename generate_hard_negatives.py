#!/usr/bin/env python3
"""
Generate Hard Negative IR Data (Salt & Pepper Style)
=====================================================
Generates synthetic "hard negative" examples — objects that look like drones
in IR but aren't (birds, insects, planes, glare).

Output style: "Salt and Pepper" IR (High contrast grayscale with noise).

Categories:
1. Birds (Organic heat signature, irregular movement)
2. Insects (Small hot blobs, erratic)
3. Aircraft (Hot engines, linear motion)
4. Environment (Glare, clouds, trees)
"""

import cv2
import numpy as np
import os
from pathlib import Path
import random

OUTPUT_DIR = Path("data/ir_drone_final/train/images")
LABELS_DIR = Path("data/ir_drone_final/train/labels")

def create_salt_pepper_ir(shape=(512, 640), intensity=0.5):
    """Create a blank salt-and-pepper IR background."""
    img = np.zeros((shape[0], shape[1]), dtype=np.uint8)
    
    # 1. Background noise (sensor grain)
    noise = np.random.normal(128, 20, shape).astype(np.uint8)
    img = cv2.addWeighted(img, 0, noise, 1.0, 0)
    
    # 2. Salt and pepper noise
    prob = 0.05 * intensity
    thres = 1 - prob
    for i in range(shape[0]):
        for j in range(shape[1]):
            rdn = random.random()
            if rdn < prob:
                img[i][j] = 0
            elif rdn > thres:
                img[i][j] = 255
    return img

def add_synthetic_bird(img, pos, size):
    """Add a bird-like heat signature (organic, irregular)."""
    x, y = pos
    w, h = size, size // 2
    
    # Birds have a warmer core and cooler wings in IR
    # Draw core
    cv2.ellipse(img, (x, y), (w//2, h//2), 0, 0, 360, (200, 200, 200), -1)
    
    # Wings (cooler)
    cv2.ellipse(img, (x, y-h), (w, h//2), 15, 0, 360, (160, 160, 160), -1)
    
    # Blur to blend
    k = max(3, size//2 * 2 + 1)
    blur = cv2.GaussianBlur(img, (k, k), 0)
    return blur

def add_synthetic_insect(img, pos, size):
    """Add an insect-like heat signature (small intense dot)."""
    x, y = pos
    # Insects are small hot spots, often out of focus
    cv2.circle(img, (x, y), size, (255, 255, 255), -1)
    
    # Blur heavily (out of focus)
    k = max(3, size * 2 + 1)
    blur = cv2.GaussianBlur(img, (k, k), 0)
    return blur

def add_synthetic_plane(img, pos, size):
    """Add an airplane-like signature (hot engines, cold fuselage)."""
    x, y = pos
    w, h = size * 2, size // 2
    
    # Fuselage (metal, often cold/dark or similar to sky)
    cv2.rectangle(img, (x-w//2, y-h//2), (x+w//2, y+h//2), (100, 100, 100), -1)
    
    # Engines (HOT)
    cv2.circle(img, (x-w//4, y+h), size//2, (240, 240, 240), -1)
    cv2.circle(img, (x+w//4, y+h), size//2, (240, 240, 240), -1)
    
    return img

def generate_negatives(count=500):
    """Generate standardized negative examples."""
    print(f"Generating {count} synthetic hard negatives...")
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    for i in range(count):
        # Background
        img = create_salt_pepper_ir()
        
        # Add random objects (birds, insects, planes)
        # BUT DO NOT LABEL THEM (Negative examples)
        
        num_objs = random.randint(1, 5)
        for _ in range(num_objs):
            obj_type = random.choice(['bird', 'insect', 'plane'])
            x = random.randint(50, 590)
            y = random.randint(50, 460)
            
            if obj_type == 'bird':
                size = random.randint(10, 30)
                img = add_synthetic_bird(img, (x, y), size)
            elif obj_type == 'insect':
                size = random.randint(2, 5)
                img = add_synthetic_insect(img, (x, y), size)
            elif obj_type == 'plane':
                size = random.randint(20, 50)
                img = add_synthetic_plane(img, (x, y), size)
        
        # Add salt and pepper noise ON TOP of objects
        noise = np.random.normal(0, 10, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        # Save
        filename = f"neg_synthetic_{i:04d}.jpg"
        cv2.imwrite(str(OUTPUT_DIR / filename), img)
        
        # Ensure no label file exists for this image (it's a negative)
        label_file = LABELS_DIR / f"neg_synthetic_{i:04d}.txt"
        if label_file.exists():
            os.remove(label_file)
            
    print(f"✅ Generated {count} synthetic hard negatives in {OUTPUT_DIR}")

if __name__ == "__main__":
    generate_negatives(500)
