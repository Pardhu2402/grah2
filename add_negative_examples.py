#!/usr/bin/env python3
"""
Add Negative Examples to Training Data
=======================================
Creates training samples with NO drones (empty labels) to teach the model
what is NOT a drone - including birds, clouds, hands, etc.
"""

import cv2
import numpy as np
import random
from pathlib import Path
import shutil

def create_negative_samples():
    """Create negative training samples (images with no drones)."""
    
    data_dir = Path("data/drone_dataset")
    train_images = data_dir / "train" / "images"
    train_labels = data_dir / "train" / "labels"
    
    # Ensure directories exist
    train_images.mkdir(parents=True, exist_ok=True)
    train_labels.mkdir(parents=True, exist_ok=True)
    
    # Count existing images
    existing = list(train_images.glob("*.jpg"))
    print(f"Existing training images: {len(existing)}")
    
    # Generate synthetic negative examples
    print("\nGenerating negative examples (images with NO drones)...")
    
    negative_count = 0
    
    # 1. Sky/cloud backgrounds (no drones)
    print("  Creating sky backgrounds...")
    for i in range(200):
        img = np.zeros((416, 416, 3), dtype=np.uint8)
        
        # Blue sky gradient
        for y in range(416):
            blue = int(200 + (y / 416) * 55)
            img[y, :] = [blue, int(blue * 0.7), int(blue * 0.4)]
        
        # Add random clouds
        for _ in range(random.randint(2, 6)):
            cx = random.randint(50, 366)
            cy = random.randint(50, 200)
            rx = random.randint(30, 100)
            ry = random.randint(15, 40)
            cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, (255, 255, 255), -1)
        
        # Save image with EMPTY label
        img_path = train_images / f"negative_sky_{i:04d}.jpg"
        cv2.imwrite(str(img_path), img)
        
        # Empty label file (no objects)
        label_path = train_labels / f"negative_sky_{i:04d}.txt"
        label_path.write_text("")
        negative_count += 1
    
    # 2. Bird-like shapes (NOT drones)
    print("  Creating bird-like shapes...")
    for i in range(200):
        img = np.zeros((416, 416, 3), dtype=np.uint8)
        
        # Sky background
        for y in range(416):
            blue = int(180 + (y / 416) * 50)
            img[y, :] = [blue, int(blue * 0.75), int(blue * 0.5)]
        
        # Add bird-like shape (V-shape, different from drone)
        cx, cy = random.randint(100, 316), random.randint(100, 316)
        size = random.randint(20, 60)
        
        # V-shaped bird
        pts = np.array([
            [cx - size, cy + random.randint(-5, 5)],
            [cx, cy - size // 3],
            [cx + size, cy + random.randint(-5, 5)]
        ], np.int32)
        cv2.polylines(img, [pts], False, (50, 50, 50), 2)
        
        # Save with EMPTY label (bird is NOT a drone)
        img_path = train_images / f"negative_bird_{i:04d}.jpg"
        cv2.imwrite(str(img_path), img)
        label_path = train_labels / f"negative_bird_{i:04d}.txt"
        label_path.write_text("")
        negative_count += 1
    
    # 3. Hand-like shapes (NOT drones)
    print("  Creating hand/person silhouettes...")
    for i in range(200):
        img = np.zeros((416, 416, 3), dtype=np.uint8)
        
        # Nature background
        for y in range(416):
            green = int(100 + (y / 416) * 50)
            img[y, :] = [int(green * 0.3), green, int(green * 0.4)]
        
        # Hand/person blob at edge
        x = random.choice([0, 350])
        y = random.randint(150, 350)
        cv2.ellipse(img, (x, y), (80, 120), 0, 0, 360, (80, 60, 50), -1)
        
        # Save with EMPTY label
        img_path = train_images / f"negative_hand_{i:04d}.jpg"
        cv2.imwrite(str(img_path), img)
        label_path = train_labels / f"negative_hand_{i:04d}.txt"
        label_path.write_text("")
        negative_count += 1
    
    # 4. Random noise/texture (NOT drones)
    print("  Creating noise/texture backgrounds...")
    for i in range(200):
        img = np.random.randint(100, 200, (416, 416, 3), dtype=np.uint8)
        
        # Random blobs
        for _ in range(random.randint(3, 8)):
            cx = random.randint(50, 366)
            cy = random.randint(50, 366)
            r = random.randint(10, 50)
            color = tuple([random.randint(50, 200) for _ in range(3)])
            cv2.circle(img, (cx, cy), r, color, -1)
        
        # Save with EMPTY label
        img_path = train_images / f"negative_noise_{i:04d}.jpg"
        cv2.imwrite(str(img_path), img)
        label_path = train_labels / f"negative_noise_{i:04d}.txt"
        label_path.write_text("")
        negative_count += 1
    
    # 5. Tree/foliage backgrounds (NOT drones)
    print("  Creating tree/nature backgrounds...")
    for i in range(200):
        img = np.zeros((416, 416, 3), dtype=np.uint8)
        
        # Green foliage
        for y in range(416):
            for x in range(416):
                g = random.randint(60, 150)
                img[y, x] = [int(g * 0.3), g, int(g * 0.4)]
        
        # Add darker patches (leaves)
        for _ in range(50):
            cx = random.randint(0, 416)
            cy = random.randint(0, 416)
            r = random.randint(5, 20)
            g = random.randint(40, 100)
            cv2.circle(img, (cx, cy), r, (int(g*0.2), g, int(g*0.3)), -1)
        
        img_path = train_images / f"negative_tree_{i:04d}.jpg"
        cv2.imwrite(str(img_path), img)
        label_path = train_labels / f"negative_tree_{i:04d}.txt"
        label_path.write_text("")
        negative_count += 1
    
    print(f"\n✅ Created {negative_count} negative examples")
    print(f"   Total training images now: {len(list(train_images.glob('*.jpg')))}")
    print("\nNegative examples teach the model what is NOT a drone:")
    print("  - Sky/clouds: Empty sky should not trigger detection")
    print("  - Birds: V-shaped flying objects are not drones")
    print("  - Hands/people: Skin-colored blobs are not drones")
    print("  - Noise/texture: Random patterns are not drones")
    print("  - Trees/foliage: Nature backgrounds are not drones")

if __name__ == "__main__":
    create_negative_samples()
