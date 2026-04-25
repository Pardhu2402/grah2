#!/usr/bin/env python3
"""
Dataset Download Helper
========================
Downloads drone detection datasets from Roboflow or Kaggle.
"""

import os
import sys
import requests
import zipfile
from pathlib import Path


def download_roboflow_dataset():
    """
    Download drone dataset from Roboflow.
    Requires API key from https://app.roboflow.com/settings/api
    """
    print("\n" + "="*60)
    print("📥 Roboflow Dataset Download")
    print("="*60)
    
    api_key = input("\nEnter your Roboflow API key (from https://app.roboflow.com/settings/api): ").strip()
    
    if not api_key:
        print("❌ API key required")
        return
    
    try:
        from roboflow import Roboflow
    except ImportError:
        print("Installing roboflow package...")
        os.system("pip install roboflow")
        from roboflow import Roboflow
    
    print("\n📦 Available drone datasets on Roboflow:")
    print("  1. drone-detection (by 'yolo') - 2000+ images")
    print("  2. drone-dataset (thermal images)")
    print("  3. uav-detection (military drones)")
    print("  4. Custom URL")
    
    choice = input("\nSelect dataset (1-4): ").strip()
    
    # Predefined datasets
    datasets = {
        "1": ("yolo-tcx6q", "drone-detection", 1),
        "2": ("drone-z2vqa", "drone-dataset", 1),
        "3": ("uav-d0ybp", "uav-detection", 1),
    }
    
    output_dir = "data/drone_dataset"
    
    try:
        rf = Roboflow(api_key=api_key)
        
        if choice in datasets:
            workspace, project, version = datasets[choice]
        else:
            workspace = input("Enter workspace name: ").strip()
            project = input("Enter project name: ").strip()
            version = int(input("Enter version number: ").strip())
        
        print(f"\n📥 Downloading {project} v{version}...")
        project = rf.workspace(workspace).project(project)
        dataset = project.version(version).download("yolov5", location=output_dir)
        
        print(f"\n✅ Dataset downloaded to: {output_dir}")
        
        # Show dataset info
        train_images = Path(output_dir) / "train" / "images"
        valid_images = Path(output_dir) / "valid" / "images"
        
        train_count = len(list(train_images.glob("*"))) if train_images.exists() else 0
        valid_count = len(list(valid_images.glob("*"))) if valid_images.exists() else 0
        
        print(f"   Training images: {train_count}")
        print(f"   Validation images: {valid_count}")
        
    except Exception as e:
        print(f"\n❌ Error downloading dataset: {e}")
        print("\nTrying manual setup...")
        setup_manual_dataset()


def setup_manual_dataset():
    """
    Set up dataset directory structure for manual image addition.
    """
    output_dir = Path("data/drone_dataset")
    
    # Create directory structure
    dirs = [
        output_dir / "train" / "images",
        output_dir / "train" / "labels",
        output_dir / "valid" / "images",
        output_dir / "valid" / "labels",
    ]
    
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*60)
    print("📁 Dataset Directory Structure Created")
    print("="*60)
    print(f"""
Your dataset folder is ready at: {output_dir.absolute()}

Directory structure:
{output_dir}/
├── train/
│   ├── images/    ← Put training drone images here (.jpg, .png)
│   └── labels/    ← Put YOLO format labels here (.txt)
├── valid/
│   ├── images/    ← Put validation drone images here
│   └── labels/    ← Put validation labels here

YOLO Label Format (one .txt per image with same name):
Each line: class_id center_x center_y width height

Example label file (drone.txt):
0 0.45 0.52 0.12 0.08

Where:
  - class_id: 0 for drone
  - center_x, center_y: normalized center (0-1)
  - width, height: normalized size (0-1)

LABELING TOOLS:
  - LabelImg: pip install labelImg
  - CVAT: https://cvat.ai (free online)
  - Roboflow: https://roboflow.com (free tier)
""")
    
    # Create a sample label file
    sample_label = output_dir / "LABEL_FORMAT_EXAMPLE.txt"
    with open(sample_label, "w") as f:
        f.write("""# Example YOLO label format
# One object per line: class_id center_x center_y width height
# Values are normalized (0-1)

# Example: A drone at center of image, 10% width, 8% height
0 0.50 0.50 0.10 0.08

# Multiple drones in one image:
0 0.25 0.30 0.08 0.06
0 0.75 0.60 0.12 0.10
""")
    
    print(f"📝 Example label format saved to: {sample_label}")


def download_from_url():
    """Download dataset from a direct URL."""
    print("\n" + "="*60)
    print("📥 Download from URL")
    print("="*60)
    
    url = input("\nEnter dataset URL (.zip file): ").strip()
    
    if not url:
        print("❌ URL required")
        return
    
    output_dir = Path("data/drone_dataset")
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / "dataset.zip"
    
    print(f"📥 Downloading from {url}...")
    
    try:
        response = requests.get(url, stream=True)
        total_size = int(response.headers.get("content-length", 0))
        
        with open(zip_path, "wb") as f:
            downloaded = 0
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size:
                        percent = downloaded * 100 / total_size
                        print(f"\r  Progress: {percent:.1f}%", end="")
        
        print(f"\n📦 Extracting...")
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(output_dir)
        
        # Remove zip file
        zip_path.unlink()
        
        print(f"✅ Dataset extracted to: {output_dir}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")


def main():
    print("\n" + "="*60)
    print("🎯 Drone Detection Dataset Setup")
    print("="*60)
    print("""
Options:
  1. Download from Roboflow (requires free API key)
  2. Download from URL
  3. Setup empty dataset (add your own images)
  4. Exit
""")
    
    choice = input("Select option (1-4): ").strip()
    
    if choice == "1":
        download_roboflow_dataset()
    elif choice == "2":
        download_from_url()
    elif choice == "3":
        setup_manual_dataset()
    elif choice == "4":
        print("Goodbye!")
        return
    else:
        print("Invalid choice")
        return
    
    print("\n" + "="*60)
    print("Next Steps:")
    print("="*60)
    print("""
1. Make sure you have images in data/drone_dataset/train/images/
2. Make sure you have labels in data/drone_dataset/train/labels/
3. Run training:
   
   python3 train_detector.py --epochs 50 --device mps
   
4. After training, the model will be saved to:
   - models/drone_detector_best.pth
   - models/drone_detector.onnx
""")


if __name__ == "__main__":
    main()
