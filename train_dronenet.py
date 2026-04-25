#!/usr/bin/env python3
"""
DroneNet Training Script
=========================
Train the custom DroneNet model on drone detection datasets.

Usage:
    python3 train_dronenet.py --data-dir data/drone_dataset --epochs 100
"""

import os
import sys
import json
import random
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Optional

import numpy as np
import cv2
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))
from src.models.dronenet import DroneNet, get_model_info, export_to_onnx


# ============================================================
# Dataset
# ============================================================

class DroneDataset(Dataset):
    """
    Drone detection dataset loader.
    Supports YOLO format annotations.
    """
    
    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        img_size: int = 320,
        augment: bool = True,
    ):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.img_size = img_size
        self.augment = augment
        
        # Find all images
        self.image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            self.image_files.extend(list(self.images_dir.glob(ext)))
        
        print(f"   Found {len(self.image_files)} images in {images_dir}")
        
        # Augmentation transforms
        self.color_jitter = transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.1,
            hue=0.1,
        )
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.image_files[idx]
        image = cv2.imread(str(img_path))
        
        if image is None:
            # Return empty sample
            return torch.zeros(3, self.img_size, self.img_size), {"boxes": torch.zeros(0, 4)}
        
        orig_h, orig_w = image.shape[:2]
        
        # Load labels (YOLO format)
        label_path = self.labels_dir / (img_path.stem + ".txt")
        boxes = []
        
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        # YOLO format: class cx cy w h (normalized)
                        cls_id = int(parts[0])
                        cx, cy, w, h = map(float, parts[1:5])
                        
                        # Convert to pixel coordinates
                        x1 = (cx - w/2) * orig_w
                        y1 = (cy - h/2) * orig_h
                        x2 = (cx + w/2) * orig_w
                        y2 = (cy + h/2) * orig_h
                        
                        boxes.append([x1, y1, x2, y2])
        
        # Resize image
        image = cv2.resize(image, (self.img_size, self.img_size))
        
        # Scale boxes
        scale_x = self.img_size / orig_w
        scale_y = self.img_size / orig_h
        
        if boxes:
            boxes = np.array(boxes)
            boxes[:, [0, 2]] *= scale_x
            boxes[:, [1, 3]] *= scale_y
        else:
            boxes = np.zeros((0, 4))
        
        # Augmentation
        if self.augment and random.random() > 0.5:
            # Horizontal flip
            image = cv2.flip(image, 1)
            if len(boxes) > 0:
                boxes[:, [0, 2]] = self.img_size - boxes[:, [2, 0]]
        
        # Convert to tensor
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)
        
        # Apply color augmentation
        if self.augment:
            image = self.color_jitter(image)
        
        boxes = torch.tensor(boxes, dtype=torch.float32)
        
        target = {
            "boxes": boxes,
            "labels": torch.zeros(len(boxes), dtype=torch.long),  # All drones = class 0
        }
        
        return image, target


def collate_fn(batch):
    """Custom collate for variable-length targets."""
    images = []
    targets = []
    
    for img, target in batch:
        images.append(img)
        targets.append(target)
    
    images = torch.stack(images, dim=0)
    return images, targets


# ============================================================
# Training Loop
# ============================================================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    device: str,
    epoch: int,
) -> Dict[str, float]:
    """Train for one epoch."""
    
    model.train()
    total_loss = 0.0
    total_heatmap_loss = 0.0
    total_offset_loss = 0.0
    total_size_loss = 0.0
    num_batches = 0
    
    for batch_idx, (images, targets) in enumerate(loader):
        images = images.to(device)
        
        # Move target boxes to device
        for t in targets:
            t["boxes"] = t["boxes"].to(device)
        
        optimizer.zero_grad()
        
        # Forward
        outputs = model(images)
        
        # Compute loss
        losses = model.compute_loss(outputs, targets)
        
        loss = losses["total"]
        
        # Backward
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        
        optimizer.step()
        
        total_loss += losses["total"].item()
        total_heatmap_loss += losses["heatmap"].item()
        total_offset_loss += losses["offset"].item()
        total_size_loss += losses["size"].item()
        num_batches += 1
        
        # Print progress
        if (batch_idx + 1) % 10 == 0 or batch_idx == 0:
            print(f"   Batch {batch_idx+1}/{len(loader)} - "
                  f"Loss: {loss.item():.4f}")
    
    return {
        "loss": total_loss / num_batches,
        "heatmap_loss": total_heatmap_loss / num_batches,
        "offset_loss": total_offset_loss / num_batches,
        "size_loss": total_size_loss / num_batches,
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    device: str,
) -> Dict[str, float]:
    """Validate the model."""
    
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    for images, targets in loader:
        images = images.to(device)
        
        for t in targets:
            t["boxes"] = t["boxes"].to(device)
        
        outputs = model(images)
        losses = model.compute_loss(outputs, targets)
        
        total_loss += losses["total"].item()
        num_batches += 1
    
    return {
        "val_loss": total_loss / max(num_batches, 1),
    }


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    epochs: int,
    lr: float,
    device: str,
    save_dir: str,
) -> Dict:
    """Full training loop."""
    
    model = model.to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0001)
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.01
    )
    
    best_val_loss = float('inf')
    history = {"train_loss": [], "val_loss": [], "lr": []}
    
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"🚀 Starting Training")
    print(f"{'='*60}")
    print(f"   Device: {device}")
    print(f"   Epochs: {epochs}")
    print(f"   Learning rate: {lr}")
    print(f"   Training samples: {len(train_loader.dataset)}")
    if val_loader:
        print(f"   Validation samples: {len(val_loader.dataset)}")
    print()
    
    for epoch in range(epochs):
        print(f"\n📅 Epoch {epoch+1}/{epochs}")
        print("-" * 40)
        
        # Train
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, device, epoch
        )
        
        history["train_loss"].append(train_metrics["loss"])
        history["lr"].append(scheduler.get_last_lr()[0])
        
        print(f"   Train Loss: {train_metrics['loss']:.4f}")
        print(f"   - Heatmap: {train_metrics['heatmap_loss']:.4f}")
        print(f"   - Offset: {train_metrics['offset_loss']:.4f}")
        print(f"   - Size: {train_metrics['size_loss']:.4f}")
        
        # Validate
        val_loss = 0.0
        if val_loader and len(val_loader) > 0:
            val_metrics = validate(model, val_loader, device)
            val_loss = val_metrics["val_loss"]
            history["val_loss"].append(val_loss)
            print(f"   Val Loss: {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': val_loss,
            }, save_path / "dronenet_best.pth")
            print(f"   ✓ Saved best model!")
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': train_metrics["loss"],
            }, save_path / f"dronenet_epoch_{epoch+1}.pth")
        
        scheduler.step()
    
    # Save final model
    torch.save({
        'epoch': epochs,
        'model_state_dict': model.state_dict(),
        'loss': train_metrics["loss"],
    }, save_path / "dronenet_final.pth")
    
    # Save history
    with open(save_path / "training_history.json", 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"✅ Training Complete!")
    print(f"{'='*60}")
    print(f"   Best validation loss: {best_val_loss:.4f}")
    print(f"   Models saved to: {save_path}")
    
    return history


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Train DroneNet")
    
    parser.add_argument("--data-dir", type=str, default="data/drone_dataset",
                       help="Dataset directory")
    parser.add_argument("--epochs", type=int, default=100,
                       help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16,
                       help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001,
                       help="Learning rate")
    parser.add_argument("--img-size", type=int, default=320,
                       help="Input image size")
    parser.add_argument("--device", type=str, default="mps",
                       help="Device (mps, cuda, cpu)")
    parser.add_argument("--save-dir", type=str, default="models",
                       help="Model save directory")
    parser.add_argument("--resume", type=str, default=None,
                       help="Resume from checkpoint")
    parser.add_argument("--export-onnx", action="store_true",
                       help="Export to ONNX after training")
    
    args = parser.parse_args()
    
    # Set device
    if args.device == "mps" and not torch.backends.mps.is_available():
        print("⚠️  MPS not available, using CPU")
        args.device = "cpu"
    elif args.device == "cuda" and not torch.cuda.is_available():
        print("⚠️  CUDA not available, using CPU")
        args.device = "cpu"
    
    # Check dataset
    data_dir = Path(args.data_dir)
    train_images = data_dir / "train" / "images"
    train_labels = data_dir / "train" / "labels"
    valid_images = data_dir / "valid" / "images"
    valid_labels = data_dir / "valid" / "labels"
    
    if not train_images.exists():
        print(f"\n❌ Dataset not found at: {args.data_dir}")
        print("\nPlease run download_dataset.py first to set up the dataset.")
        print("Or create the following structure:")
        print(f"  {data_dir}/")
        print(f"  ├── train/")
        print(f"  │   ├── images/  (drone images)")
        print(f"  │   └── labels/  (YOLO format txt)")
        print(f"  └── valid/")
        print(f"      ├── images/")
        print(f"      └── labels/")
        return
    
    # Create datasets
    print("\n📦 Loading datasets...")
    
    train_dataset = DroneDataset(
        images_dir=str(train_images),
        labels_dir=str(train_labels),
        img_size=args.img_size,
        augment=True,
    )
    
    val_dataset = None
    val_loader = None
    if valid_images.exists():
        val_dataset = DroneDataset(
            images_dir=str(valid_images),
            labels_dir=str(valid_labels),
            img_size=args.img_size,
            augment=False,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0,
        )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
    )
    
    # Create model
    print("\n🔧 Creating DroneNet model...")
    model = DroneNet(num_classes=1, img_size=args.img_size)
    
    info = get_model_info(model)
    print(f"   Parameters: {info['total_parameters']:,}")
    print(f"   Size: {info['model_size_mb']:.2f} MB")
    
    # Resume from checkpoint
    if args.resume:
        print(f"\n📂 Loading checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=args.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"   Resumed from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Train
    history = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        lr=args.lr,
        device=args.device,
        save_dir=args.save_dir,
    )
    
    # Export to ONNX
    if args.export_onnx:
        print("\n📤 Exporting to ONNX...")
        onnx_path = Path(args.save_dir) / "dronenet.onnx"
        export_to_onnx(model, str(onnx_path), args.img_size)
    
    print("\n🎉 Done!")


if __name__ == "__main__":
    main()
