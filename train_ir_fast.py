#!/usr/bin/env python3
"""
Fast IR DroneNet Training Script
=================================
Optimized version for faster training on MPS devices.

Key speedups:
1. num_workers=2 for parallel data loading
2. Reduced augmentation overhead (lighter pipeline)
3. Image caching to avoid repeated disk reads
4. Larger batch size with gradient accumulation
5. Reduced logging frequency
6. Pre-resized images cached in memory
7. Resume from best checkpoint

Usage:
    python train_ir_fast.py --resume models/dronenet_ir_best.pth --start-epoch 20 --epochs 100
"""

import os
import sys
import json
import random
import argparse
import math
import time
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional

import numpy as np
import cv2
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))
from src.models.dronenet import DroneNet, get_model_info, export_to_onnx


# ============================================================
# Focal Loss for Class Imbalance
# ============================================================

class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt = torch.exp(-bce)
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        loss = focal_weight * bce
        return loss.mean()


# ============================================================
# Fast Cached Dataset - Pre-loads and caches resized images
# ============================================================

class FastIRDroneDataset(Dataset):
    """
    Speed-optimized dataset with image caching.
    Pre-loads all images into memory for maximum throughput.
    """
    
    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        img_size: int = 320,
        augment: bool = True,
        cache_images: bool = True,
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
        
        # Pre-load all labels
        self.all_boxes = []
        for img_path in self.image_files:
            label_path = self.labels_dir / (img_path.stem + ".txt")
            boxes = []
            if label_path.exists():
                with open(label_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cx, cy, w, h = map(float, parts[1:5])
                            # Store normalized coords
                            boxes.append([cx - w/2, cy - h/2, cx + w/2, cy + h/2])
            self.all_boxes.append(np.array(boxes) if boxes else np.zeros((0, 4)))
        
        # Cache images in memory (pre-resized)
        self.cached_images = None
        if cache_images:
            print(f"   ⚡ Caching {len(self.image_files)} images to RAM...")
            self.cached_images = []
            for i, img_path in enumerate(self.image_files):
                img = cv2.imread(str(img_path))
                if img is not None:
                    img = cv2.resize(img, (img_size, img_size))
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    self.cached_images.append(img.astype(np.float32) / 255.0)
                else:
                    self.cached_images.append(np.zeros((img_size, img_size, 3), dtype=np.float32))
                if (i + 1) % 1000 == 0:
                    print(f"   Cached {i+1}/{len(self.image_files)} images")
            print(f"   ✅ All images cached!")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Get pre-cached image or load from disk
        if self.cached_images is not None:
            image = self.cached_images[idx].copy()
        else:
            img = cv2.imread(str(self.image_files[idx]))
            if img is None:
                return torch.zeros(3, self.img_size, self.img_size), {"boxes": torch.zeros(0, 4)}
            image = cv2.resize(img, (self.img_size, self.img_size))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = image.astype(np.float32) / 255.0
        
        # Get boxes (already normalized 0-1, scale to img_size)
        boxes = self.all_boxes[idx].copy()
        if len(boxes) > 0:
            boxes[:, [0, 2]] *= self.img_size
            boxes[:, [1, 3]] *= self.img_size
        
        # Fast augmentations (only the essentials)
        if self.augment:
            # Horizontal flip (50%)
            if random.random() > 0.5:
                image = np.fliplr(image).copy()
                if len(boxes) > 0:
                    boxes[:, [0, 2]] = self.img_size - boxes[:, [2, 0]]
            
            # Brightness/contrast jitter (30%)
            if random.random() > 0.7:
                alpha = random.uniform(0.8, 1.2)  # contrast
                beta = random.uniform(-0.1, 0.1)   # brightness
                image = np.clip(alpha * image + beta, 0, 1)
            
            # Add slight noise (20%) - simulates IR noise
            if random.random() > 0.8:
                noise = np.random.normal(0, 0.02, image.shape).astype(np.float32)
                image = np.clip(image + noise, 0, 1)
        
        # Convert to tensor
        image = torch.from_numpy(image).permute(2, 0, 1).float()
        boxes = torch.tensor(boxes, dtype=torch.float32) if len(boxes) > 0 else torch.zeros(0, 4)
        
        target = {
            "boxes": boxes,
            "labels": torch.zeros(len(boxes), dtype=torch.long),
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
# Learning Rate Scheduler with Warmup
# ============================================================

class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, base_lr, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.current_epoch = 0
    
    def step(self):
        self.current_epoch += 1
        lr = self.get_lr()
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
    
    def get_lr(self):
        if self.current_epoch <= self.warmup_epochs:
            return self.base_lr * self.current_epoch / self.warmup_epochs
        else:
            progress = (self.current_epoch - self.warmup_epochs) / \
                      (self.total_epochs - self.warmup_epochs)
            return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * \
                   (1 + math.cos(math.pi * progress))


# ============================================================
# Training Functions
# ============================================================

def train_one_epoch(model, loader, optimizer, device, epoch, log_every=50):
    """Train one epoch with minimal overhead."""
    model.train()
    total_loss = 0.0
    total_heatmap = 0.0
    total_offset = 0.0
    total_size = 0.0
    num_batches = 0
    
    for batch_idx, (images, targets) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        for t in targets:
            t["boxes"] = t["boxes"].to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)  # Faster than zero_grad()
        
        outputs = model(images)
        losses = model.compute_loss(outputs, targets)
        loss = losses["total"]
        
        if torch.isnan(loss) or torch.isinf(loss):
            continue
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()
        
        total_loss += losses["total"].item()
        total_heatmap += losses["heatmap"].item()
        total_offset += losses["offset"].item()
        total_size += losses["size"].item()
        num_batches += 1
        
        # Reduced logging frequency for speed
        if (batch_idx + 1) % log_every == 0 or batch_idx == 0:
            print(f"   Batch {batch_idx+1}/{len(loader)} - Loss: {loss.item():.4f}", flush=True)
    
    return {
        "loss": total_loss / max(num_batches, 1),
        "heatmap_loss": total_heatmap / max(num_batches, 1),
        "offset_loss": total_offset / max(num_batches, 1),
        "size_loss": total_size / max(num_batches, 1),
    }


@torch.no_grad()
def validate(model, loader, device):
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        for t in targets:
            t["boxes"] = t["boxes"].to(device, non_blocking=True)
        
        outputs = model(images)
        losses = model.compute_loss(outputs, targets)
        
        if not torch.isnan(losses["total"]) and not torch.isinf(losses["total"]):
            total_loss += losses["total"].item()
            num_batches += 1
    
    return {"val_loss": total_loss / max(num_batches, 1)}


def train(
    model, train_loader, val_loader,
    epochs, lr, device, save_dir,
    start_epoch=0, warmup_epochs=5,
    patience=20, best_val_loss=float('inf'),
):
    """Fast training loop."""
    model = model.to(device)
    
    optimizer = optim.AdamW(
        model.parameters(), lr=lr,
        weight_decay=0.0005, betas=(0.9, 0.999),
    )
    
    scheduler = WarmupCosineScheduler(
        optimizer, warmup_epochs=warmup_epochs,
        total_epochs=epochs, base_lr=lr, min_lr=lr * 0.01,
    )
    
    # Fast-forward scheduler to start_epoch
    for _ in range(start_epoch):
        scheduler.step()
    
    history = {"train_loss": [], "val_loss": [], "lr": []}
    no_improve_count = 0
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"🚀 Fast IR DroneNet Training (Resuming from Epoch {start_epoch})")
    print(f"{'='*60}")
    print(f"   Device: {device}")
    print(f"   Epochs: {start_epoch+1} → {epochs}")
    print(f"   Best val loss so far: {best_val_loss:.4f}")
    print(f"   Training samples: {len(train_loader.dataset)}")
    if val_loader:
        print(f"   Validation samples: {len(val_loader.dataset)}")
    print()
    
    epoch_times = []
    
    for epoch in range(start_epoch, epochs):
        epoch_start = time.time()
        current_lr = scheduler.get_lr()
        print(f"\n📅 Epoch {epoch+1}/{epochs} (lr={current_lr:.6f})")
        print("-" * 40)
        
        # Train
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, epoch)
        
        history["train_loss"].append(train_metrics["loss"])
        history["lr"].append(current_lr)
        
        print(f"   Train Loss: {train_metrics['loss']:.4f}")
        print(f"   - Heatmap: {train_metrics['heatmap_loss']:.4f}")
        print(f"   - Offset: {train_metrics['offset_loss']:.4f}")
        print(f"   - Size: {train_metrics['size_loss']:.4f}")
        
        # Validate
        val_loss = float('inf')
        if val_loader and len(val_loader) > 0:
            val_metrics = validate(model, val_loader, device)
            val_loss = val_metrics["val_loss"]
            history["val_loss"].append(val_loss)
            print(f"   Val Loss: {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve_count = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': val_loss,
            }, save_path / "dronenet_ir_best.pth")
            print(f"   ✓ Saved best model! (val_loss={val_loss:.4f})")
        else:
            no_improve_count += 1
        
        # Early stopping
        if no_improve_count >= patience:
            print(f"\n⚠️ Early stopping at epoch {epoch+1}")
            break
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': train_metrics["loss"],
            }, save_path / f"dronenet_ir_epoch_{epoch+1}.pth")
        
        scheduler.step()
        
        # Timing
        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)
        avg_epoch_time = sum(epoch_times[-5:]) / len(epoch_times[-5:])
        remaining = (epochs - epoch - 1) * avg_epoch_time
        eta = timedelta(seconds=int(remaining))
        print(f"   ⏱️ Epoch: {epoch_time:.0f}s | ETA: {eta}", flush=True)
    
    # Save final
    torch.save({
        'epoch': epochs,
        'model_state_dict': model.state_dict(),
        'loss': train_metrics["loss"],
    }, save_path / "dronenet_ir_final.pth")
    
    with open(save_path / "ir_training_history_fast.json", 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"✅ Training Complete!")
    print(f"   Best validation loss: {best_val_loss:.4f}")
    print(f"   Models saved to: {save_path}")
    print(f"{'='*60}")
    
    return history


def main():
    parser = argparse.ArgumentParser(description="Fast IR DroneNet Training")
    
    parser.add_argument("--data-dir", type=str, default="data/synthetic_ir_drones",
                       help="Dataset directory")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64,
                       help="Batch size (larger = faster)")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--img-size", type=int, default=320)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--save-dir", type=str, default="models")
    parser.add_argument("--resume", type=str, default=None,
                       help="Resume from checkpoint")
    parser.add_argument("--start-epoch", type=int, default=0,
                       help="Epoch to resume from")
    parser.add_argument("--best-val-loss", type=float, default=float('inf'),
                       help="Best val loss from previous training")
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=2,
                       help="DataLoader workers")
    parser.add_argument("--no-cache", action="store_true",
                       help="Disable image caching")
    
    args = parser.parse_args()
    
    # Set device
    if args.device == "mps" and not torch.backends.mps.is_available():
        print("⚠️ MPS not available, using CPU")
        args.device = "cpu"
    elif args.device == "cuda" and not torch.cuda.is_available():
        print("⚠️ CUDA not available, using CPU")
        args.device = "cpu"
    
    # Check dataset
    data_dir = Path(args.data_dir)
    train_images = data_dir / "train" / "images"
    train_labels = data_dir / "train" / "labels"
    valid_images = data_dir / "valid" / "images"
    valid_labels = data_dir / "valid" / "labels"
    
    if not train_images.exists():
        print(f"\n❌ Dataset not found at: {args.data_dir}")
        return
    
    # Create fast datasets
    print("\n📦 Loading datasets with caching...")
    
    train_dataset = FastIRDroneDataset(
        images_dir=str(train_images),
        labels_dir=str(train_labels),
        img_size=args.img_size,
        augment=True,
        cache_images=not args.no_cache,
    )
    
    val_dataset = None
    val_loader = None
    if valid_images.exists():
        val_dataset = FastIRDroneDataset(
            images_dir=str(valid_images),
            labels_dir=str(valid_labels),
            img_size=args.img_size,
            augment=False,
            cache_images=not args.no_cache,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=True if args.num_workers > 0 else False,
        )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=True if args.num_workers > 0 else False,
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
        checkpoint = torch.load(args.resume, map_location=args.device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        resumed_epoch = checkpoint.get('epoch', 0)
        resumed_loss = checkpoint.get('loss', float('inf'))
        print(f"   Resumed from epoch {resumed_epoch}, loss={resumed_loss:.4f}")
        if args.start_epoch == 0:
            args.start_epoch = resumed_epoch + 1
        if args.best_val_loss == float('inf'):
            args.best_val_loss = resumed_loss
    
    # Train
    history = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        lr=args.lr,
        device=args.device,
        save_dir=args.save_dir,
        start_epoch=args.start_epoch,
        warmup_epochs=args.warmup_epochs,
        patience=args.patience,
        best_val_loss=args.best_val_loss,
    )
    
    print("\n🎉 Done!")


if __name__ == "__main__":
    main()
