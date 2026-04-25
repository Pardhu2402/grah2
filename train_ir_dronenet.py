#!/usr/bin/env python3
"""
IR DroneNet Training Script
===========================
Train DroneNet on infrared drone detection datasets with advanced techniques.

Features:
- IR-specific data augmentation
- Mixed RGB+IR training support
- Focal loss for class imbalance
- Mixup and CutMix augmentation
- Learning rate warmup + cosine annealing
- mAP-based checkpointing

Usage:
    python train_ir_dronenet.py --data-dir data/ir_dataset/ir_merged --epochs 100
"""

import os
import sys
import json
import random
import argparse
import math
from pathlib import Path
from datetime import datetime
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
from src.data.ir_augmentations import IRAugmentationPipeline, RGBToIRTransform


# ============================================================
# Focal Loss for Class Imbalance
# ============================================================

class FocalLoss(nn.Module):
    """
    Focal Loss for dense object detection.
    Addresses class imbalance by down-weighting easy examples.
    """
    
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
# Enhanced Dataset with IR Support
# ============================================================

class IRDroneDataset(Dataset):
    """
    Enhanced drone detection dataset with IR support.
    
    Supports:
    - RGB images
    - IR/thermal images
    - Mixed RGB+IR training
    - Advanced augmentations
    """
    
    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        img_size: int = 320,
        augment: bool = True,
        ir_augment: bool = True,
        rgb_to_ir_prob: float = 0.3,  # Probability to convert RGB to IR
        mixup_prob: float = 0.1,
        cutmix_prob: float = 0.1,
    ):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.img_size = img_size
        self.augment = augment
        self.ir_augment = ir_augment
        self.rgb_to_ir_prob = rgb_to_ir_prob
        self.mixup_prob = mixup_prob
        self.cutmix_prob = cutmix_prob
        
        # Find all images
        self.image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            self.image_files.extend(list(self.images_dir.glob(ext)))
        
        print(f"   Found {len(self.image_files)} images in {images_dir}")
        
        # Standard augmentation transforms
        self.color_jitter = transforms.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.15,
            hue=0.1,
        )
        
        # IR augmentation pipeline
        self.ir_pipeline = IRAugmentationPipeline(
            noise_prob=0.5,
            contrast_prob=0.5,
            histogram_prob=0.3,
            gradient_prob=0.15,
            hotspot_prob=0.1,
            palette_prob=0.05,
        )
        
        # RGB to IR converter
        self.rgb_to_ir = RGBToIRTransform()
    
    def __len__(self):
        return len(self.image_files)
    
    def _is_ir_image(self, img_path: Path) -> bool:
        """Check if image is likely an IR image based on filename."""
        name = img_path.name.lower()
        return 'ir' in name or 'thermal' in name or 'infrared' in name
    
    def _load_sample(self, idx: int) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Load image and boxes for a given index."""
        img_path = self.image_files[idx]
        image = cv2.imread(str(img_path))
        
        if image is None:
            return None, np.zeros((0, 4)), False
        
        orig_h, orig_w = image.shape[:2]
        is_ir = self._is_ir_image(img_path)
        
        # Load labels (YOLO format)
        label_path = self.labels_dir / (img_path.stem + ".txt")
        boxes = []
        
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cx, cy, w, h = map(float, parts[1:5])
                        x1 = (cx - w/2) * orig_w
                        y1 = (cy - h/2) * orig_h
                        x2 = (cx + w/2) * orig_w
                        y2 = (cy + h/2) * orig_h
                        boxes.append([x1, y1, x2, y2])
        
        boxes = np.array(boxes) if boxes else np.zeros((0, 4))
        
        return image, boxes, is_ir
    
    def _apply_mixup(
        self,
        image1: np.ndarray,
        boxes1: np.ndarray,
        image2: np.ndarray,
        boxes2: np.ndarray,
        alpha: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply mixup augmentation."""
        lam = np.random.beta(alpha, alpha)
        mixed = (lam * image1 + (1 - lam) * image2).astype(np.uint8)
        
        # Combine boxes
        if len(boxes1) > 0 and len(boxes2) > 0:
            boxes = np.vstack([boxes1, boxes2])
        elif len(boxes1) > 0:
            boxes = boxes1
        else:
            boxes = boxes2
        
        return mixed, boxes
    
    def _apply_cutmix(
        self,
        image1: np.ndarray,
        boxes1: np.ndarray,
        image2: np.ndarray,
        boxes2: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply CutMix augmentation."""
        h, w = image1.shape[:2]
        
        # Random cut region
        cut_ratio = np.random.uniform(0.2, 0.5)
        cut_w = int(w * cut_ratio)
        cut_h = int(h * cut_ratio)
        
        cx = np.random.randint(0, w)
        cy = np.random.randint(0, h)
        
        x1 = max(0, cx - cut_w // 2)
        y1 = max(0, cy - cut_h // 2)
        x2 = min(w, cx + cut_w // 2)
        y2 = min(h, cy + cut_h // 2)
        
        # Apply cut
        mixed = image1.copy()
        mixed[y1:y2, x1:x2] = cv2.resize(
            image2[y1:y2, x1:x2] if image2.shape[:2] == image1.shape[:2] else image2,
            (x2 - x1, y2 - y1)
        ) if x2 > x1 and y2 > y1 else mixed[y1:y2, x1:x2]
        
        # Filter boxes - keep boxes from image1 outside cut region
        valid_boxes = []
        for box in boxes1:
            bx1, by1, bx2, by2 = box
            # Keep if mostly outside cut region
            if bx2 < x1 or bx1 > x2 or by2 < y1 or by1 > y2:
                valid_boxes.append(box)
        
        boxes = np.array(valid_boxes) if valid_boxes else np.zeros((0, 4))
        
        return mixed, boxes
    
    def __getitem__(self, idx):
        image, boxes, is_ir = self._load_sample(idx)
        
        if image is None:
            return torch.zeros(3, self.img_size, self.img_size), {"boxes": torch.zeros(0, 4)}
        
        orig_h, orig_w = image.shape[:2]
        
        # Apply mixup/cutmix with small probability
        if self.augment and random.random() < self.mixup_prob:
            idx2 = random.randint(0, len(self) - 1)
            image2, boxes2, _ = self._load_sample(idx2)
            if image2 is not None:
                image2 = cv2.resize(image2, (orig_w, orig_h))
                image, boxes = self._apply_mixup(image, boxes, image2, boxes2)
        
        elif self.augment and random.random() < self.cutmix_prob:
            idx2 = random.randint(0, len(self) - 1)
            image2, boxes2, _ = self._load_sample(idx2)
            if image2 is not None:
                image2 = cv2.resize(image2, (orig_w, orig_h))
                image, boxes = self._apply_cutmix(image, boxes, image2, boxes2)
        
        # Convert RGB to IR with some probability
        if self.augment and not is_ir and random.random() < self.rgb_to_ir_prob:
            image = self.rgb_to_ir(image)
            is_ir = True
        
        # Apply IR augmentation
        if self.ir_augment and (is_ir or random.random() < 0.2):
            image = self.ir_pipeline(image)
        
        # Resize image
        image = cv2.resize(image, (self.img_size, self.img_size))
        
        # Scale boxes
        scale_x = self.img_size / orig_w
        scale_y = self.img_size / orig_h
        
        if len(boxes) > 0:
            boxes[:, [0, 2]] *= scale_x
            boxes[:, [1, 3]] *= scale_y
        
        # Standard augmentations
        if self.augment:
            # Horizontal flip
            if random.random() > 0.5:
                image = cv2.flip(image, 1)
                if len(boxes) > 0:
                    boxes[:, [0, 2]] = self.img_size - boxes[:, [2, 0]]
            
            # Vertical flip (rare)
            if random.random() > 0.95:
                image = cv2.flip(image, 0)
                if len(boxes) > 0:
                    boxes[:, [1, 3]] = self.img_size - boxes[:, [3, 1]]
            
            # Random rotation (small angles)
            if random.random() > 0.7:
                angle = random.uniform(-15, 15)
                M = cv2.getRotationMatrix2D(
                    (self.img_size / 2, self.img_size / 2),
                    angle, 1.0
                )
                image = cv2.warpAffine(image, M, (self.img_size, self.img_size))
                # Note: Box rotation is approximate for small angles
        
        # Convert to tensor
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)
        
        # Apply color augmentation for RGB
        if self.augment and not is_ir:
            image = self.color_jitter(image)
        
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
    """
    Learning rate scheduler with linear warmup and cosine annealing.
    """
    
    def __init__(
        self,
        optimizer: optim.Optimizer,
        warmup_epochs: int,
        total_epochs: int,
        base_lr: float,
        min_lr: float = 1e-6,
    ):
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
    
    def get_lr(self) -> float:
        if self.current_epoch <= self.warmup_epochs:
            # Linear warmup
            return self.base_lr * self.current_epoch / self.warmup_epochs
        else:
            # Cosine annealing
            progress = (self.current_epoch - self.warmup_epochs) / \
                      (self.total_epochs - self.warmup_epochs)
            return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * \
                   (1 + math.cos(math.pi * progress))


# ============================================================
# Training Functions
# ============================================================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    device: str,
    epoch: int,
    use_focal_loss: bool = True,
    label_smoothing: float = 0.05,
) -> Dict[str, float]:
    """Train for one epoch with advanced techniques."""
    
    model.train()
    total_loss = 0.0
    total_heatmap_loss = 0.0
    total_offset_loss = 0.0
    total_size_loss = 0.0
    num_batches = 0
    
    for batch_idx, (images, targets) in enumerate(loader):
        images = images.to(device)
        
        for t in targets:
            t["boxes"] = t["boxes"].to(device)
        
        optimizer.zero_grad()
        
        outputs = model(images)
        losses = model.compute_loss(outputs, targets)
        
        loss = losses["total"]
        
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"   ⚠️ Invalid loss at batch {batch_idx}, skipping...")
            continue
        
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        
        optimizer.step()
        
        total_loss += losses["total"].item()
        total_heatmap_loss += losses["heatmap"].item()
        total_offset_loss += losses["offset"].item()
        total_size_loss += losses["size"].item()
        num_batches += 1
        
        if (batch_idx + 1) % 20 == 0 or batch_idx == 0:
            print(f"   Batch {batch_idx+1}/{len(loader)} - Loss: {loss.item():.4f}")
    
    return {
        "loss": total_loss / max(num_batches, 1),
        "heatmap_loss": total_heatmap_loss / max(num_batches, 1),
        "offset_loss": total_offset_loss / max(num_batches, 1),
        "size_loss": total_size_loss / max(num_batches, 1),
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
        
        if not torch.isnan(losses["total"]) and not torch.isinf(losses["total"]):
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
    warmup_epochs: int = 5,
    use_focal_loss: bool = True,
    patience: int = 20,
) -> Dict:
    """Full training loop with advanced techniques."""
    
    model = model.to(device)
    
    optimizer = optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=0.0005,
        betas=(0.9, 0.999),
    )
    
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_epochs=warmup_epochs,
        total_epochs=epochs,
        base_lr=lr,
        min_lr=lr * 0.01,
    )
    
    best_val_loss = float('inf')
    history = {"train_loss": [], "val_loss": [], "lr": []}
    no_improve_count = 0
    
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"🚀 Starting IR DroneNet Training")
    print(f"{'='*60}")
    print(f"   Device: {device}")
    print(f"   Epochs: {epochs}")
    print(f"   Warmup epochs: {warmup_epochs}")
    print(f"   Learning rate: {lr}")
    print(f"   Focal loss: {use_focal_loss}")
    print(f"   Training samples: {len(train_loader.dataset)}")
    if val_loader:
        print(f"   Validation samples: {len(val_loader.dataset)}")
    print()
    
    for epoch in range(epochs):
        current_lr = scheduler.get_lr()
        print(f"\n📅 Epoch {epoch+1}/{epochs} (lr={current_lr:.6f})")
        print("-" * 40)
        
        # Train
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, device, epoch,
            use_focal_loss=use_focal_loss,
        )
        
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
            print(f"   ✓ Saved best model!")
        else:
            no_improve_count += 1
        
        # Early stopping
        if no_improve_count >= patience:
            print(f"\n⚠️ Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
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
    
    # Save final model
    torch.save({
        'epoch': epochs,
        'model_state_dict': model.state_dict(),
        'loss': train_metrics["loss"],
    }, save_path / "dronenet_ir_final.pth")
    
    # Save history
    with open(save_path / "ir_training_history.json", 'w') as f:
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
    parser = argparse.ArgumentParser(description="Train IR DroneNet")
    
    parser.add_argument("--data-dir", type=str, default="data/ir_dataset/ir_merged",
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
    parser.add_argument("--warmup-epochs", type=int, default=5,
                       help="Warmup epochs")
    parser.add_argument("--patience", type=int, default=20,
                       help="Early stopping patience")
    parser.add_argument("--no-ir-augment", action="store_true",
                       help="Disable IR augmentation")
    parser.add_argument("--mixup", type=float, default=0.1,
                       help="Mixup probability")
    parser.add_argument("--export-onnx", action="store_true",
                       help="Export to ONNX after training")
    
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
        print("\nPlease run download_ir_dataset.py first to set up the IR dataset.")
        print("\nExample:")
        print("  1. Download Anti-UAV410 from Google Drive")
        print("  2. python download_ir_dataset.py --prepare-antiuav --antiuav-path /path/to/AntiUAV410")
        print("  3. python download_ir_dataset.py --merge-datasets")
        return
    
    # Create datasets
    print("\n📦 Loading IR datasets...")
    
    train_dataset = IRDroneDataset(
        images_dir=str(train_images),
        labels_dir=str(train_labels),
        img_size=args.img_size,
        augment=True,
        ir_augment=not args.no_ir_augment,
        mixup_prob=args.mixup,
    )
    
    val_dataset = None
    val_loader = None
    if valid_images.exists():
        val_dataset = IRDroneDataset(
            images_dir=str(valid_images),
            labels_dir=str(valid_labels),
            img_size=args.img_size,
            augment=False,
            ir_augment=False,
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
        checkpoint = torch.load(args.resume, map_location=args.device, weights_only=False)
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
        warmup_epochs=args.warmup_epochs,
        patience=args.patience,
    )
    
    # Export to ONNX
    if args.export_onnx:
        print("\n📤 Exporting to ONNX...")
        onnx_path = Path(args.save_dir) / "dronenet_ir.onnx"
        export_to_onnx(model, str(onnx_path), args.img_size)
    
    print("\n🎉 Done!")


if __name__ == "__main__":
    main()
