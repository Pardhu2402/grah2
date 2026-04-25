#!/usr/bin/env python3
"""
IR DroneNet Model Evaluation
==============================
Evaluate the trained IR DroneNet model on validation images.
Produces:
  - Visual detections on sample images
  - Precision/Recall metrics
  - Detection statistics
"""

import os
import sys
import random
import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import cv2
import torch

sys.path.insert(0, str(Path(__file__).parent))
from src.models.dronenet import DroneNet


def load_ground_truth(label_path: Path, img_w: int, img_h: int) -> List[Tuple[int, int, int, int]]:
    """Load YOLO format ground truth boxes."""
    boxes = []
    if label_path.exists():
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cx, cy, w, h = map(float, parts[1:5])
                    x1 = int((cx - w / 2) * img_w)
                    y1 = int((cy - h / 2) * img_h)
                    x2 = int((cx + w / 2) * img_w)
                    y2 = int((cy + h / 2) * img_h)
                    boxes.append((x1, y1, x2, y2))
    return boxes


def compute_iou(box1, box2):
    """Compute IoU between two boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    
    return inter / max(union, 1e-6)


def evaluate_detections(gt_boxes, pred_boxes, iou_threshold=0.5):
    """Evaluate detections against ground truth."""
    tp = 0
    fp = 0
    fn = 0
    matched_gt = set()
    
    # Sort predictions by confidence (highest first)
    pred_boxes_sorted = sorted(pred_boxes, key=lambda x: x[1], reverse=True)
    
    for pred_bbox, pred_conf, _ in pred_boxes_sorted:
        best_iou = 0
        best_gt_idx = -1
        
        for i, gt_bbox in enumerate(gt_boxes):
            if i in matched_gt:
                continue
            iou = compute_iou(pred_bbox, gt_bbox)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = i
        
        if best_iou >= iou_threshold and best_gt_idx >= 0:
            tp += 1
            matched_gt.add(best_gt_idx)
        else:
            fp += 1
    
    fn = len(gt_boxes) - len(matched_gt)
    
    return tp, fp, fn


def draw_detections(image, gt_boxes, pred_boxes, img_name=""):
    """Draw ground truth and predicted boxes on image."""
    vis = image.copy()
    
    # Draw ground truth in green
    for box in gt_boxes:
        cv2.rectangle(vis, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
        cv2.putText(vis, "GT", (box[0], box[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # Draw predictions in red/cyan based on confidence
    for bbox, conf, cls_id in pred_boxes:
        color = (0, 255, 255) if conf > 0.5 else (0, 165, 255)  # Cyan for high, orange for low
        cv2.rectangle(vis, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
        label = f"Drone {conf:.2f}"
        cv2.putText(vis, label, (bbox[0], bbox[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    # Add image name
    if img_name:
        cv2.putText(vis, img_name, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    return vis


def main():
    parser = argparse.ArgumentParser(description="Evaluate IR DroneNet")
    parser.add_argument("--model", type=str, default="models/dronenet_ir_best.pth",
                        help="Model checkpoint path")
    parser.add_argument("--data-dir", type=str, default="data/synthetic_ir_drones",
                        help="Dataset directory")
    parser.add_argument("--split", type=str, default="valid", choices=["valid", "test", "train"],
                        help="Dataset split to evaluate")
    parser.add_argument("--img-size", type=int, default=320)
    parser.add_argument("--conf-threshold", type=float, default=0.3,
                        help="Confidence threshold")
    parser.add_argument("--nms-threshold", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--num-samples", type=int, default=50,
                        help="Number of sample images to visualize")
    parser.add_argument("--output-dir", type=str, default="evaluation_results",
                        help="Output directory for visualizations")
    parser.add_argument("--save-grid", action="store_true", default=True,
                        help="Save a grid of sample detections")
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set device
    if args.device == "mps" and not torch.backends.mps.is_available():
        args.device = "cpu"
    elif args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    
    # Load model
    print(f"\n🔧 Loading model from {args.model}...")
    model = DroneNet(num_classes=1, img_size=args.img_size)
    checkpoint = torch.load(args.model, map_location=args.device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(args.device)
    model.eval()
    print(f"   ✅ Model loaded (epoch {checkpoint.get('epoch', '?')}, loss={checkpoint.get('loss', '?'):.4f})")
    
    # Get images
    data_dir = Path(args.data_dir)
    images_dir = data_dir / args.split / "images"
    labels_dir = data_dir / args.split / "labels"
    
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
        image_files.extend(list(images_dir.glob(ext)))
    
    print(f"   📦 Found {len(image_files)} images in {args.split} set")
    
    # Evaluate on all images
    print(f"\n📊 Running evaluation on {args.split} set...")
    
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_detections = 0
    total_gt = 0
    confidences = []
    
    # Select random samples for visualization
    sample_indices = random.sample(range(len(image_files)), min(args.num_samples, len(image_files)))
    sample_images = []
    
    for i, img_path in enumerate(image_files):
        # Load image
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        
        h, w = image.shape[:2]
        
        # Load ground truth
        label_path = labels_dir / (img_path.stem + ".txt")
        gt_boxes = load_ground_truth(label_path, w, h)
        total_gt += len(gt_boxes)
        
        # Run detection
        detections = model.detect(image, conf_threshold=args.conf_threshold,
                                   nms_threshold=args.nms_threshold)
        total_detections += len(detections)
        
        # Collect confidences
        for _, conf, _ in detections:
            confidences.append(conf)
        
        # Evaluate
        tp, fp, fn = evaluate_detections(gt_boxes, detections)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        
        # Save sample visualizations
        if i in sample_indices:
            vis = draw_detections(image, gt_boxes, detections, img_path.name)
            sample_images.append(vis)
            cv2.imwrite(str(output_dir / f"det_{img_path.stem}.jpg"), vis)
        
        if (i + 1) % 100 == 0:
            print(f"   Processed {i+1}/{len(image_files)} images...")
    
    # Compute metrics
    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-6)
    
    avg_conf = np.mean(confidences) if confidences else 0
    
    # Print results
    print(f"\n{'='*60}")
    print(f"📊 EVALUATION RESULTS ({args.split} set)")
    print(f"{'='*60}")
    print(f"   Images evaluated:     {len(image_files)}")
    print(f"   Ground truth boxes:   {total_gt}")
    print(f"   Total detections:     {total_detections}")
    print(f"   Confidence threshold: {args.conf_threshold}")
    print(f"")
    print(f"   ✅ True Positives:    {total_tp}")
    print(f"   ❌ False Positives:   {total_fp}")
    print(f"   ⬜ False Negatives:   {total_fn}")
    print(f"")
    print(f"   📈 Precision:         {precision:.4f} ({precision*100:.1f}%)")
    print(f"   📈 Recall:            {recall:.4f} ({recall*100:.1f}%)")
    print(f"   📈 F1 Score:          {f1:.4f} ({f1*100:.1f}%)")
    print(f"   📈 Avg Confidence:    {avg_conf:.4f}")
    print(f"{'='*60}")
    
    # Evaluate at multiple thresholds
    print(f"\n📊 Metrics at different confidence thresholds:")
    print(f"   {'Threshold':<12} {'Precision':<12} {'Recall':<12} {'F1':<12}")
    print(f"   {'-'*48}")
    
    for thresh in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        t_tp, t_fp, t_fn = 0, 0, 0
        for img_path in image_files:
            image = cv2.imread(str(img_path))
            if image is None:
                continue
            h, w = image.shape[:2]
            label_path = labels_dir / (img_path.stem + ".txt")
            gt = load_ground_truth(label_path, w, h)
            dets = model.detect(image, conf_threshold=thresh, nms_threshold=args.nms_threshold)
            tp, fp, fn = evaluate_detections(gt, dets)
            t_tp += tp
            t_fp += fp
            t_fn += fn
        
        p = t_tp / max(t_tp + t_fp, 1)
        r = t_tp / max(t_tp + t_fn, 1)
        f = 2 * p * r / max(p + r, 1e-6)
        print(f"   {thresh:<12.1f} {p:<12.4f} {r:<12.4f} {f:<12.4f}")
    
    # Create grid image of sample detections
    if args.save_grid and sample_images:
        grid_size = min(16, len(sample_images))
        cols = 4
        rows = (grid_size + cols - 1) // cols
        cell_h, cell_w = 240, 320
        
        grid = np.zeros((rows * cell_h, cols * cell_w, 3), dtype=np.uint8)
        
        for idx in range(grid_size):
            r = idx // cols
            c = idx % cols
            resized = cv2.resize(sample_images[idx], (cell_w, cell_h))
            grid[r*cell_h:(r+1)*cell_h, c*cell_w:(c+1)*cell_w] = resized
        
        grid_path = output_dir / "detection_grid.jpg"
        cv2.imwrite(str(grid_path), grid)
        print(f"\n📷 Detection grid saved to: {grid_path}")
    
    print(f"📷 {min(args.num_samples, len(image_files))} sample detections saved to: {output_dir}/")
    print(f"\n🎉 Evaluation complete!")


if __name__ == "__main__":
    main()
