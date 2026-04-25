#!/usr/bin/env python3
"""
Model Evaluation Script
=======================
Comprehensive evaluation of trained DroneNet models.

Features:
- mAP calculation at multiple IoU thresholds
- Precision-Recall curves
- Inference speed benchmarks
- Per-image detection visualization

Usage:
    python evaluate_model.py --model models/dronenet_ir_best.pth --data-dir data/ir_dataset/test
"""

import argparse
import json
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import sys

import numpy as np
import cv2
import torch

sys.path.insert(0, str(Path(__file__).parent))
from src.models.dronenet import DroneNet


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Compute IoU between two boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0


def load_yolo_annotations(label_path: Path, img_w: int, img_h: int) -> np.ndarray:
    """Load YOLO format annotations and convert to [x1, y1, x2, y2]."""
    boxes = []
    
    if label_path.exists():
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cx, cy, w, h = map(float, parts[1:5])
                    x1 = (cx - w/2) * img_w
                    y1 = (cy - h/2) * img_h
                    x2 = (cx + w/2) * img_w
                    y2 = (cy + h/2) * img_h
                    boxes.append([x1, y1, x2, y2])
    
    return np.array(boxes) if boxes else np.zeros((0, 4))


def compute_ap(precisions: List[float], recalls: List[float]) -> float:
    """Compute Average Precision using 11-point interpolation."""
    if not precisions or not recalls:
        return 0.0
    
    # Sort by recall
    sorted_indices = np.argsort(recalls)
    recalls = np.array(recalls)[sorted_indices]
    precisions = np.array(precisions)[sorted_indices]
    
    # 11-point interpolation
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        mask = recalls >= t
        if mask.any():
            ap += np.max(precisions[mask])
    ap /= 11
    
    return ap


def evaluate_model(
    model_path: str,
    data_dir: str,
    device: str = "mps",
    img_size: int = 320,
    conf_thresholds: List[float] = [0.1, 0.25, 0.5, 0.75],
    iou_thresholds: List[float] = [0.5, 0.75],
    save_visualizations: bool = True,
    output_dir: str = "evaluation_results",
) -> Dict:
    """
    Evaluate trained model on test dataset.
    
    Returns:
        Dictionary with evaluation metrics
    """
    print("\n" + "=" * 60)
    print("📊 DroneNet Model Evaluation")
    print("=" * 60)
    
    # Load model
    print(f"\n📦 Loading model: {model_path}")
    model = DroneNet(num_classes=1, img_size=img_size)
    
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    # Find test images
    data_dir = Path(data_dir)
    if (data_dir / "images").exists():
        images_dir = data_dir / "images"
        labels_dir = data_dir / "labels"
    else:
        images_dir = data_dir
        labels_dir = data_dir.parent / "labels" if (data_dir.parent / "labels").exists() else data_dir
    
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png']:
        image_files.extend(list(images_dir.glob(ext)))
    
    print(f"   Found {len(image_files)} test images")
    
    if not image_files:
        print("❌ No images found!")
        return {}
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    vis_dir = output_path / "visualizations"
    if save_visualizations:
        vis_dir.mkdir(exist_ok=True)
    
    # Evaluation storage
    all_predictions = []  # [(conf, is_tp, iou_with_gt)]
    all_gt_count = 0
    inference_times = []
    
    print(f"\n🔍 Evaluating...")
    
    for img_idx, img_path in enumerate(image_files):
        # Load image
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        
        orig_h, orig_w = image.shape[:2]
        
        # Load ground truth
        label_path = labels_dir / (img_path.stem + ".txt")
        gt_boxes = load_yolo_annotations(label_path, orig_w, orig_h)
        all_gt_count += len(gt_boxes)
        
        # Inference using detect() method
        start_time = time.time()
        detections = model.detect(
            image, conf_threshold=0.01, nms_threshold=0.5
        )
        inference_time = time.time() - start_time
        inference_times.append(inference_time)
        
        # Process detections - format is [((x1, y1, x2, y2), score, class_id), ...]
        if detections:
            for det in detections:
                bbox, conf, class_id = det
                x1, y1, x2, y2 = bbox
                pred_box = np.array([x1, y1, x2, y2])
                
                # Match with ground truth
                best_iou = 0.0
                for gt_box in gt_boxes:
                    iou = compute_iou(pred_box, gt_box)
                    best_iou = max(best_iou, iou)
                
                all_predictions.append((conf, best_iou >= 0.5, best_iou))
        
        # Save visualization for first N images
        if save_visualizations and img_idx < 20:
            vis_img = image.copy()
            
            # Draw GT boxes (green)
            for box in gt_boxes:
                cv2.rectangle(vis_img, 
                             (int(box[0]), int(box[1])), 
                             (int(box[2]), int(box[3])),
                             (0, 255, 0), 2)
                cv2.putText(vis_img, "GT", (int(box[0]), int(box[1])-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Draw predictions (blue for TP, red for FP)
            for det in detections:
                bbox, conf, class_id = det
                x1, y1, x2, y2 = bbox
                
                # Check if TP
                is_tp = False
                for gt_box in gt_boxes:
                    if compute_iou(np.array([x1, y1, x2, y2]), gt_box) >= 0.5:
                        is_tp = True
                        break
                
                color = (255, 0, 0) if is_tp else (0, 0, 255)  # Blue=TP, Red=FP
                cv2.rectangle(vis_img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.putText(vis_img, f"{conf:.2f}", (int(x1), int(y2)+15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
            cv2.imwrite(str(vis_dir / f"eval_{img_idx:04d}.jpg"), vis_img)
        
        if (img_idx + 1) % 50 == 0:
            print(f"   Processed {img_idx + 1}/{len(image_files)} images...")
    
    # Compute metrics
    print(f"\n📈 Computing metrics...")
    
    results = {
        "num_images": len(image_files),
        "num_gt_boxes": all_gt_count,
        "num_predictions": len(all_predictions),
        "metrics": {},
    }
    
    # Sort predictions by confidence
    all_predictions.sort(key=lambda x: x[0], reverse=True)
    
    # Compute P-R curve and mAP for different thresholds
    for conf_thresh in conf_thresholds:
        # Filter by confidence
        filtered = [(c, tp, iou) for c, tp, iou in all_predictions if c >= conf_thresh]
        
        if not filtered:
            continue
        
        tp_count = sum(1 for _, tp, _ in filtered if tp)
        fp_count = len(filtered) - tp_count
        
        precision = tp_count / len(filtered) if filtered else 0
        recall = tp_count / all_gt_count if all_gt_count > 0 else 0
        
        results["metrics"][f"conf_{conf_thresh}"] = {
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0,
            "tp": tp_count,
            "fp": fp_count,
            "fn": all_gt_count - tp_count,
        }
    
    # Compute mAP@0.5
    precisions = []
    recalls = []
    tp_cumsum = 0
    fp_cumsum = 0
    
    for conf, is_tp, iou in all_predictions:
        if is_tp:
            tp_cumsum += 1
        else:
            fp_cumsum += 1
        
        prec = tp_cumsum / (tp_cumsum + fp_cumsum)
        rec = tp_cumsum / all_gt_count if all_gt_count > 0 else 0
        
        precisions.append(prec)
        recalls.append(rec)
    
    ap_50 = compute_ap(precisions, recalls)
    results["mAP@0.5"] = ap_50
    
    # Inference speed
    avg_time = np.mean(inference_times)
    fps = 1.0 / avg_time if avg_time > 0 else 0
    results["inference"] = {
        "avg_time_ms": avg_time * 1000,
        "fps": fps,
        "device": device,
    }
    
    # Print results
    print(f"\n{'='*60}")
    print(f"📊 Evaluation Results")
    print(f"{'='*60}")
    print(f"   Images evaluated: {len(image_files)}")
    print(f"   Ground truth boxes: {all_gt_count}")
    print(f"   Predictions: {len(all_predictions)}")
    print(f"\n   mAP@0.5: {ap_50:.4f}")
    
    print(f"\n   Per-threshold metrics:")
    for conf_thresh in conf_thresholds:
        key = f"conf_{conf_thresh}"
        if key in results["metrics"]:
            m = results["metrics"][key]
            print(f"   Conf {conf_thresh}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")
    
    print(f"\n   Inference: {avg_time*1000:.1f}ms ({fps:.1f} FPS)")
    
    # Save results
    with open(output_path / "evaluation_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n   Results saved to: {output_path}")
    print(f"{'='*60}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate DroneNet Model")
    
    parser.add_argument("--model", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--data-dir", type=str, required=True,
                       help="Path to test data directory")
    parser.add_argument("--device", type=str, default="mps",
                       help="Device (mps, cuda, cpu)")
    parser.add_argument("--img-size", type=int, default=320,
                       help="Input image size")
    parser.add_argument("--output-dir", type=str, default="evaluation_results",
                       help="Output directory for results")
    parser.add_argument("--no-vis", action="store_true",
                       help="Disable visualization saving")
    
    args = parser.parse_args()
    
    # Set device
    if args.device == "mps" and not torch.backends.mps.is_available():
        args.device = "cpu"
    elif args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    
    evaluate_model(
        model_path=args.model,
        data_dir=args.data_dir,
        device=args.device,
        img_size=args.img_size,
        save_visualizations=not args.no_vis,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
