#!/usr/bin/env python3
"""
IR DroneNet Video Inference
============================
Run drone detection on IR video files.

Usage:
    python detect_ir_video.py --video path/to/your_video.mp4
    python detect_ir_video.py --video path/to/your_video.mp4 --conf 0.3 --show
    python detect_ir_video.py --video path/to/your_video.mp4 --strict --show
"""

import os
import sys
import argparse
import time
from pathlib import Path

import numpy as np
import cv2
import torch

sys.path.insert(0, str(Path(__file__).parent))
from src.models.dronenet import DroneNet


def filter_false_positives(detections, frame_h, frame_w, strict=False):
    """
    Post-processing filters to reduce false positives.
    
    Filters:
    1. Size filter: drones shouldn't be huge relative to frame
    2. Aspect ratio: drones are roughly square (0.3 - 3.0 ratio)
    3. Position: in strict mode, reject ground-level detections
    4. Minimum size: reject tiny noise detections
    """
    filtered = []
    
    for bbox, conf, cls_id in detections:
        x1, y1, x2, y2 = bbox
        bw = max(x2 - x1, 1)
        bh = max(y2 - y1, 1)
        
        # Size relative to frame
        area_ratio = (bw * bh) / (frame_w * frame_h)
        
        # Aspect ratio
        aspect = bw / bh
        
        # Position (vertical center)
        cy = (y1 + y2) / 2
        cy_ratio = cy / frame_h  # 0=top, 1=bottom
        
        # Filter 1: Reject if detection covers > 25% of frame
        if area_ratio > 0.25:
            continue
        
        # Filter 2: Reject extreme aspect ratios
        if aspect < 0.2 or aspect > 5.0:
            continue
        
        # Filter 3: Reject very tiny detections (noise)
        if bw < 10 or bh < 10:
            continue
        
        if strict:
            # Strict mode filters for security camera footage:
            
            # Higher confidence bar
            if conf < 0.5:
                continue
            
            # Reject if > 10% of frame (drones are small in security cams)
            if area_ratio > 0.10:
                continue
            
            # Reject detections in bottom half of frame (ground level)
            # Security cameras look down — drones should be in upper portion
            if cy_ratio > 0.45:
                continue
            
            # Tighter aspect ratio for strict mode
            # Drones are roughly square, not elongated like cars/headlights
            if aspect < 0.4 or aspect > 2.5:
                continue
            
            # Combined heuristic: wide objects in center are likely ground objects
            if aspect > 1.5 and cy_ratio > 0.35:
                continue
        
        filtered.append((bbox, conf, cls_id))
    
    return filtered


def draw_detections(frame, detections, frame_num, fps_val):
    """Draw bounding boxes and info on the frame."""
    vis = frame.copy()
    
    for bbox, conf, cls_id in detections:
        x1, y1, x2, y2 = bbox
        
        # Color based on confidence
        if conf > 0.7:
            color = (0, 255, 0)       # Green - high confidence
        elif conf > 0.5:
            color = (0, 255, 255)     # Cyan - medium confidence
        else:
            color = (0, 165, 255)     # Orange - low confidence
        
        # Draw box
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        
        # Draw label
        label = f"DRONE {conf:.2f}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        cv2.rectangle(vis, (x1, y1 - label_size[1] - 8), (x1 + label_size[0], y1), color, -1)
        cv2.putText(vis, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        # Draw center crosshair
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.drawMarker(vis, (cx, cy), color, cv2.MARKER_CROSS, 20, 2)
    
    # Draw info bar
    h, w = vis.shape[:2]
    cv2.rectangle(vis, (0, 0), (w, 35), (0, 0, 0), -1)
    info = f"Frame: {frame_num} | FPS: {fps_val:.1f} | Detections: {len(detections)}"
    cv2.putText(vis, info, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Draw "IR DRONE DETECTION" label
    cv2.putText(vis, "IR DRONE DETECTION", (w - 280, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
    
    return vis


def main():
    parser = argparse.ArgumentParser(description="IR DroneNet Video Detection")
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--model", type=str, default="models/dronenet_ir_best.pth",
                        help="Model checkpoint path")
    parser.add_argument("--img-size", type=int, default=320)
    parser.add_argument("--conf", type=float, default=0.3, help="Confidence threshold")
    parser.add_argument("--nms", type=float, default=0.5, help="NMS threshold")
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--output", type=str, default=None,
                        help="Output video path (default: input_detected.mp4)")
    parser.add_argument("--show", action="store_true", help="Display live preview window")
    parser.add_argument("--strict", action="store_true",
                        help="Strict mode: higher threshold + position/size filters for security cameras")
    parser.add_argument("--skip-frames", type=int, default=0,
                        help="Process every Nth frame (0=process all)")
    
    args = parser.parse_args()
    
    # In strict mode, enforce minimum confidence of 0.5
    if args.strict and args.conf < 0.5:
        args.conf = 0.5
        print("   ⚠️  Strict mode: confidence threshold set to 0.5")
    
    # Validate input
    if not os.path.exists(args.video):
        print(f"❌ Video not found: {args.video}")
        return
    
    # Set device
    if args.device == "mps" and not torch.backends.mps.is_available():
        args.device = "cpu"
    elif args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    
    # Load model
    print(f"\n🔧 Loading IR DroneNet model...")
    model = DroneNet(num_classes=1, img_size=args.img_size)
    checkpoint = torch.load(args.model, map_location=args.device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(args.device)
    model.eval()
    print(f"   ✅ Model loaded (epoch {checkpoint.get('epoch', '?')}, loss={checkpoint.get('loss', '?'):.4f})")
    
    # Open video
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {args.video}")
        return
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"   📹 Video: {args.video}")
    print(f"   Resolution: {width}x{height}")
    print(f"   FPS: {video_fps:.1f}")
    print(f"   Total frames: {total_frames}")
    print(f"   Confidence threshold: {args.conf}")
    
    # Setup output video
    if args.output is None:
        video_path = Path(args.video)
        args.output = str(video_path.parent / f"{video_path.stem}_detected.mp4")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_fps = video_fps if args.skip_frames == 0 else video_fps / (args.skip_frames + 1)
    writer = cv2.VideoWriter(args.output, fourcc, out_fps, (width, height))
    
    print(f"   Output: {args.output}")
    print(f"\n🚀 Running detection...")
    
    frame_count = 0
    detect_count = 0
    total_detections = 0
    fps_timer = time.time()
    fps_val = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Skip frames if configured
        if args.skip_frames > 0 and frame_count % (args.skip_frames + 1) != 0:
            continue
        
        # Detect
        t0 = time.time()
        detections = model.detect(frame, conf_threshold=args.conf, nms_threshold=args.nms)
        detect_time = time.time() - t0
        
        # Apply post-processing filters
        detections = filter_false_positives(detections, height, width, strict=args.strict)
        
        total_detections += len(detections)
        if len(detections) > 0:
            detect_count += 1
        
        # Calculate FPS
        fps_val = 1.0 / max(detect_time, 1e-6)
        
        # Draw detections
        vis_frame = draw_detections(frame, detections, frame_count, fps_val)
        
        # Write output
        writer.write(vis_frame)
        
        # Show live preview
        if args.show:
            cv2.imshow("IR Drone Detection", vis_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n⏹️ Stopped by user")
                break
        
        # Progress
        if frame_count % 30 == 0 or frame_count == 1:
            pct = frame_count / max(total_frames, 1) * 100
            print(f"   Frame {frame_count}/{total_frames} ({pct:.0f}%) | "
                  f"Detections: {len(detections)} | FPS: {fps_val:.1f}", flush=True)
    
    # Cleanup
    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()
    
    # Summary
    processed = frame_count if args.skip_frames == 0 else frame_count // (args.skip_frames + 1)
    print(f"\n{'='*60}")
    print(f"✅ Video Detection Complete!")
    print(f"{'='*60}")
    print(f"   Frames processed:     {processed}")
    print(f"   Frames with drones:   {detect_count} ({detect_count/max(processed,1)*100:.1f}%)")
    print(f"   Total detections:     {total_detections}")
    print(f"   Avg detections/frame: {total_detections/max(processed,1):.2f}")
    print(f"   Output saved to:      {args.output}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
