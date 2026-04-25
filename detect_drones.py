#!/usr/bin/env python3
"""
Drone Detection with Trained DroneNet
======================================
Uses the trained custom DroneNet model to detect ONLY drones.
No motion-based detection = No false positives on particles.

Usage:
    python3 detect_drones.py --video data/sample_videos/YOUR_VIDEO.mp4
"""

import argparse
import cv2
import numpy as np
import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from detection.dronenet_detector import DroneNetDetector
from tracking.byte_tracker import ByteTracker
from tracking.track_manager import TrackManager


def run_drone_detection(
    video_path: str,
    model_path: str = "models/dronenet_best.pth",
    conf_threshold: float = 0.25,
    device: str = "mps",
    show_fps: bool = True,
    save_output: str = None,
    scale_factor: float = 0.5,  # Scale frames for faster processing
    skip_frames: int = 0,  # Skip frames (0=none, 1=every other, 2=every 3rd)
):
    """
    Run drone detection on a video using trained DroneNet.
    
    Args:
        video_path: Path to input video
        model_path: Path to trained model weights
        conf_threshold: Detection confidence threshold
        device: Device to run on
        show_fps: Show FPS on output
        save_output: Path to save output video
    """
    print("\n" + "=" * 60)
    print("🚁 DroneNet Drone Detection")
    print("=" * 60)
    
    # Check video exists
    if not Path(video_path).exists():
        print(f"❌ Video not found: {video_path}")
        return
    
    # Initialize detector with trained model
    print(f"\n📦 Loading trained DroneNet model...")
    detector = DroneNetDetector(
        model_path=model_path,
        conf_threshold=conf_threshold,
        device=device,
        scale_factor=scale_factor,
    )
    
    print(f"   Scale factor: {scale_factor}x (smaller = faster)")
    if skip_frames > 0:
        print(f"   Skip frames: {skip_frames} (process every {skip_frames+1}th frame)")
    
    # Initialize tracker
    tracker = ByteTracker(
        max_age=30,
        min_hits=3,
        iou_threshold=0.3,
    )
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Could not open video: {video_path}")
        return
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"\n📹 Video: {video_path}")
    print(f"   Resolution: {width}x{height}")
    print(f"   FPS: {fps}")
    print(f"   Frames: {total_frames}")
    
    # Output video writer
    out_writer = None
    if save_output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_writer = cv2.VideoWriter(save_output, fourcc, fps, (width, height))
        print(f"   Output: {save_output}")
    
    print(f"\n🎯 Detection threshold: {conf_threshold}")
    print("\nPress 'q' to quit, 'p' to pause, '+/-' to adjust threshold")
    print("-" * 60)
    
    frame_count = 0
    total_detections = 0
    start_time = time.time()
    paused = False
    
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            frame_start = time.time()
            
            # Skip frames for faster processing (but still display them)
            should_detect = (skip_frames == 0) or (frame_count % (skip_frames + 1) == 0)
            
            if should_detect:
                # Detect drones using DroneNet
                detections = detector.detect(frame)
                total_detections += len(detections)
            else:
                # Use last known detections (tracking will interpolate)
                detections = []
            
            # Convert to tracker format: List of ((x, y, w, h), score)
            tracker_dets = []
            for x1, y1, x2, y2, conf in detections:
                w = x2 - x1
                h = y2 - y1
                tracker_dets.append(((x1, y1, w, h), conf))
            
            # Update tracker
            active_tracks = tracker.update(tracker_dets)
            
            # Draw results
            annotated = frame.copy()
            
            # Draw detections (raw, before tracking)
            for x1, y1, x2, y2, conf in detections:
                # Light blue for raw detections
                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), 
                             (255, 200, 100), 1)
            
            # Draw confirmed tracks
            for track in active_tracks:
                x, y, w, h = track.bbox
                x1, y1 = int(x), int(y)
                x2, y2 = int(x + w), int(y + h)
                track_id = track.track_id
                
                # Green for confirmed tracks
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Label
                label = f"Drone #{track_id}"
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(annotated, (x1, y1 - 25), (x1 + lw + 8, y1), (0, 255, 0), -1)
                cv2.putText(annotated, label, (x1 + 4, y1 - 7),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            
            # Calculate FPS
            frame_time = time.time() - frame_start
            current_fps = 1.0 / frame_time if frame_time > 0 else 0
            
            # Draw info overlay
            if show_fps:
                info_text = [
                    f"Frame: {frame_count}/{total_frames}",
                    f"Drones: {len(active_tracks)}",
                    f"FPS: {current_fps:.1f}",
                    f"Threshold: {conf_threshold:.2f}",
                ]
                
                y_offset = 30
                for text in info_text:
                    cv2.putText(annotated, text, (10, y_offset),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    y_offset += 30
            
            # Save frame
            if out_writer:
                out_writer.write(annotated)
            
            # Show
            cv2.imshow("DroneNet Detection", annotated)
        
        # Handle keyboard
        key = cv2.waitKey(1 if not paused else 100) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
            print("⏸️  Paused" if paused else "▶️  Resumed")
        elif key == ord('+') or key == ord('='):
            conf_threshold = min(0.95, conf_threshold + 0.05)
            detector.conf_threshold = conf_threshold
            print(f"🔧 Threshold: {conf_threshold:.2f}")
        elif key == ord('-'):
            conf_threshold = max(0.05, conf_threshold - 0.05)
            detector.conf_threshold = conf_threshold
            print(f"🔧 Threshold: {conf_threshold:.2f}")
        elif key == ord('s'):
            screenshot_path = f"drone_detection_{int(time.time())}.png"
            cv2.imwrite(screenshot_path, annotated)
            print(f"📸 Saved: {screenshot_path}")
    
    # Cleanup
    cap.release()
    if out_writer:
        out_writer.release()
    cv2.destroyAllWindows()
    
    # Print summary
    elapsed = time.time() - start_time
    avg_fps = frame_count / elapsed if elapsed > 0 else 0
    
    print("\n" + "=" * 60)
    print("📊 Detection Summary")
    print("=" * 60)
    print(f"   Frames processed: {frame_count}")
    print(f"   Total detections: {total_detections}")
    print(f"   Unique tracks: {tracker.track_count}")
    print(f"   Average FPS: {avg_fps:.1f}")
    print(f"   Time elapsed: {elapsed:.1f}s")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Drone Detection with DroneNet")
    
    parser.add_argument("--video", type=str, required=True,
                       help="Path to input video")
    parser.add_argument("--model", type=str, default="models/dronenet_best.pth",
                       help="Path to trained model")
    parser.add_argument("--threshold", type=float, default=0.4,
                       help="Detection confidence threshold (higher = fewer false positives)")
    parser.add_argument("--device", type=str, default="mps",
                       help="Device (mps, cuda, cpu)")
    parser.add_argument("--output", type=str, default=None,
                       help="Path to save output video")
    parser.add_argument("--no-fps", action="store_true",
                       help="Hide FPS overlay")
    parser.add_argument("--scale", type=float, default=0.5,
                       help="Scale factor for faster processing (0.5 = half size, 2-4x faster)")
    parser.add_argument("--skip-frames", type=int, default=0,
                       help="Skip N frames (0 = process all frames, 1 = every 2nd, 2 = every 3rd)")
    
    args = parser.parse_args()
    
    run_drone_detection(
        video_path=args.video,
        model_path=args.model,
        conf_threshold=args.threshold,
        device=args.device,
        show_fps=not args.no_fps,
        save_output=args.output,
        scale_factor=args.scale,
        skip_frames=args.skip_frames,
    )


if __name__ == "__main__":
    main()
