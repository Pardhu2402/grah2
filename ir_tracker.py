#!/usr/bin/env python3
"""
IR Multi-Target Tracker
========================
Production-grade IR drone detection and multi-target tracking system.

Capabilities:
- 250+ simultaneous target tracking
- Full-frame video processing (FHD/HD/SD)
- 10-second occlusion management with re-identification
- ≤5% contrast target detection (ultra-low contrast IR preprocessing)
- 100+ px/frame target speed handling
- Aerial, Land & Naval scenarios

Usage:
    python ir_tracker.py --video path/to/video.mp4
    python ir_tracker.py --video path/to/video.mp4 --show --preset low_contrast
    python ir_tracker.py --video path/to/video.mp4 --strict --output result.mp4
"""

import os
import sys
import argparse
import time
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import cv2
import torch

sys.path.insert(0, str(Path(__file__).parent))
from src.models.dronenet import DroneNet
from src.detection.ir_preprocessor import is_ir_image, preprocess_ir_image
from src.tracking.byte_tracker import ByteTracker, TrackState
from src.tracking.occlusion_handler import OcclusionHandler


# ============================================================
# Configuration Presets
# ============================================================

PRESETS = {
    "default": {
        "conf": 0.3,
        "nms": 0.5,
        "ir_method": "enhanced",
        "max_tracks": 300,
        "max_age": 300,       # 10 sec @ 30fps
        "max_distance": 200,
        "process_noise": 1.0,
        "description": "Balanced detection and tracking",
    },
    "low_contrast": {
        "conf": 0.2,
        "nms": 0.5,
        "ir_method": "ultra_low_contrast",
        "max_tracks": 300,
        "max_age": 300,
        "max_distance": 200,
        "process_noise": 1.0,
        "description": "For ≤5% contrast IR targets",
    },
    "high_speed": {
        "conf": 0.3,
        "nms": 0.4,
        "ir_method": "enhanced",
        "max_tracks": 300,
        "max_age": 300,
        "max_distance": 300,  # Larger search radius
        "process_noise": 2.0, # Higher noise for fast motion
        "description": "For 100+ px/frame targets",
    },
    "security": {
        "conf": 0.5,
        "nms": 0.5,
        "ir_method": "enhanced",
        "max_tracks": 300,
        "max_age": 300,
        "max_distance": 200,
        "process_noise": 1.0,
        "description": "Security camera mode (fewer false positives)",
    },
}


# ============================================================
# Post-Processing Filters
# ============================================================

# ── Static position cache for crosshair/HUD suppression ──
_static_position_cache = {}   # key=(cx,cy rounded) -> hit count
_STATIC_SUPPRESS_HITS = 30    # if a position fires 30+ times, it's a HUD element
_STATIC_RADIUS = 8            # pixel radius to consider "same position"

def _round_pos(x, y, r=8):
    """Round coordinates to grid for static detection."""
    return (round(x / r) * r, round(y / r) * r)

def filter_detections(detections, frame_h, frame_w, strict=False):
    """Filter false positive detections based on size, aspect ratio, position.
    
    Aggressively removes:
    - Tiny noise blobs (< 12px)
    - Camera crosshair/HUD elements (static position suppression)
    - Extreme aspect ratios
    - Overly large detections
    """
    global _static_position_cache
    filtered = []
    
    for bbox, conf, cls_id in detections:
        x1, y1, x2, y2 = bbox
        bw = max(x2 - x1, 1)
        bh = max(y2 - y1, 1)
        area = bw * bh
        area_ratio = area / (frame_w * frame_h)
        aspect = bw / bh
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        cx_ratio = cx / frame_w
        cy_ratio = cy / frame_h

        # ── Filter 1: Minimum size (reject noise pixels) ──
        if bw < 12 or bh < 12:
            continue
        
        # ── Filter 2: Maximum size (reject huge false blobs) ──
        if area_ratio > 0.20:
            continue

        # ── Filter 3: Aspect ratio (drones are roughly square-ish) ──
        if aspect < 0.25 or aspect > 4.0:
            continue

        # ── Filter 4: Static position suppression (crosshair/HUD) ──
        # Camera crosshairs, reticles, and text overlays are ALWAYS
        # at the same pixel position. Real drones move.
        grid_pos = _round_pos(cx, cy, _STATIC_RADIUS)
        _static_position_cache[grid_pos] = _static_position_cache.get(grid_pos, 0) + 1
        if _static_position_cache[grid_pos] > _STATIC_SUPPRESS_HITS:
            continue  # This is a fixed HUD element, skip it

        # ── Filter 5: Strict mode (even tighter for security cameras) ──
        if strict:
            if conf < 0.5:
                continue
            if area_ratio > 0.10:
                continue
            if cy_ratio > 0.45:
                continue
            if aspect < 0.4 or aspect > 2.5:
                continue

        filtered.append((bbox, conf, cls_id))
    return filtered


# ============================================================
# Tactical HUD Overlay
# ============================================================

def draw_hud(frame, tracks, occlusion_handler, frame_num, fps_val,
             total_tracks_ever, elapsed_sec):
    """Draw tactical HUD overlay with track info."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    # Track counts
    confirmed = sum(1 for t in tracks if t.state == TrackState.CONFIRMED)
    tentative = sum(1 for t in tracks if t.state == TrackState.TENTATIVE)
    lost = sum(1 for t in tracks if t.state == TrackState.LOST)
    occluded = occlusion_handler.occluded_count

    # Draw each track
    for track in tracks:
        if track.state == TrackState.DELETED:
            continue

        state = track.get_state()
        if state is None:
            continue

        bbox = state.bbox
        tx, ty, tw, th = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        cx, cy = tx + tw // 2, ty + th // 2

        # Color by state
        # ── Motion-based DRONE promotion ──
        # Only label as DRONE if the track has actually MOVED.
        # If it hasn't traveled at least 15px total, it's static noise.
        is_moving = False
        if hasattr(track, 'trajectory') and len(track.trajectory) >= 2:
            first = track.trajectory[0]
            last  = track.trajectory[-1]
            travel = ((last[0]-first[0])**2 + (last[1]-first[1])**2)**0.5
            is_moving = travel > 15  # must have moved at least 15px total

        if track.state == TrackState.CONFIRMED and is_moving:
            color = (0, 255, 0)      # Green — real drone
            label_prefix = "DRONE"
        elif track.state == TrackState.CONFIRMED and not is_moving:
            # Confirmed but static = suppress label (HUD/noise)
            continue  # Don't draw static confirmed tracks at all
        elif track.state == TrackState.TENTATIVE:
            # Only show tentative tracks if they have some movement
            if hasattr(track, 'trajectory') and len(track.trajectory) >= 3:
                first = track.trajectory[0]
                last  = track.trajectory[-1]
                if ((last[0]-first[0])**2 + (last[1]-first[1])**2)**0.5 < 5:
                    continue  # Static tentative — don't draw
            color = (0, 255, 255)    # Yellow
            label_prefix = "NEW"
        else:
            color = (0, 0, 255)      # Red
            label_prefix = "LOST"

        # Draw box with corner brackets (tactical style)
        corner_len = max(min(tw, th) // 4, 8)
        # Top-left
        cv2.line(vis, (tx, ty), (tx + corner_len, ty), color, 2)
        cv2.line(vis, (tx, ty), (tx, ty + corner_len), color, 2)
        # Top-right
        cv2.line(vis, (tx + tw, ty), (tx + tw - corner_len, ty), color, 2)
        cv2.line(vis, (tx + tw, ty), (tx + tw, ty + corner_len), color, 2)
        # Bottom-left
        cv2.line(vis, (tx, ty + th), (tx + corner_len, ty + th), color, 2)
        cv2.line(vis, (tx, ty + th), (tx, ty + th - corner_len), color, 2)
        # Bottom-right
        cv2.line(vis, (tx + tw, ty + th), (tx + tw - corner_len, ty + th), color, 2)
        cv2.line(vis, (tx + tw, ty + th), (tx + tw, ty + th - corner_len), color, 2)

        # Center crosshair
        cv2.drawMarker(vis, (cx, cy), color, cv2.MARKER_CROSS, 12, 1)

        # Track ID and velocity
        vel = track.get_velocity()
        speed = 0
        if vel is not None:
            vx, vy = vel
            speed = (vx**2 + vy**2)**0.5

        label = f"{label_prefix}-{track.track_id:03d}"
        if speed > 5:
            label += f" {speed:.0f}px/f"

        fs = 0.45
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        cv2.rectangle(vis, (tx, ty - lh - 6), (tx + lw + 4, ty), color, -1)
        cv2.putText(vis, label, (tx + 2, ty - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1)

        # Draw velocity vector
        if speed > 10 and vel is not None:
            end_x = int(cx + vel[0] * 3)
            end_y = int(cy + vel[1] * 3)
            cv2.arrowedLine(vis, (cx, cy), (end_x, end_y), color, 2, tipLength=0.3)

        # Draw trajectory
        if hasattr(track, 'trajectory') and len(track.trajectory) > 1:
            pts = track.trajectory[-30:]  # Last 30 points
            for i in range(1, len(pts)):
                alpha = i / len(pts)
                pt_color = tuple(int(c * alpha) for c in color)
                cv2.line(vis, pts[i-1], pts[i], pt_color, 1)

    # === Status Bar (top) ===
    bar_h = 40
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, vis, 0.3, 0, vis)

    # Left: system name
    cv2.putText(vis, "IR MULTI-TARGET TRACKER", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)

    # Right: time
    time_str = f"T+{int(elapsed_sec)}s  F{frame_num}"
    cv2.putText(vis, time_str, (w - 200, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    # === Stats Bar (bottom) ===
    bar_y = h - 35
    overlay2 = vis.copy()
    cv2.rectangle(overlay2, (0, bar_y), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay2, 0.7, vis, 0.3, 0, vis)

    stats = (f"FPS: {fps_val:.0f}  |  "
             f"ACTIVE: {confirmed}  TENTATIVE: {tentative}  "
             f"LOST: {lost}  OCCLUDED: {occluded}  |  "
             f"TOTAL: {total_tracks_ever}")
    cv2.putText(vis, stats, (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # Resolution indicator
    res_label = f"{w}x{h}"
    cv2.putText(vis, res_label, (w - 120, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    return vis


# ============================================================
# Main Pipeline
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="IR Multi-Target Tracker — Production System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Presets:
  default        Balanced detection and tracking
  low_contrast   For ≤5% contrast IR targets  
  high_speed     For 100+ px/frame targets
  security       Security camera mode (fewer false positives)

Examples:
  python ir_tracker.py --video drone.mp4 --show
  python ir_tracker.py --video security.mov --preset security --strict
  python ir_tracker.py --video thermal.mp4 --preset low_contrast --show
        """,
    )
    parser.add_argument("--video", type=str, required=True, help="Input video path")
    parser.add_argument("--model", type=str, default="models/dronenet_ir_best.pth",
                        help="Model checkpoint path")
    parser.add_argument("--preset", type=str, default="default",
                        choices=list(PRESETS.keys()), help="Configuration preset")
    parser.add_argument("--conf", type=float, default=None,
                        help="Override confidence threshold")
    parser.add_argument("--img-size", type=int, default=320)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--output", type=str, default=None,
                        help="Output video path")
    parser.add_argument("--ir-method", type=str, default=None,
                        choices=["raw", "enhanced", "inverted", "normalized",
                                 "ultra_low_contrast", "histogram_scaled"],
                        help="Override IR preprocessing method")
    parser.add_argument("--show", action="store_true",
                        help="Display live preview window")
    parser.add_argument("--strict", action="store_true",
                        help="Strict filtering (security cameras)")
    parser.add_argument("--export-tracks", type=str, default=None,
                        help="Export track data to JSON file")
    parser.add_argument("--skip-frames", type=int, default=0,
                        help="Process every Nth frame")

    args = parser.parse_args()

    # Load preset
    preset = PRESETS[args.preset]
    conf = args.conf if args.conf is not None else preset["conf"]
    nms = preset["nms"]
    ir_method = args.ir_method if args.ir_method else preset["ir_method"]
    max_tracks = preset["max_tracks"]
    max_age = preset["max_age"]
    max_distance = preset["max_distance"]

    # Validate input
    if not os.path.exists(args.video):
        print(f"❌ Video not found: {args.video}")
        return

    # Set device
    if args.device == "mps" and not torch.backends.mps.is_available():
        args.device = "cpu"
    elif args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    # ── Load Model ──
    print(f"\n{'='*60}")
    print(f"🎯 IR Multi-Target Tracker")
    print(f"{'='*60}")
    print(f"   Preset: {args.preset} — {preset['description']}")

    model = DroneNet(num_classes=1, img_size=args.img_size)
    checkpoint = torch.load(args.model, map_location=args.device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(args.device)
    model.eval()
    print(f"   ✅ Model loaded (epoch {checkpoint.get('epoch', '?')})")

    # ── Initialize Tracker ──
    tracker = ByteTracker(
        max_age=max_age,
        min_hits=15,
        iou_threshold=0.3,
        max_distance=max_distance,
        high_threshold=0.6,
        low_threshold=0.1,
        max_tracks=max_tracks,
    )

    occlusion = OcclusionHandler(
        max_occlusion_frames=max_age,
        velocity_decay=0.98,
        position_uncertainty_growth=2.0,
        reidentification_threshold=0.5,
    )

    print(f"   ✅ Tracker initialized (max {max_tracks} targets, "
          f"{max_age} frame memory)")

    # ── Open Video ──
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {args.video}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Classify resolution
    if width >= 1920:
        res_class = "Full HD"
    elif width >= 1280:
        res_class = "HD"
    elif width >= 720:
        res_class = "SD"
    else:
        res_class = "Sub-SD"

    print(f"   📹 Video: {args.video}")
    print(f"   Resolution: {width}x{height} ({res_class})")
    print(f"   FPS: {video_fps:.1f} | Frames: {total_frames}")
    print(f"   IR preprocessing: {ir_method}")
    print(f"   Confidence: {conf} | Strict: {args.strict}")

    # ── Setup Output ──
    if args.output is None:
        video_path = Path(args.video)
        args.output = str(video_path.parent / f"{video_path.stem}_tracked.mp4")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_fps = video_fps if args.skip_frames == 0 else video_fps / (args.skip_frames + 1)
    writer = cv2.VideoWriter(args.output, fourcc, out_fps, (width, height))

    print(f"   Output: {args.output}")
    print(f"\n🚀 Processing...\n")

    # Reset static position cache for this video
    global _static_position_cache
    _static_position_cache = {}

    # Temporal smoothing buffer (last 5 frames of detections)
    _recent_det_buffer = []

    # ── Processing Loop ──
    frame_count = 0
    total_tracks_ever = 0
    max_concurrent = 0
    start_time = time.time()
    track_data = []  # For JSON export

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        if args.skip_frames > 0 and frame_count % (args.skip_frames + 1) != 0:
            continue

        t0 = time.time()

        # Step 1: IR Preprocessing
        is_ir = is_ir_image(frame)
        if is_ir:
            processed = preprocess_ir_image(frame, method=ir_method)
        else:
            processed = frame

        # Step 2: Detect
        detections = model.detect(processed, conf_threshold=conf, nms_threshold=nms)

        # Step 3: Filter false positives
        detections = filter_detections(detections, height, width, strict=args.strict)

        # Step 4: Convert detections to tracker format (x, y, w, h, conf)
        tracker_dets = []
        for (x1, y1, x2, y2), conf_val, _ in detections:
            w_box = x2 - x1
            h_box = y2 - y1
            if w_box > 0 and h_box > 0:
                tracker_dets.append(((x1, y1, w_box, h_box), conf_val))

        # Step 4b: Temporal smoothing — inject recent detections for missed frames
        # If the model missed the drone this frame but saw it recently,
        # re-inject the last known detection at reduced confidence.
        if len(tracker_dets) == 0 and len(_recent_det_buffer) > 0:
            # Find the most recent non-empty detection set
            for past_dets in reversed(_recent_det_buffer):
                if len(past_dets) > 0:
                    for bbox, c in past_dets:
                        # Re-inject at 80% of original confidence
                        tracker_dets.append((bbox, c * 0.8))
                    break

        # Update rolling buffer (keep last 5 frames)
        _recent_det_buffer.append(
            [((x1, y1, x2 - x1, y2 - y1), conf_val)
             for (x1, y1, x2, y2), conf_val, _ in detections]
        )
        if len(_recent_det_buffer) > 5:
            _recent_det_buffer.pop(0)

        # Step 5: Update tracker
        active_tracks = tracker.update(tracker_dets)

        # Step 6: Handle occlusions
        for track in active_tracks:
            if track.state == TrackState.LOST:
                vel = track.get_velocity()
                if vel is not None:
                    state = track.get_state()
                    if state is not None:
                        bbox = state.bbox
                        occlusion.start_occlusion(
                            track.track_id,
                            (int(bbox[0]), int(bbox[1]),
                             int(bbox[2]), int(bbox[3])),
                            vel,
                            track.confidence,
                        )
            elif track.state == TrackState.CONFIRMED:
                occlusion.end_occlusion(track.track_id)

        occlusion.update_predictions()

        # Step 7: Try to re-identify occluded tracks
        for (x1, y1, x2, y2), conf_val, _ in detections:
            w_box = x2 - x1
            h_box = y2 - y1
            matched_id = occlusion.try_reidentify(
                (x1, y1, w_box, h_box), conf_val
            )

        # Stats
        elapsed = time.time() - t0
        fps_val = 1.0 / max(elapsed, 1e-6)
        confirmed = tracker.confirmed_count
        total_active = tracker.track_count
        total_tracks_ever = max(total_tracks_ever, tracker._next_id - 1)
        max_concurrent = max(max_concurrent, total_active)

        # Store trajectory points on tracks for drawing
        for track in active_tracks:
            if not hasattr(track, 'trajectory'):
                track.trajectory = []
            state = track.get_state()
            if state is not None:
                cx, cy = state.center
                track.trajectory.append((int(cx), int(cy)))
                if len(track.trajectory) > 60:
                    track.trajectory = track.trajectory[-60:]

        # Draw HUD
        elapsed_total = time.time() - start_time
        vis = draw_hud(frame, active_tracks, occlusion,
                       frame_count, fps_val, total_tracks_ever,
                       elapsed_total)

        # Write output
        writer.write(vis)

        # Show preview
        if args.show:
            cv2.imshow("IR Multi-Target Tracker", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n⏹️  Stopped by user")
                break

        # Export track data
        if args.export_tracks:
            for track in active_tracks:
                if track.state in (TrackState.CONFIRMED, TrackState.TENTATIVE):
                    state = track.get_state()
                    if state is not None:
                        vel = track.get_velocity()
                        track_data.append({
                            "frame": frame_count,
                            "track_id": track.track_id,
                            "state": track.state.name if hasattr(track.state, 'name') else str(track.state),
                            "bbox": list(state.bbox),
                            "velocity": list(vel) if vel else [0, 0],
                            "confidence": round(track.confidence, 3),
                        })

        # Progress
        if frame_count % 30 == 0 or frame_count == 1:
            pct = frame_count / max(total_frames, 1) * 100
            print(f"   F{frame_count}/{total_frames} ({pct:.0f}%) | "
                  f"FPS: {fps_val:.0f} | "
                  f"Active: {total_active} Confirmed: {confirmed} | "
                  f"Dets: {len(detections)}", flush=True)

    # ── Cleanup ──
    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    # Export tracks
    if args.export_tracks and track_data:
        with open(args.export_tracks, 'w') as f:
            json.dump({
                "video": args.video,
                "preset": args.preset,
                "total_frames": frame_count,
                "tracks": track_data,
            }, f, indent=2)
        print(f"   📄 Track data exported to: {args.export_tracks}")

    # ── Summary ──
    total_time = time.time() - start_time
    processed = frame_count if args.skip_frames == 0 else frame_count // (args.skip_frames + 1)
    avg_fps = processed / max(total_time, 1)

    print(f"\n{'='*60}")
    print(f"✅ Tracking Complete!")
    print(f"{'='*60}")
    print(f"   Frames processed:     {processed}")
    print(f"   Total runtime:        {total_time:.1f}s")
    print(f"   Average FPS:          {avg_fps:.1f}")
    print(f"   Total tracks created: {total_tracks_ever}")
    print(f"   Max concurrent:       {max_concurrent}")
    print(f"   Resolution:           {width}x{height} ({res_class})")
    print(f"   Output saved to:      {args.output}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
