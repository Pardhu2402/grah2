#!/usr/bin/env python3
"""
Drone Region Highlighting — Background Removal
================================================
Purpose: Remove the background from each video frame and show ONLY
the regions where drones are detected.

Two modes:
  Mode 1 — DETECTION MASK:
    Run DroneNet on each frame. Black out everything outside the
    detected bounding boxes. Only drone regions remain visible.

  Mode 2 — BACKGROUND SUBTRACTION:
    Compare consecutive frames. Pixels that changed significantly
    are highlighted (moving objects). Stationary background disappears.
    Works even before running DroneNet — useful for fast pre-screening.

  Mode 3 — COMBINED (default):
    Run both modes and output a 3-panel side-by-side video:
    [Original] | [Background Subtraction] | [Detection Mask]

Usage:
    python3 drone_highlight.py --video <path> --mode combined
    python3 drone_highlight.py --video <path> --mode mask
    python3 drone_highlight.py --video <path> --mode subtract

Author: DroneNet Project
"""

import cv2
import numpy as np
import argparse
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.models.dronenet import DroneNet
import torch


# ============================================================
# IR Preprocessing (same pipeline as ir_tracker.py)
# ============================================================

def preprocess_ir(frame: np.ndarray) -> np.ndarray:
    """Convert frame to IR-ready 3-channel image for DroneNet."""
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame.copy()

    # Min-max stretch
    p_low  = np.percentile(gray, 1)
    p_high = np.percentile(gray, 99)
    if p_high - p_low < 10:
        scaled = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    else:
        scaled = np.clip(
            (gray.astype(float) - p_low) / (p_high - p_low) * 255, 0, 255
        ).astype(np.uint8)

    # CLAHE
    clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(scaled)

    return cv2.merge([enhanced, enhanced, enhanced])


# ============================================================
# Load Model
# ============================================================

def load_model(model_path: str, device: str) -> DroneNet:
    model = DroneNet(num_classes=1, img_size=320)
    checkpoint = torch.load(model_path, map_location=device)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model


def detect(model, frame_bgr: np.ndarray, img_size: int,
           device: str, conf: float = 0.3):
    """Run DroneNet and return list of (x1, y1, x2, y2) boxes."""
    processed = preprocess_ir(frame_bgr)
    h, w = frame_bgr.shape[:2]

    resized = cv2.resize(processed, (img_size, img_size))
    tensor  = torch.from_numpy(resized).float().permute(2, 0, 1).unsqueeze(0)
    tensor  = tensor / 255.0
    tensor  = tensor.to(device)

    with torch.no_grad():
        outputs = model(tensor)

    boxes = []
    for level in ["p2", "p3", "p4"]:
        stride  = {"p2": 4, "p3": 8, "p4": 16}[level]
        heatmap = outputs[level]["heatmap"][0, 0].cpu().numpy()
        offset  = outputs[level]["offset"][0].cpu().numpy()
        size_m  = outputs[level]["size"][0].cpu().numpy()

        fh, fw = heatmap.shape
        for fy in range(fh):
            for fx in range(fw):
                score = heatmap[fy, fx]
                if score < conf:
                    continue
                cx  = (fx + offset[0, fy, fx]) * stride
                cy  = (fy + offset[1, fy, fx]) * stride
                bw  = size_m[0, fy, fx] * stride
                bh  = size_m[1, fy, fx] * stride
                scale_x = w / img_size
                scale_y = h / img_size
                x1 = int((cx - bw / 2) * scale_x)
                y1 = int((cy - bh / 2) * scale_y)
                x2 = int((cx + bw / 2) * scale_x)
                y2 = int((cy + bh / 2) * scale_y)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if (x2 - x1) >= 14 and (y2 - y1) >= 14:
                    boxes.append((x1, y1, x2, y2, float(score)))

    return boxes


# ============================================================
# Mode 1: Detection Mask
# ============================================================

def apply_detection_mask(frame: np.ndarray, boxes: list,
                          padding: int = 20,
                          persistent_boxes: list = None) -> np.ndarray:
    """
    Black out everything EXCEPT the detected drone regions.
    Each bounding box region is kept; everything else → black.
    persistent_boxes: last-seen boxes to keep displayed even when
    current frame has no fresh detection (removes flicker).
    """
    # Use persistent boxes if no fresh detection this frame
    display_boxes = boxes if boxes else (persistent_boxes or [])

    if not display_boxes:
        # Truly nothing seen — show dimmed original for context
        return cv2.addWeighted(frame, 0.15,
                               np.zeros_like(frame), 0.85, 0)

    h, w = frame.shape[:2]
    result = np.zeros_like(frame)

    for (x1, y1, x2, y2, score) in display_boxes:
        # Add padding around bounding box
        x1p = max(0, x1 - padding)
        y1p = max(0, y1 - padding)
        x2p = min(w, x2 + padding)
        y2p = min(h, y2 + padding)

        # Copy that region from original frame
        result[y1p:y2p, x1p:x2p] = frame[y1p:y2p, x1p:x2p]

        # Draw green box around drone
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(result, f"DRONE {score:.2f}",
                    (x1, max(y1 - 8, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1,
                    cv2.LINE_AA)

    return result


# ============================================================
# Mode 2: Background Subtraction
# ============================================================

def create_bg_subtractor() -> cv2.BackgroundSubtractor:
    """
    MOG2 background subtractor:
    - Learns the background from the first N frames
    - Highlights pixels that change from the learned background
    - Moving objects (drones) appear white on black background
    """
    return cv2.createBackgroundSubtractorMOG2(
        history=50,         # learn background from 50 frames
        varThreshold=25,    # sensitivity — lower = more sensitive
        detectShadows=False # we don't care about shadows in IR
    )


def apply_bg_subtraction(frame: np.ndarray,
                          subtractor: cv2.BackgroundSubtractor,
                          original: np.ndarray,
                          min_area: int = 40) -> np.ndarray:
    """
    Apply background subtraction and highlight moving regions.
    Returns frame showing only moving objects on black background.
    Glitter-free: noisy tiny blobs are removed by contour area filter.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame

    # Get foreground mask (moving pixels = white, background = black)
    fg_mask = subtractor.apply(gray)

    # Step 1 — Aggressive morphological cleanup
    kernel_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (6, 6))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN,  kernel_open)   # remove tiny specs
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel_close)  # fill holes
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_DILATE, kernel_open, iterations=2)

    # Step 2 — Remove tiny noise blobs by minimum contour area
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    clean_mask = np.zeros_like(fg_mask)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(clean_mask, [cnt], -1, 255, cv2.FILLED)
    fg_mask = clean_mask

    # Step 3 — Smooth the mask edges with Gaussian blur to remove hard flicker edges
    fg_mask_smooth = cv2.GaussianBlur(fg_mask, (5, 5), 0)

    # Apply mask to original frame — only show moving regions
    # Use smooth mask as float weight for soft blending
    weight = fg_mask_smooth.astype(float) / 255.0
    weight_3ch = np.stack([weight, weight, weight], axis=2)
    black = np.zeros_like(original, dtype=float)
    result = (original.astype(float) * weight_3ch + black * (1 - weight_3ch)).astype(np.uint8)

    # Faint green tint on moving regions
    green_overlay        = np.zeros_like(original)
    green_overlay[:, :, 1] = fg_mask_smooth
    cv2.addWeighted(result, 1.0, green_overlay, 0.35, 0, result)

    return result, fg_mask


# ============================================================
# Mode 3: Combined — 3-panel side by side
# ============================================================

def make_panel(original: np.ndarray,
               bg_sub: np.ndarray,
               det_mask: np.ndarray,
               frame_num: int,
               num_detections: int) -> np.ndarray:
    """Stack 3 panels side by side with labels."""
    h, w = original.shape[:2]

    def add_label(img, text, color=(255, 255, 255)):
        out = img.copy()
        cv2.rectangle(out, (0, 0), (w, 24), (0, 0, 0), -1)
        cv2.putText(out, text, (6, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        return out

    p1 = add_label(original,  f"ORIGINAL   Frame {frame_num}")
    p2 = add_label(bg_sub,    "BACKGROUND SUBTRACTION", (0, 255, 180))
    p3 = add_label(det_mask,  f"DETECTION MASK  [{num_detections} targets]",
                   (0, 255, 0) if num_detections > 0 else (100, 100, 100))

    combined = np.hstack([p1, p2, p3])
    return combined


# ============================================================
# Main Processing Loop
# ============================================================

def process_video(args):
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {args.video}")
        return

    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 25
    w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print("=" * 60)
    print("🎯 Drone Background Removal & Highlighting")
    print("=" * 60)
    print(f"  Video  : {args.video}")
    print(f"  Frames : {total}  |  FPS: {fps:.1f}  |  Res: {w}x{h}")
    print(f"  Mode   : {args.mode}")
    print(f"  Conf   : {args.conf}")

    # Device
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print(f"  Device : {device}")

    # Load model
    print("\n  Loading DroneNet...")
    model = load_model(args.model, device)
    print("  ✅ Model loaded")

    # Background subtractor
    bg_sub = create_bg_subtractor()

    # Temporal persistence — keep last seen boxes for N frames to stop flicker
    PERSIST_FRAMES  = 8      # show last detection for 8 frames
    persistent_boxes = []
    persist_counter  = 0

    # Output video
    vid_path = Path(args.video)
    out_name = vid_path.stem + f"_highlighted_{args.mode}.mp4"
    out_path = str(vid_path.parent / out_name)

    out_w = w * 3 if args.mode == "combined" else w
    writer = cv2.VideoWriter(out_path,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (out_w, h))

    frame_num    = 0
    total_dets   = 0
    frames_w_det = 0

    print(f"\n🚀 Processing {total} frames...\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_num += 1

        # Background subtraction (stabilized)
        bg_result, fg_mask = apply_bg_subtraction(frame, bg_sub, frame)

        # Detection (every frame)
        boxes = detect(model, frame, args.img_size, device, args.conf)
        total_dets += len(boxes)
        if boxes:
            frames_w_det  += 1
            persistent_boxes = boxes      # update persistent
            persist_counter  = PERSIST_FRAMES
        else:
            if persist_counter > 0:
                persist_counter -= 1
            else:
                persistent_boxes = []     # clear after timeout

        # Detection mask — uses persistent boxes to prevent flicker
        det_result = apply_detection_mask(frame, boxes,
                                          padding=args.padding,
                                          persistent_boxes=persistent_boxes)

        # Write output
        if args.mode == "combined":
            panel = make_panel(frame, bg_result, det_result, frame_num, len(boxes))
            writer.write(panel)
        elif args.mode == "mask":
            writer.write(det_result)
        elif args.mode == "subtract":
            writer.write(bg_result)

        if frame_num % 30 == 0 or frame_num == 1:
            pct = frame_num / max(total, 1) * 100
            print(f"  F{frame_num}/{total} ({pct:.0f}%) | "
                  f"Detections this frame: {len(boxes)}")

    cap.release()
    writer.release()

    print("\n" + "=" * 60)
    print("✅  Processing Complete!")
    print("=" * 60)
    print(f"  Frames processed   : {frame_num}")
    print(f"  Frames with drone  : {frames_w_det}")
    print(f"  Total detections   : {total_dets}")
    print(f"  Output saved to    : {out_path}")
    print("=" * 60)


# ============================================================
# Args
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Drone background removal and region highlighting"
    )
    p.add_argument("--video",    required=True,  help="Input video path")
    p.add_argument("--model",    default="models/dronenet_ir_best.pth")
    p.add_argument("--mode",     default="combined",
                   choices=["combined", "mask", "subtract"],
                   help="Output mode")
    p.add_argument("--conf",     type=float, default=0.3,
                   help="Detection confidence threshold")
    p.add_argument("--img-size", type=int,   default=320, dest="img_size")
    p.add_argument("--padding",  type=int,   default=20,
                   help="Pixels of padding around detected box")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process_video(args)
