#!/usr/bin/env python3
"""
IR Image Preprocessing for Drone Detection
Normalizes IR/thermal images to match the model's expected input format.
"""

import cv2
import numpy as np


def is_ir_image(frame):
    """
    Detect if an image is IR/thermal (grayscale) or RGB.
    """
    if len(frame.shape) == 2:
        return True  # Single channel = grayscale
    
    if frame.shape[2] == 1:
        return True
    
    # Check if all channels are nearly identical (grayscale stored as BGR)
    b, g, r = cv2.split(frame)
    if np.allclose(b, g, atol=5) and np.allclose(g, r, atol=5):
        return True
    
    return False


def preprocess_ir_image(frame, method='enhanced'):
    """
    Preprocess IR image for better drone detection.
    
    Methods:
    - 'raw': Just normalize to 3-channel BGR
    - 'enhanced': Apply CLAHE for contrast enhancement
    - 'inverted': Invert intensities (if drones appear dark)
    - 'normalized': Full normalization pipeline
    - 'ultra_low_contrast': Multi-stage enhancement for ≤5% contrast targets
    """
    # Convert to grayscale if not already
    if len(frame.shape) == 3 and frame.shape[2] == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    
    if method == 'raw':
        # Just convert back to 3-channel
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    
    elif method == 'enhanced':
        # Apply CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    
    elif method == 'inverted':
        # Invert the image (hot spots become dark, useful for some IR cameras)
        inverted = 255 - gray
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(inverted)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    
    elif method == 'histogram_scaled':
        # ═══════════════════════════════════════════════════════
        # EXACT match to training preprocessing in
        # histogram_scale_dataset.py — use this with retrained v2
        # model for correct inference.
        #
        # Step 1: Percentile-based min-max stretch (p1 → p99)
        # Step 2: CLAHE with clipLimit=2.0, tileGrid=8×8
        # ═══════════════════════════════════════════════════════
        p_low  = np.percentile(gray, 1)
        p_high = np.percentile(gray, 99)
        if p_high - p_low < 10:
            scaled = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        else:
            scaled = np.clip(
                (gray.astype(np.float32) - p_low) / (p_high - p_low) * 255,
                0, 255
            ).astype(np.uint8)
        clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(scaled)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    elif method == 'normalized':
        # Full normalization pipeline
        equalized = cv2.equalizeHist(gray)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(equalized)
        normalized = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)
        return cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR)
    
    elif method == 'ultra_low_contrast':
        # Multi-stage enhancement for ≤5% contrast targets
        # Stage 1: Adaptive percentile stretching
        p_low, p_high = np.percentile(gray, [1, 99])
        if p_high - p_low < 13:  # Less than 5% of 255
            p_low, p_high = np.percentile(gray, [0.5, 99.5])
        stretched = np.clip((gray.astype(np.float32) - p_low) / max(p_high - p_low, 1) * 255, 0, 255).astype(np.uint8)
        
        # Stage 2: Multi-scale CLAHE (fine + coarse + extra-fine)
        clahe_fine = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))
        clahe_mid = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        clahe_coarse = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(16, 16))
        
        e1 = clahe_fine.apply(stretched)
        e2 = clahe_mid.apply(stretched)
        e3 = clahe_coarse.apply(stretched)
        
        # Weighted blend: emphasize fine detail (small targets) more
        blended = np.clip(0.5 * e1.astype(np.float32) + 
                         0.3 * e2.astype(np.float32) + 
                         0.2 * e3.astype(np.float32), 0, 255).astype(np.uint8)
        
        # Stage 3: Top-hat morphological filter (extract small bright features)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        tophat = cv2.morphologyEx(blended, cv2.MORPH_TOPHAT, kernel)
        
        # Combine: original enhanced + boosted small features
        result = np.clip(blended.astype(np.float32) + 2.0 * tophat.astype(np.float32), 0, 255).astype(np.uint8)
        
        return cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
    
    else:
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def detect_ir_drone(frame, conf_threshold=0.5):
    """
    Detect drones in IR images using bright spot detection.
    Drones in IR typically appear as bright (hot) objects against dark sky.
    
    Returns list of (x1, y1, x2, y2, confidence) for potential drone locations.
    """
    # Convert to grayscale
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame.copy()
    
    h, w = gray.shape
    
    # Focus on sky region (upper 60% of image where drones fly)
    sky_height = int(h * 0.6)
    sky_region = gray[:sky_height, :]
    
    # Find bright spots in sky (top 99th percentile)
    sky_threshold = np.percentile(sky_region, 99)
    
    # Create binary mask of bright spots
    _, binary = cv2.threshold(sky_region, int(sky_threshold), 255, cv2.THRESH_BINARY)
    
    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    detections = []
    for contour in contours:
        area = cv2.contourArea(contour)
        
        # Filter by area (5-2000 pixels - reasonable drone size range)
        if 5 < area < 2000:
            x, y, bw, bh = cv2.boundingRect(contour)
            
            # Drone shape check: not too elongated
            aspect_ratio = max(bw, bh) / max(1, min(bw, bh))
            if aspect_ratio > 5:  # Too elongated = probably not a drone
                continue
            
            # Calculate confidence based on brightness and size
            roi = sky_region[y:y+bh, x:x+bw]
            brightness = np.mean(roi) / 255.0
            
            # Confidence: combine brightness and area appropriateness
            size_score = min(area / 100, 1.0)  # Larger = more confident, caps at 100px
            confidence = (brightness * 0.6) + (size_score * 0.4)
            
            if confidence < conf_threshold:
                continue
            
            # Add padding around detection
            padding = 5
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(w, x + bw + padding)
            y2 = min(sky_height, y + bh + padding)
            
            detections.append((x1, y1, x2, y2, confidence))
    
    # Sort by confidence (highest first)
    detections.sort(key=lambda d: d[4], reverse=True)
    
    return detections


if __name__ == "__main__":
    # Test on the IR image
    print("Testing IR drone detection on original.jpg...")
    
    img = cv2.imread('data/sample_videos/original.jpg')
    print(f"Image shape: {img.shape}")
    print(f"Is IR image: {is_ir_image(img)}")
    
    # Test IR drone detection
    detections = detect_ir_drone(img, conf_threshold=0.3)
    print(f"\nDrones detected: {len(detections)}")
    for i, (x1, y1, x2, y2, conf) in enumerate(detections):
        print(f"  {i+1}. Box: ({x1}, {y1}) - ({x2}, {y2}), Confidence: {conf:.2f}")
    
    # Draw detections
    result = img.copy()
    for x1, y1, x2, y2, conf in detections:
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(result, f"Drone {conf:.2f}", (x1, y1-5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    cv2.imwrite('data/sample_videos/original_ir_detected_final.jpg', result)
    print("\nSaved result to: data/sample_videos/original_ir_detected_final.jpg")
