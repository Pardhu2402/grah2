"""
DroneNet Detector Integration
==============================
Integrates the trained DroneNet model into the detection pipeline.
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from typing import List, Tuple, Optional
import sys

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.dronenet import DroneNet


class DroneNetDetector:
    """
    Wrapper for DroneNet to integrate with the tracking pipeline.
    Uses the trained model to detect drones in video frames.
    """
    
    def __init__(
        self,
        model_path: str = "models/dronenet_best.pth",
        conf_threshold: float = 0.3,
        nms_threshold: float = 0.5,
        device: str = "mps",
        img_size: int = 320,
        scale_factor: float = 1.0,  # Scale input frames for faster processing
    ):
        """
        Initialize DroneNet detector.
        
        Args:
            model_path: Path to trained model weights
            conf_threshold: Confidence threshold for detections
            nms_threshold: NMS IoU threshold
            device: Device to run on (mps, cuda, cpu)
            img_size: Input image size for model
            scale_factor: Scale input frames (0.5 = half size, faster)
        """
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.img_size = img_size
        self.scale_factor = scale_factor
        
        # Set device
        if device == "mps" and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif device == "cuda" and torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        
        print(f"🔧 DroneNet Detector initialized on {self.device}")
        
        # Load model
        self.model = DroneNet(num_classes=1, img_size=img_size)
        
        model_file = Path(model_path)
        if model_file.exists():
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✅ Loaded trained weights from {model_path}")
            print(f"   Best loss: {checkpoint.get('loss', 'N/A')}")
        else:
            print(f"⚠️  No trained weights found at {model_path}")
            print("   Using untrained model (results may be poor)")
        
        self.model.to(self.device)
        self.model.eval()
    
    def detect(
        self,
        frame: np.ndarray,
    ) -> List[Tuple[int, int, int, int, float]]:
        """
        Detect drones in a frame.
        
        Args:
            frame: BGR image (numpy array)
            
        Returns:
            List of detections as (x1, y1, x2, y2, confidence)
        """
        # Scale frame for faster processing
        orig_h, orig_w = frame.shape[:2]
        if self.scale_factor != 1.0:
            scaled_frame = cv2.resize(frame, None, fx=self.scale_factor, fy=self.scale_factor)
        else:
            scaled_frame = frame
        
        # Get detections from model
        detections = self.model.detect(
            scaled_frame,
            conf_threshold=self.conf_threshold,
            nms_threshold=self.nms_threshold,
        )
        
        # Scale detections back to original resolution
        scale_x = orig_w / scaled_frame.shape[1]
        scale_y = orig_h / scaled_frame.shape[0]
        
        # Convert to expected format with STRICT drone-only filtering
        results = []
        for bbox, conf, cls_id in detections:
            x1, y1, x2, y2 = bbox
            # Scale back to original resolution
            x1 = int(x1 * scale_x)
            y1 = int(y1 * scale_y)
            x2 = int(x2 * scale_x)
            y2 = int(y2 * scale_y)
            
            # Calculate box dimensions
            w = x2 - x1
            h = y2 - y1
            
            if w <= 0 or h <= 0:
                continue
            
            # ===== STRICT DRONE-ONLY FILTERING =====
            
            # 1. Aspect ratio: drones are compact, roughly square (0.4 to 2.5)
            #    Hands/arms are elongated, birds can be stretched
            aspect_ratio = w / h
            if aspect_ratio < 0.4 or aspect_ratio > 2.5:
                continue  # Too elongated = NOT a drone
            
            # 2. Size limits: drones appear as small-medium objects
            frame_area = orig_w * orig_h
            box_area = w * h
            
            # Too large = hands, people, background (>25% of frame)
            if box_area > frame_area * 0.25:
                continue
            
            # Too small = noise, dust, artifacts
            if w < 20 or h < 20:
                continue
            
            # 3. Position filter: reject detections at extreme edges (often UI/noise)
            margin = 10
            if x1 < margin or y1 < margin:
                if x2 - x1 > orig_w * 0.3 or y2 - y1 > orig_h * 0.3:
                    continue  # Large box at edge = likely overlay/hand
            
            # 4. Squareness check: drones tend to have similar width/height
            #    Very rectangular = likely bird or hand
            squareness = min(w, h) / max(w, h)
            if squareness < 0.35:
                continue  # Too rectangular
            
            results.append((x1, y1, x2, y2, conf))
        
        return results
    
    def detect_with_visualization(
        self,
        frame: np.ndarray,
        draw: bool = True,
    ) -> Tuple[np.ndarray, List[Tuple]]:
        """
        Detect drones and optionally draw bounding boxes.
        
        Args:
            frame: BGR image
            draw: Whether to draw detections on frame
            
        Returns:
            (annotated_frame, detections)
        """
        detections = self.detect(frame)
        
        if draw:
            annotated = frame.copy()
            for x1, y1, x2, y2, conf in detections:
                # Draw bounding box
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw label
                label = f"Drone {conf:.2f}"
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(annotated, (x1, y1 - 20), (x1 + w + 4, y1), (0, 255, 0), -1)
                cv2.putText(annotated, label, (x1 + 2, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            
            return annotated, detections
        
        return frame, detections


def test_detector():
    """Test the detector on an image."""
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--model", type=str, default="models/dronenet_best.pth")
    parser.add_argument("--threshold", type=float, default=0.3)
    args = parser.parse_args()
    
    # Load image
    image = cv2.imread(args.image)
    if image is None:
        print(f"Could not load image: {args.image}")
        return
    
    # Create detector
    detector = DroneNetDetector(
        model_path=args.model,
        conf_threshold=args.threshold,
    )
    
    # Detect
    annotated, detections = detector.detect_with_visualization(image)
    
    print(f"Found {len(detections)} drones")
    for i, (x1, y1, x2, y2, conf) in enumerate(detections):
        print(f"  {i+1}. Box: ({x1}, {y1}) - ({x2}, {y2}), Conf: {conf:.3f}")
    
    # Show result
    cv2.imshow("Detections", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    test_detector()
