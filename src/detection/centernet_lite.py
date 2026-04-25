"""
CenterNet-Lite Detector
========================
Lightweight anchor-free object detection using CenterNet architecture.
Designed for FPGA deployment with MobileNetV2 backbone.

Note: This is a simplified implementation for the prototype.
For production, use a trained model with ONNX runtime.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from .background_subtractor import Detection


class MobileNetBlock(nn.Module):
    """Inverted residual block from MobileNetV2."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        expansion: int = 6,
    ):
        super().__init__()
        self.stride = stride
        self.use_residual = (stride == 1 and in_channels == out_channels)
        
        hidden_dim = in_channels * expansion
        
        self.conv = nn.Sequential(
            # Pointwise expansion
            nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # Depthwise
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # Pointwise linear
            nn.Conv2d(hidden_dim, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
    
    def forward(self, x):
        if self.use_residual:
            return x + self.conv(x)
        return self.conv(x)


class CenterNetLiteBackbone(nn.Module):
    """
    Lightweight backbone based on MobileNetV2 for CenterNet.
    Optimized for speed while maintaining detection accuracy.
    """
    
    def __init__(self, input_channels: int = 3):
        super().__init__()
        
        # Initial conv
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )
        
        # MobileNet blocks (simplified for speed)
        self.blocks = nn.Sequential(
            MobileNetBlock(32, 16, stride=1, expansion=1),
            MobileNetBlock(16, 24, stride=2, expansion=6),
            MobileNetBlock(24, 24, stride=1, expansion=6),
            MobileNetBlock(24, 32, stride=2, expansion=6),
            MobileNetBlock(32, 32, stride=1, expansion=6),
            MobileNetBlock(32, 64, stride=2, expansion=6),
            MobileNetBlock(64, 64, stride=1, expansion=6),
            MobileNetBlock(64, 96, stride=1, expansion=6),
        )
        
        # Feature output channel
        self.out_channels = 96
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.blocks(x)
        return x


class CenterNetLiteHead(nn.Module):
    """
    CenterNet detection head for object center and size prediction.
    
    Outputs:
        - Heatmap: Object center probability
        - Size: Width and height of objects
        - Offset: Sub-pixel offset for center refinement
    """
    
    def __init__(
        self,
        in_channels: int,
        num_classes: int = 1,  # Single class for general targets
        head_channels: int = 64,
    ):
        super().__init__()
        
        # Shared feature extraction
        self.shared = nn.Sequential(
            nn.Conv2d(in_channels, head_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(head_channels),
            nn.ReLU(inplace=True),
        )
        
        # Heatmap head (object centers)
        self.hm_head = nn.Sequential(
            nn.Conv2d(head_channels, head_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_channels, num_classes, 1),
        )
        
        # Size head (width, height)
        self.wh_head = nn.Sequential(
            nn.Conv2d(head_channels, head_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_channels, 2, 1),
        )
        
        # Offset head (sub-pixel refinement)
        self.offset_head = nn.Sequential(
            nn.Conv2d(head_channels, head_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_channels, 2, 1),
        )
    
    def forward(self, x):
        x = self.shared(x)
        
        heatmap = torch.sigmoid(self.hm_head(x))
        wh = self.wh_head(x)
        offset = self.offset_head(x)
        
        return heatmap, wh, offset


class CenterNetLiteModel(nn.Module):
    """
    Complete CenterNet-Lite model.
    
    Architecture:
        MobileNetV2 Backbone → Upsampling → Detection Heads
    """
    
    def __init__(
        self,
        input_channels: int = 3,
        num_classes: int = 1,
    ):
        super().__init__()
        
        self.backbone = CenterNetLiteBackbone(input_channels)
        
        # Upsample to increase output resolution
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(96, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        
        self.head = CenterNetLiteHead(32, num_classes)
    
    def forward(self, x):
        features = self.backbone(x)
        features = self.upsample(features)
        heatmap, wh, offset = self.head(features)
        return heatmap, wh, offset


class CenterNetLite:
    """
    CenterNet-Lite detector for multi-target detection.
    
    Features:
    - Lightweight architecture suitable for FPGA
    - Anchor-free detection (simpler than YOLO)
    - Keypoint-based center detection
    - INT8 quantization ready
    
    Example:
        >>> detector = CenterNetLite(input_size=(320, 320))
        >>> detections = detector.detect(frame)
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        input_size: Tuple[int, int] = (320, 320),
        confidence_threshold: float = 0.3,
        nms_threshold: float = 0.4,
        max_detections: int = 300,
        device: str = "mps",  # Apple Metal
    ):
        """
        Initialize CenterNet-Lite detector.
        
        Args:
            model_path: Path to trained model weights (ONNX or PyTorch)
            input_size: Input size (width, height)
            confidence_threshold: Minimum confidence for detections
            nms_threshold: NMS IoU threshold
            max_detections: Maximum number of detections
            device: Device to run on ("cpu", "mps", "cuda")
        """
        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.max_detections = max_detections
        
        # Set device
        if device == "mps" and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif device == "cuda" and torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        
        # Initialize model
        self.model = CenterNetLiteModel(input_channels=3, num_classes=1)
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Load weights if provided
        if model_path and Path(model_path).exists():
            self._load_weights(model_path)
        
        # For ONNX runtime (optional)
        self.onnx_session = None
    
    def _load_weights(self, path: str) -> None:
        """Load model weights."""
        if path.endswith('.onnx'):
            self._load_onnx(path)
        else:
            checkpoint = torch.load(path, map_location=self.device)
            self.model.load_state_dict(checkpoint)
    
    def _load_onnx(self, path: str) -> None:
        """Load ONNX model for faster inference."""
        try:
            import onnxruntime as ort
            self.onnx_session = ort.InferenceSession(path)
        except ImportError:
            print("ONNX runtime not available, using PyTorch model")
    
    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess frame for inference.
        
        Args:
            frame: Input BGR frame
            
        Returns:
            Preprocessed tensor
        """
        # Resize
        resized = cv2.resize(frame, self.input_size)
        
        # Convert BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize to 0-1
        normalized = rgb.astype(np.float32) / 255.0
        
        # HWC to CHW
        transposed = np.transpose(normalized, (2, 0, 1))
        
        # Add batch dimension
        batched = np.expand_dims(transposed, axis=0)
        
        return batched
    
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect objects in frame.
        
        Args:
            frame: Input BGR frame
            
        Returns:
            List of Detection objects
        """
        original_h, original_w = frame.shape[:2]
        
        # Preprocess
        input_tensor = self.preprocess(frame)
        
        # Inference
        if self.onnx_session:
            outputs = self._inference_onnx(input_tensor)
        else:
            outputs = self._inference_pytorch(input_tensor)
        
        heatmap, wh, offset = outputs
        
        # Post-process
        detections = self._postprocess(
            heatmap, wh, offset,
            (original_w, original_h)
        )
        
        return detections
    
    def _inference_pytorch(
        self,
        input_tensor: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run PyTorch inference."""
        with torch.no_grad():
            x = torch.from_numpy(input_tensor).to(self.device)
            heatmap, wh, offset = self.model(x)
            
            return (
                heatmap.cpu().numpy(),
                wh.cpu().numpy(),
                offset.cpu().numpy()
            )
    
    def _inference_onnx(
        self,
        input_tensor: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run ONNX inference."""
        outputs = self.onnx_session.run(
            None,
            {"input": input_tensor}
        )
        return outputs
    
    def _postprocess(
        self,
        heatmap: np.ndarray,
        wh: np.ndarray,
        offset: np.ndarray,
        original_size: Tuple[int, int],
    ) -> List[Detection]:
        """
        Post-process model outputs to get detections.
        
        Args:
            heatmap: Object center probability map
            wh: Width and height predictions
            offset: Sub-pixel offset predictions
            original_size: Original frame size (width, height)
            
        Returns:
            List of Detection objects
        """
        # Get heatmap dimensions
        batch, num_classes, h, w = heatmap.shape
        
        # Flatten heatmap
        heatmap = heatmap[0, 0]  # Single class
        
        # Find local maxima (peaks)
        peaks = self._find_peaks(heatmap)
        
        # Scale factors
        scale_x = original_size[0] / self.input_size[0]
        scale_y = original_size[1] / self.input_size[1]
        
        # Output scale (due to downsampling in model)
        output_scale_x = self.input_size[0] / w
        output_scale_y = self.input_size[1] / h
        
        detections = []
        
        for cy, cx, score in peaks:
            if score < self.confidence_threshold:
                continue
            
            if len(detections) >= self.max_detections:
                break
            
            # Get width and height
            width = wh[0, 0, cy, cx] * output_scale_x
            height = wh[0, 1, cy, cx] * output_scale_y
            
            # Get offset
            off_x = offset[0, 0, cy, cx]
            off_y = offset[0, 1, cy, cx]
            
            # Calculate center in input coordinates
            center_x = (cx + off_x) * output_scale_x
            center_y = (cy + off_y) * output_scale_y
            
            # Scale to original image
            center_x *= scale_x
            center_y *= scale_y
            width *= scale_x
            height *= scale_y
            
            # Convert to bounding box
            x = int(center_x - width / 2)
            y = int(center_y - height / 2)
            w = int(width)
            h_box = int(height)
            
            # Clamp to image bounds
            x = max(0, min(x, original_size[0] - 1))
            y = max(0, min(y, original_size[1] - 1))
            w = min(w, original_size[0] - x)
            h_box = min(h_box, original_size[1] - y)
            
            if w > 0 and h_box > 0:
                detection = Detection(
                    bbox=(x, y, w, h_box),
                    confidence=float(score),
                    center=(int(center_x), int(center_y)),
                    area=w * h_box,
                )
                detections.append(detection)
        
        # Apply NMS
        detections = self._apply_nms(detections)
        
        return detections
    
    def _find_peaks(
        self,
        heatmap: np.ndarray,
        kernel_size: int = 3,
    ) -> List[Tuple[int, int, float]]:
        """
        Find local maxima in heatmap.
        
        Returns list of (y, x, score) tuples.
        """
        # Apply max pooling to find local maxima
        pad = kernel_size // 2
        heatmap_padded = np.pad(heatmap, pad, mode='constant', constant_values=0)
        
        h, w = heatmap.shape
        peaks = []
        
        for y in range(h):
            for x in range(w):
                local_max = np.max(
                    heatmap_padded[y:y+kernel_size, x:x+kernel_size]
                )
                score = heatmap[y, x]
                
                if score == local_max and score > self.confidence_threshold:
                    peaks.append((y, x, float(score)))
        
        # Sort by score
        peaks.sort(key=lambda x: x[2], reverse=True)
        
        return peaks[:self.max_detections]
    
    def _apply_nms(self, detections: List[Detection]) -> List[Detection]:
        """Apply Non-Maximum Suppression."""
        if len(detections) == 0:
            return []
        
        # Convert to format for NMS
        boxes = np.array([
            [d.x, d.y, d.x + d.w, d.y + d.h]
            for d in detections
        ])
        scores = np.array([d.confidence for d in detections])
        
        # Apply OpenCV NMS
        indices = cv2.dnn.NMSBoxes(
            boxes.tolist(),
            scores.tolist(),
            self.confidence_threshold,
            self.nms_threshold
        )
        
        if len(indices) > 0:
            indices = indices.flatten()
            return [detections[i] for i in indices]
        
        return []
    
    def export_onnx(self, path: str) -> None:
        """
        Export model to ONNX format for FPGA deployment.
        
        Args:
            path: Output path for ONNX file
        """
        dummy_input = torch.randn(
            1, 3, self.input_size[1], self.input_size[0]
        ).to(self.device)
        
        torch.onnx.export(
            self.model,
            dummy_input,
            path,
            input_names=["input"],
            output_names=["heatmap", "wh", "offset"],
            dynamic_axes={
                "input": {0: "batch"},
                "heatmap": {0: "batch"},
                "wh": {0: "batch"},
                "offset": {0: "batch"},
            },
            opset_version=11,
        )
        print(f"Model exported to {path}")


# Simple detector for when CNN is not needed
class SimpleContourDetector:
    """
    Simple contour-based detector.
    
    Uses thresholding and contour detection for basic object detection.
    Very fast and FPGA-friendly, but less accurate.
    """
    
    def __init__(
        self,
        threshold: int = 127,
        min_area: int = 100,
        max_area: int = 50000,
        adaptive: bool = True,
    ):
        self.threshold = threshold
        self.min_area = min_area
        self.max_area = max_area
        self.adaptive = adaptive
    
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Detect objects using contours."""
        # Convert to grayscale
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        
        # Apply threshold
        if self.adaptive:
            binary = cv2.adaptiveThreshold(
                gray, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                11, 2
            )
        else:
            _, binary = cv2.threshold(gray, self.threshold, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        detections = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area or area > self.max_area:
                continue
            
            x, y, w, h = cv2.boundingRect(contour)
            moments = cv2.moments(contour)
            
            if moments["m00"] > 0:
                cx = int(moments["m10"] / moments["m00"])
                cy = int(moments["m01"] / moments["m00"])
            else:
                cx = x + w // 2
                cy = y + h // 2
            
            detection = Detection(
                bbox=(x, y, w, h),
                confidence=0.5,
                center=(cx, cy),
                area=int(area),
                contour=contour
            )
            detections.append(detection)
        
        return detections
