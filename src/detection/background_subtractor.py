"""
Background Subtractor
======================
Detects moving objects by separating foreground from background.
Primary detection method for aerial surveillance - fast and FPGA-friendly.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class Detection:
    """Represents a single detection."""
    bbox: Tuple[int, int, int, int]  # x, y, width, height
    confidence: float
    center: Tuple[int, int]
    area: int
    contour: Optional[np.ndarray] = None
    
    @property
    def x(self) -> int:
        return self.bbox[0]
    
    @property
    def y(self) -> int:
        return self.bbox[1]
    
    @property
    def w(self) -> int:
        return self.bbox[2]
    
    @property
    def h(self) -> int:
        return self.bbox[3]
    
    @property
    def x1y1x2y2(self) -> Tuple[int, int, int, int]:
        """Get bounding box as (x1, y1, x2, y2)."""
        return (self.x, self.y, self.x + self.w, self.y + self.h)
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "bbox": self.bbox,
            "confidence": self.confidence,
            "center": self.center,
            "area": self.area,
        }


class BackgroundSubtractor:
    """
    Background subtraction for moving object detection.
    
    Uses MOG2 or KNN algorithm to model background and detect foreground.
    Highly efficient and suitable for FPGA implementation.
    
    Example:
        >>> bg_sub = BackgroundSubtractor(method="MOG2")
        >>> detections = bg_sub.detect(frame)
        >>> for det in detections:
        ...     print(f"Target at {det.center}")
    """
    
    def __init__(
        self,
        method: str = "MOG2",
        history: int = 500,
        var_threshold: float = 16,
        detect_shadows: bool = False,
        learning_rate: float = -1,
        min_area: int = 100,
        max_area: int = 50000,
        morph_kernel_size: int = 5,
    ):
        """
        Initialize background subtractor.
        
        Args:
            method: "MOG2" or "KNN"
            history: Number of frames for background model
            var_threshold: Variance threshold for MOG2
            detect_shadows: Whether to detect shadows
            learning_rate: Background learning rate (-1 for auto)
            min_area: Minimum contour area (filter noise)
            max_area: Maximum contour area (filter large objects)
            morph_kernel_size: Morphological operations kernel size
        """
        self.method = method.upper()
        self.history = history
        self.var_threshold = var_threshold
        self.detect_shadows = detect_shadows
        self.learning_rate = learning_rate
        self.min_area = min_area
        self.max_area = max_area
        
        # Create morphological kernel
        self.morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (morph_kernel_size, morph_kernel_size)
        )
        
        # Initialize background subtractor
        if self.method == "MOG2":
            self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=history,
                varThreshold=var_threshold,
                detectShadows=detect_shadows
            )
        elif self.method == "KNN":
            self.bg_subtractor = cv2.createBackgroundSubtractorKNN(
                history=history,
                detectShadows=detect_shadows
            )
        else:
            raise ValueError(f"Unknown method: {method}. Use 'MOG2' or 'KNN'.")
        
        self._frame_count = 0
    
    def detect(
        self,
        frame: np.ndarray,
        learning_rate: Optional[float] = None,
    ) -> List[Detection]:
        """
        Detect moving objects in frame.
        
        Args:
            frame: Input frame (BGR or grayscale)
            learning_rate: Override learning rate for this frame
            
        Returns:
            List of Detection objects
        """
        # Use default learning rate if not specified
        lr = learning_rate if learning_rate is not None else self.learning_rate
        
        # Apply background subtraction
        fg_mask = self.bg_subtractor.apply(frame, learningRate=lr)
        
        # Post-process mask
        fg_mask = self._clean_mask(fg_mask)
        
        # Find contours
        contours, _ = cv2.findContours(
            fg_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        # Convert contours to detections
        detections = self._contours_to_detections(contours)
        
        self._frame_count += 1
        
        return detections
    
    def _clean_mask(self, mask: np.ndarray) -> np.ndarray:
        """
        Clean foreground mask with morphological operations.
        
        Removes noise and fills holes in detected objects.
        """
        # Remove shadows (if detecting shadows, shadow pixels are 127)
        if self.detect_shadows:
            mask = np.where(mask == 255, 255, 0).astype(np.uint8)
        
        # Opening to remove noise
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.morph_kernel)
        
        # Closing to fill holes
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.morph_kernel)
        
        # Dilation to make objects slightly larger
        mask = cv2.dilate(mask, self.morph_kernel, iterations=1)
        
        return mask
    
    def _contours_to_detections(
        self,
        contours: List[np.ndarray],
    ) -> List[Detection]:
        """Convert contours to Detection objects."""
        detections = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Filter by area
            if area < self.min_area or area > self.max_area:
                continue
            
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            # Calculate center
            moments = cv2.moments(contour)
            if moments["m00"] > 0:
                cx = int(moments["m10"] / moments["m00"])
                cy = int(moments["m01"] / moments["m00"])
            else:
                cx = x + w // 2
                cy = y + h // 2
            
            # Calculate confidence based on area fill ratio
            fill_ratio = area / (w * h) if w * h > 0 else 0
            confidence = min(fill_ratio * 1.5, 1.0)
            
            detection = Detection(
                bbox=(x, y, w, h),
                confidence=confidence,
                center=(cx, cy),
                area=int(area),
                contour=contour
            )
            detections.append(detection)
        
        return detections
    
    def get_foreground_mask(self, frame: np.ndarray) -> np.ndarray:
        """
        Get the foreground mask without creating detections.
        
        Useful for visualization or custom processing.
        """
        fg_mask = self.bg_subtractor.apply(frame, learningRate=self.learning_rate)
        return self._clean_mask(fg_mask)
    
    def get_background_image(self) -> Optional[np.ndarray]:
        """
        Get the current background model image.
        
        Returns:
            Background image or None if not available
        """
        if hasattr(self.bg_subtractor, 'getBackgroundImage'):
            return self.bg_subtractor.getBackgroundImage()
        return None
    
    def reset(self) -> None:
        """Reset the background model."""
        if self.method == "MOG2":
            self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=self.history,
                varThreshold=self.var_threshold,
                detectShadows=self.detect_shadows
            )
        else:
            self.bg_subtractor = cv2.createBackgroundSubtractorKNN(
                history=self.history,
                detectShadows=self.detect_shadows
            )
        self._frame_count = 0
    
    @property
    def is_initialized(self) -> bool:
        """Check if background model has been initialized."""
        return self._frame_count >= min(30, self.history // 10)


class AdaptiveBackgroundSubtractor(BackgroundSubtractor):
    """
    Adaptive background subtractor that adjusts to scene changes.
    
    Automatically adjusts learning rate based on detected activity.
    """
    
    def __init__(
        self,
        min_learning_rate: float = 0.001,
        max_learning_rate: float = 0.1,
        activity_threshold: int = 10,
        **kwargs
    ):
        """
        Initialize adaptive background subtractor.
        
        Args:
            min_learning_rate: Minimum learning rate (stable scene)
            max_learning_rate: Maximum learning rate (scene change)
            activity_threshold: Number of detections to trigger adaptation
            **kwargs: Additional arguments for BackgroundSubtractor
        """
        super().__init__(**kwargs)
        self.min_learning_rate = min_learning_rate
        self.max_learning_rate = max_learning_rate
        self.activity_threshold = activity_threshold
        self._current_lr = min_learning_rate
        self._detection_history = []
    
    def detect(
        self,
        frame: np.ndarray,
        learning_rate: Optional[float] = None,
    ) -> List[Detection]:
        """Detect with adaptive learning rate."""
        # Use adaptive learning rate if not specified
        if learning_rate is None:
            learning_rate = self._current_lr
        
        detections = super().detect(frame, learning_rate)
        
        # Update adaptive learning rate
        self._update_learning_rate(len(detections))
        
        return detections
    
    def _update_learning_rate(self, detection_count: int) -> None:
        """Update learning rate based on activity."""
        # Track detection history
        self._detection_history.append(detection_count)
        if len(self._detection_history) > 30:
            self._detection_history.pop(0)
        
        # Calculate average activity
        avg_activity = sum(self._detection_history) / len(self._detection_history)
        
        # Adjust learning rate
        if avg_activity > self.activity_threshold * 2:
            # High activity - slow learning (preserve targets)
            self._current_lr = self.min_learning_rate
        elif avg_activity < self.activity_threshold / 2:
            # Low activity - faster learning (update background)
            self._current_lr = self.max_learning_rate
        else:
            # Normal activity - interpolate
            ratio = avg_activity / self.activity_threshold
            self._current_lr = self.max_learning_rate - (
                self.max_learning_rate - self.min_learning_rate
            ) * ratio
