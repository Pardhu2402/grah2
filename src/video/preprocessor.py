"""
Frame Preprocessor
==================
Preprocesses video frames for optimal detection and tracking.
Handles contrast enhancement, noise reduction, and normalization.
"""

import cv2
import numpy as np
from typing import Optional, Tuple


class Preprocessor:
    """
    Video frame preprocessor for detection pipeline.
    
    Processing steps:
    1. Contrast enhancement (CLAHE)
    2. Noise reduction (bilateral/gaussian/median)
    3. Resolution normalization
    
    Example:
        >>> preprocessor = Preprocessor(clahe_enabled=True, denoise_enabled=True)
        >>> processed_frame = preprocessor.process(frame)
    """
    
    def __init__(
        self,
        clahe_enabled: bool = True,
        clahe_clip_limit: float = 2.0,
        clahe_tile_size: Tuple[int, int] = (8, 8),
        denoise_enabled: bool = True,
        denoise_method: str = "bilateral",
        denoise_strength: int = 10,
        normalize: bool = False,
        target_size: Optional[Tuple[int, int]] = None,
    ):
        """
        Initialize the preprocessor.
        
        Args:
            clahe_enabled: Enable CLAHE contrast enhancement
            clahe_clip_limit: CLAHE clip limit (higher = more contrast)
            clahe_tile_size: CLAHE tile grid size
            denoise_enabled: Enable noise reduction
            denoise_method: "bilateral", "gaussian", or "median"
            denoise_strength: Denoising filter strength
            normalize: Normalize pixel values to 0-1
            target_size: Target size (width, height) for resizing
        """
        self.clahe_enabled = clahe_enabled
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_size = clahe_tile_size
        self.denoise_enabled = denoise_enabled
        self.denoise_method = denoise_method.lower()
        self.denoise_strength = denoise_strength
        self.normalize = normalize
        self.target_size = target_size
        
        # Create CLAHE object
        if self.clahe_enabled:
            self._clahe = cv2.createCLAHE(
                clipLimit=clahe_clip_limit,
                tileGridSize=clahe_tile_size
            )
    
    def _apply_clahe(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE contrast enhancement.
        
        For color images, converts to LAB and applies CLAHE to L channel.
        
        Args:
            frame: Input frame (BGR or grayscale)
            
        Returns:
            Contrast-enhanced frame
        """
        if len(frame.shape) == 2:
            # Grayscale
            return self._clahe.apply(frame)
        else:
            # Color - apply to L channel in LAB space
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l = self._clahe.apply(l)
            lab = cv2.merge([l, a, b])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    def _denoise(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply noise reduction.
        
        Args:
            frame: Input frame
            
        Returns:
            Denoised frame
        """
        if self.denoise_method == "bilateral":
            # Bilateral filter - preserves edges
            return cv2.bilateralFilter(
                frame, 
                d=9, 
                sigmaColor=self.denoise_strength * 7.5, 
                sigmaSpace=self.denoise_strength * 7.5
            )
        elif self.denoise_method == "gaussian":
            # Gaussian blur
            ksize = max(3, (self.denoise_strength // 2) * 2 + 1)  # Ensure odd
            return cv2.GaussianBlur(frame, (ksize, ksize), 0)
        elif self.denoise_method == "median":
            # Median filter - good for salt-and-pepper noise
            ksize = max(3, (self.denoise_strength // 2) * 2 + 1)
            return cv2.medianBlur(frame, ksize)
        else:
            return frame
    
    def _resize(self, frame: np.ndarray) -> np.ndarray:
        """Resize frame to target size."""
        if self.target_size is None:
            return frame
        return cv2.resize(frame, self.target_size, interpolation=cv2.INTER_LINEAR)
    
    def _normalize(self, frame: np.ndarray) -> np.ndarray:
        """Normalize pixel values to 0-1 range."""
        return frame.astype(np.float32) / 255.0
    
    def process(self, frame: np.ndarray) -> np.ndarray:
        """
        Process a single frame through the preprocessing pipeline.
        
        Args:
            frame: Input frame (BGR)
            
        Returns:
            Preprocessed frame
        """
        # Resize first if needed (before expensive operations)
        if self.target_size:
            frame = self._resize(frame)
        
        # Denoise (before CLAHE to avoid amplifying noise)
        if self.denoise_enabled:
            frame = self._denoise(frame)
        
        # Contrast enhancement
        if self.clahe_enabled:
            frame = self._apply_clahe(frame)
        
        # Normalize if needed
        if self.normalize:
            frame = self._normalize(frame)
        
        return frame
    
    def process_for_detection(
        self, 
        frame: np.ndarray,
        detection_size: Tuple[int, int] = (320, 320)
    ) -> Tuple[np.ndarray, float]:
        """
        Process frame specifically for detection model input.
        
        Args:
            frame: Input frame
            detection_size: Target size for detection model
            
        Returns:
            Tuple of (processed frame, scale factor)
        """
        original_height, original_width = frame.shape[:2]
        
        # Process frame
        processed = self.process(frame)
        
        # Resize for detection
        processed = cv2.resize(
            processed, 
            detection_size, 
            interpolation=cv2.INTER_LINEAR
        )
        
        # Calculate scale for mapping detections back
        scale_x = original_width / detection_size[0]
        scale_y = original_height / detection_size[1]
        
        return processed, (scale_x, scale_y)


class LowContrastEnhancer:
    """
    Specialized enhancer for low-contrast scenes (5% or lower).
    Required for meeting the 5% contrast specification.
    """
    
    def __init__(self, target_contrast: float = 0.3):
        """
        Initialize low-contrast enhancer.
        
        Args:
            target_contrast: Target contrast level after enhancement (0-1)
        """
        self.target_contrast = target_contrast
    
    def enhance(self, frame: np.ndarray) -> np.ndarray:
        """
        Enhance a low-contrast frame.
        
        Uses histogram stretching and adaptive enhancement.
        
        Args:
            frame: Low-contrast input frame
            
        Returns:
            Enhanced frame with improved contrast
        """
        # Convert to float
        frame_float = frame.astype(np.float32)
        
        # Calculate current contrast
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        
        min_val = np.percentile(gray, 1)
        max_val = np.percentile(gray, 99)
        current_contrast = (max_val - min_val) / 255.0
        
        # If already good contrast, return
        if current_contrast >= self.target_contrast:
            return frame
        
        # Histogram stretching
        if len(frame.shape) == 3:
            # Process each channel
            channels = cv2.split(frame_float)
            enhanced_channels = []
            for ch in channels:
                ch_min = np.percentile(ch, 1)
                ch_max = np.percentile(ch, 99)
                if ch_max - ch_min > 0:
                    ch = (ch - ch_min) / (ch_max - ch_min) * 255
                enhanced_channels.append(ch)
            enhanced = cv2.merge(enhanced_channels)
        else:
            enhanced = (frame_float - min_val) / (max_val - min_val + 1e-6) * 255
        
        # Clip and convert back
        enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
        
        return enhanced
    
    def get_contrast(self, frame: np.ndarray) -> float:
        """
        Calculate contrast level of a frame.
        
        Args:
            frame: Input frame
            
        Returns:
            Contrast level (0-1)
        """
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        
        min_val = np.percentile(gray, 1)
        max_val = np.percentile(gray, 99)
        
        return (max_val - min_val) / 255.0
