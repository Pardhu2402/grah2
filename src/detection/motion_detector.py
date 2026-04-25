"""
Motion Detector
================
Detects motion using optical flow analysis.
Handles high-speed targets (100+ pixels/frame).
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
from .background_subtractor import Detection


class MotionDetector:
    """
    Motion detection using optical flow.
    
    Uses Farneback dense optical flow to detect motion vectors.
    Particularly effective for:
    - High-speed targets (up to 100 pixels/frame)
    - Detecting direction of movement
    - Filtering stationary objects
    
    Example:
        >>> detector = MotionDetector()
        >>> detections = detector.detect(current_frame, previous_frame)
    """
    
    def __init__(
        self,
        pyr_scale: float = 0.5,
        levels: int = 3,
        winsize: int = 15,
        iterations: int = 3,
        poly_n: int = 5,
        poly_sigma: float = 1.2,
        flow_threshold: float = 2.0,
        min_area: int = 50,
        max_area: int = 50000,
        max_speed: int = 100,
    ):
        """
        Initialize motion detector.
        
        Args:
            pyr_scale: Pyramid scale for optical flow
            levels: Number of pyramid levels
            winsize: Window size for optical flow
            iterations: Number of iterations at each level
            poly_n: Size of pixel neighborhood for polynomial expansion
            poly_sigma: Standard deviation for Gaussian smoothing
            flow_threshold: Minimum flow magnitude to consider as motion
            min_area: Minimum motion region area
            max_area: Maximum motion region area
            max_speed: Maximum expected target speed (pixels/frame)
        """
        self.pyr_scale = pyr_scale
        self.levels = levels
        self.winsize = winsize
        self.iterations = iterations
        self.poly_n = poly_n
        self.poly_sigma = poly_sigma
        self.flow_threshold = flow_threshold
        self.min_area = min_area
        self.max_area = max_area
        self.max_speed = max_speed
        
        # Previous frame for flow calculation
        self._prev_gray: Optional[np.ndarray] = None
        
        # Morphological kernel
        self.morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (5, 5)
        )
    
    def detect(
        self,
        frame: np.ndarray,
        prev_frame: Optional[np.ndarray] = None,
    ) -> Tuple[List[Detection], np.ndarray]:
        """
        Detect motion in frame.
        
        Args:
            frame: Current frame (BGR or grayscale)
            prev_frame: Previous frame. If None, uses internal state.
            
        Returns:
            Tuple of (detections, flow visualization)
        """
        # Convert to grayscale if needed
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.copy()
        
        # Get previous frame
        if prev_frame is not None:
            if len(prev_frame.shape) == 3:
                prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
            else:
                prev_gray = prev_frame
        elif self._prev_gray is not None:
            prev_gray = self._prev_gray
        else:
            # No previous frame, save current and return empty
            self._prev_gray = gray
            return [], np.zeros((frame.shape[0], frame.shape[1], 3), dtype=np.uint8)
        
        # Calculate optical flow
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray,
            flow=None,
            pyr_scale=self.pyr_scale,
            levels=self.levels,
            winsize=self.winsize,
            iterations=self.iterations,
            poly_n=self.poly_n,
            poly_sigma=self.poly_sigma,
            flags=0
        )
        
        # Get motion regions
        detections = self._get_motion_regions(flow)
        
        # Create flow visualization
        flow_vis = self._visualize_flow(flow, frame)
        
        # Update previous frame
        self._prev_gray = gray
        
        return detections, flow_vis
    
    def _get_motion_regions(self, flow: np.ndarray) -> List[Detection]:
        """Extract motion regions from optical flow."""
        # Calculate flow magnitude and angle
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        # Create motion mask
        motion_mask = (magnitude > self.flow_threshold).astype(np.uint8) * 255
        
        # Handle high-speed targets
        high_speed_mask = (magnitude > self.max_speed * 0.5).astype(np.uint8) * 255
        
        # Combine masks
        motion_mask = cv2.bitwise_or(motion_mask, high_speed_mask)
        
        # Clean up mask
        motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, self.morph_kernel)
        motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_CLOSE, self.morph_kernel)
        
        # Find contours
        contours, _ = cv2.findContours(
            motion_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        # Convert to detections
        detections = []
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if area < self.min_area or area > self.max_area:
                continue
            
            x, y, w, h = cv2.boundingRect(contour)
            
            # Calculate average motion in region
            region_magnitude = magnitude[y:y+h, x:x+w]
            avg_magnitude = np.mean(region_magnitude)
            
            # Calculate average direction
            region_angle = angle[y:y+h, x:x+w]
            region_flow_x = flow[y:y+h, x:x+w, 0]
            region_flow_y = flow[y:y+h, x:x+w, 1]
            avg_flow_x = np.mean(region_flow_x)
            avg_flow_y = np.mean(region_flow_y)
            
            # Confidence based on magnitude consistency
            std_magnitude = np.std(region_magnitude)
            confidence = min(1.0, avg_magnitude / (std_magnitude + 1))
            
            # Calculate center
            moments = cv2.moments(contour)
            if moments["m00"] > 0:
                cx = int(moments["m10"] / moments["m00"])
                cy = int(moments["m01"] / moments["m00"])
            else:
                cx = x + w // 2
                cy = y + h // 2
            
            detection = Detection(
                bbox=(x, y, w, h),
                confidence=confidence,
                center=(cx, cy),
                area=int(area),
                contour=contour
            )
            detections.append(detection)
        
        return detections
    
    def _visualize_flow(
        self,
        flow: np.ndarray,
        frame: np.ndarray,
    ) -> np.ndarray:
        """Create flow visualization using HSV color coding."""
        # Calculate magnitude and angle
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        # Create HSV image
        hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
        hsv[..., 0] = angle * 180 / np.pi / 2  # Hue = direction
        hsv[..., 1] = 255  # Saturation = max
        hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)  # Value = magnitude
        
        # Convert to BGR
        flow_vis = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        
        return flow_vis
    
    def get_motion_vectors(
        self,
        frame: np.ndarray,
        grid_step: int = 16,
    ) -> List[Tuple[Tuple[int, int], Tuple[float, float]]]:
        """
        Get motion vectors at grid points.
        
        Args:
            frame: Current frame
            grid_step: Step size for motion vector grid
            
        Returns:
            List of ((x, y), (dx, dy)) tuples
        """
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        
        if self._prev_gray is None:
            self._prev_gray = gray
            return []
        
        # Calculate flow
        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray, gray,
            flow=None,
            pyr_scale=self.pyr_scale,
            levels=self.levels,
            winsize=self.winsize,
            iterations=self.iterations,
            poly_n=self.poly_n,
            poly_sigma=self.poly_sigma,
            flags=0
        )
        
        vectors = []
        h, w = flow.shape[:2]
        
        for y in range(0, h, grid_step):
            for x in range(0, w, grid_step):
                fx, fy = flow[y, x]
                magnitude = np.sqrt(fx**2 + fy**2)
                
                if magnitude > self.flow_threshold:
                    vectors.append(((x, y), (float(fx), float(fy))))
        
        self._prev_gray = gray
        return vectors
    
    def reset(self) -> None:
        """Reset internal state."""
        self._prev_gray = None


class SparseMotionDetector:
    """
    Sparse optical flow detector using Lucas-Kanade.
    
    Tracks feature points for precise motion estimation.
    More computationally efficient than dense flow.
    """
    
    def __init__(
        self,
        max_corners: int = 500,
        quality_level: float = 0.01,
        min_distance: int = 10,
        block_size: int = 7,
    ):
        """
        Initialize sparse motion detector.
        
        Args:
            max_corners: Maximum feature points to track
            quality_level: Minimum quality of corners
            min_distance: Minimum distance between corners
            block_size: Size of averaging block for corner detection
        """
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.block_size = block_size
        
        # Lucas-Kanade parameters
        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )
        
        # Feature detector parameters
        self.feature_params = dict(
            maxCorners=max_corners,
            qualityLevel=quality_level,
            minDistance=min_distance,
            blockSize=block_size
        )
        
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_points: Optional[np.ndarray] = None
    
    def detect(
        self,
        frame: np.ndarray,
    ) -> Tuple[List[Tuple[Tuple[int, int], Tuple[float, float]]], np.ndarray]:
        """
        Detect motion using sparse optical flow.
        
        Args:
            frame: Current frame
            
        Returns:
            Tuple of (motion vectors, visualization)
        """
        # Convert to grayscale
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.copy()
        
        # First frame or reset
        if self._prev_gray is None:
            self._prev_gray = gray
            self._prev_points = cv2.goodFeaturesToTrack(
                gray, **self.feature_params
            )
            vis = frame.copy() if len(frame.shape) == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            return [], vis
        
        # Calculate optical flow
        if self._prev_points is not None and len(self._prev_points) > 0:
            next_points, status, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray, gray,
                self._prev_points, None,
                **self.lk_params
            )
            
            # Filter valid points
            if next_points is not None:
                good_old = self._prev_points[status == 1]
                good_new = next_points[status == 1]
                
                # Calculate motion vectors
                vectors = []
                for old, new in zip(good_old, good_new):
                    old_pt = tuple(old.ravel().astype(int))
                    new_pt = tuple(new.ravel().astype(int))
                    dx = float(new_pt[0] - old_pt[0])
                    dy = float(new_pt[1] - old_pt[1])
                    
                    if np.sqrt(dx**2 + dy**2) > 1:
                        vectors.append((old_pt, (dx, dy)))
                
                # Create visualization
                vis = frame.copy() if len(frame.shape) == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                for old, new in zip(good_old, good_new):
                    old_pt = tuple(old.ravel().astype(int))
                    new_pt = tuple(new.ravel().astype(int))
                    cv2.arrowedLine(vis, old_pt, new_pt, (0, 255, 0), 1, tipLength=0.3)
                
                # Update for next frame
                self._prev_gray = gray
                self._prev_points = good_new.reshape(-1, 1, 2)
                
                # Re-detect features periodically
                if len(self._prev_points) < self.max_corners // 2:
                    new_features = cv2.goodFeaturesToTrack(gray, **self.feature_params)
                    if new_features is not None:
                        self._prev_points = np.vstack([
                            self._prev_points,
                            new_features[:self.max_corners - len(self._prev_points)]
                        ])
                
                return vectors, vis
        
        # No tracking, re-detect features
        self._prev_gray = gray
        self._prev_points = cv2.goodFeaturesToTrack(gray, **self.feature_params)
        vis = frame.copy() if len(frame.shape) == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        return [], vis
    
    def reset(self) -> None:
        """Reset internal state."""
        self._prev_gray = None
        self._prev_points = None
