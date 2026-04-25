"""
Main Processing Pipeline
=========================
Integrates all components into a unified detection and tracking pipeline.
"""

import cv2
import numpy as np
import time
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass

from .config import Config, get_config
from .video.video_input import VideoInput
from .video.rgb_to_ir import RGBtoIRConverter
from .video.preprocessor import Preprocessor, LowContrastEnhancer
from .video.video_logger import VideoLogger
from .detection.background_subtractor import BackgroundSubtractor, Detection
from .detection.motion_detector import MotionDetector
from .detection.centernet_lite import CenterNetLite, SimpleContourDetector
from .detection.detector_fusion import DetectorFusion
from .tracking.track_manager import TrackManager
from .tracking.byte_tracker import Track


@dataclass
class PipelineResult:
    """Result from a single pipeline iteration."""
    frame: np.ndarray           # Processed frame
    ir_frame: np.ndarray        # IR-simulated frame
    detections: List[Detection]  # Raw detections
    tracks: List[Track]         # Active tracks
    fps: float                  # Processing FPS
    latency_ms: float           # Frame processing latency
    stats: Dict[str, Any]       # Additional statistics


class MultiTargetPipeline:
    """
    Complete multi-target detection and tracking pipeline.
    
    Integrates:
    - Video input handling
    - RGB to IR simulation
    - Preprocessing
    - Multi-method detection
    - Multi-object tracking (250+ targets)
    - Video logging
    
    Example:
        >>> pipeline = MultiTargetPipeline()
        >>> pipeline.load_video("test_video.mp4")
        >>> 
        >>> for result in pipeline.run():
        ...     display(result.frame, result.tracks)
    """
    
    def __init__(self, config: Optional[Config] = None):
        """
        Initialize pipeline.
        
        Args:
            config: Configuration object. Uses default if None.
        """
        self.config = config or get_config()
        
        # Video components
        self.video_input: Optional[VideoInput] = None
        self.ir_converter = RGBtoIRConverter(
            colormap=self.config.ir_simulation.colormap,
            thermal_sensitivity=self.config.ir_simulation.thermal_sensitivity,
            noise_level=self.config.ir_simulation.noise_level,
        )
        self.preprocessor = Preprocessor(
            clahe_enabled=self.config.preprocessing.clahe.enabled,
            clahe_clip_limit=self.config.preprocessing.clahe.clip_limit,
            denoise_enabled=self.config.preprocessing.denoise.enabled,
            denoise_method=self.config.preprocessing.denoise.method,
        )
        self.low_contrast_enhancer = LowContrastEnhancer()
        self.video_logger: Optional[VideoLogger] = None
        
        # Detection components
        self.bg_subtractor = BackgroundSubtractor(
            method=self.config.detection.background_subtraction.method,
            history=self.config.detection.background_subtraction.history,
            min_area=self.config.detection.motion.min_area,
            max_area=self.config.detection.motion.max_area,
        )
        self.motion_detector = MotionDetector(
            min_area=self.config.detection.motion.min_area,
            max_area=self.config.detection.motion.max_area,
        )
        
        # CNN detector (optional - may not have trained model)
        self.cnn_detector: Optional[CenterNetLite] = None
        if self.config.detection.cnn.enabled:
            try:
                self.cnn_detector = CenterNetLite(
                    input_size=self.config.detection.cnn.input_size,
                    confidence_threshold=self.config.detection.cnn.confidence_threshold,
                    device=self.config.performance.device,
                )
            except Exception as e:
                print(f"Warning: Could not initialize CNN detector: {e}")
                print("Falling back to contour-based detection")
                self.cnn_detector = None
        
        # Fallback simple detector
        self.simple_detector = SimpleContourDetector(
            min_area=self.config.detection.motion.min_area,
            max_area=self.config.detection.motion.max_area,
        )
        
        # Detector fusion
        self.detector_fusion = DetectorFusion(
            method=self.config.detection.fusion.method,
            bg_weight=self.config.detection.fusion.bg_weight,
            cnn_weight=self.config.detection.fusion.cnn_weight,
        )
        
        # Tracking
        self.track_manager = TrackManager(
            max_tracks=self.config.tracking.max_tracks,
            max_age=self.config.tracking.association.max_age,
            min_hits=self.config.tracking.association.min_hits,
            iou_threshold=self.config.tracking.association.iou_threshold,
            max_distance=self.config.tracking.association.max_distance,
        )
        
        # State
        self._is_running = False
        self._frame_count = 0
        self._start_time = 0.0
        self._frame_times = []
    
    def load_video(self, source: str | int, resolution: Optional[str] = None) -> None:
        """
        Load video source.
        
        Args:
            source: Video file path or camera index
            resolution: Target resolution ("720p", "1080p", "1440p", "4k")
        """
        self.video_input = VideoInput(
            source=source,
            resolution=resolution or self.config.video.resolution,
            bit_depth=self.config.video.bit_depth,
        )
    
    def start_logging(self, session_name: Optional[str] = None) -> None:
        """Start video logging."""
        self.video_logger = VideoLogger(
            output_dir=self.config.logging.output_dir,
            format=self.config.logging.format,
            include_metadata=self.config.logging.include_metadata,
        )
        self.video_logger.start_recording(session_name)
    
    def stop_logging(self) -> Dict:
        """Stop video logging and return stats."""
        if self.video_logger and self.video_logger.is_recording:
            return self.video_logger.stop_recording()
        return {}
    
    def process_frame(self, frame: np.ndarray) -> PipelineResult:
        """
        Process a single frame through the pipeline.
        
        Args:
            frame: Input BGR frame
            
        Returns:
            PipelineResult with all outputs
        """
        start_time = time.time()
        
        # Step 1: Convert to IR simulation (if enabled)
        if self.config.ir_simulation.enabled:
            ir_frame = self.ir_converter.convert(frame)
            process_frame = self.ir_converter.convert_grayscale(frame)
            process_frame = cv2.cvtColor(process_frame, cv2.COLOR_GRAY2BGR)
        else:
            ir_frame = frame.copy()
            process_frame = frame.copy()
        
        # Step 2: Check and enhance low contrast
        contrast = self.low_contrast_enhancer.get_contrast(process_frame)
        if contrast < 0.1:  # 5% or lower
            process_frame = self.low_contrast_enhancer.enhance(process_frame)
        
        # Step 3: Preprocess
        processed = self.preprocessor.process(process_frame)
        
        # Step 4: Detection
        # Background subtraction
        bg_detections = self.bg_subtractor.detect(processed)
        
        # Motion detection
        motion_detections, _ = self.motion_detector.detect(processed)
        
        # CNN detection (if available)
        cnn_detections = []
        if self.cnn_detector:
            cnn_detections = self.cnn_detector.detect(processed)
        else:
            # Use simple contour detector as fallback
            cnn_detections = self.simple_detector.detect(processed)
        
        # Step 5: Fuse detections
        fused_detections = self.detector_fusion.fuse(
            bg_detections,
            motion_detections,
            cnn_detections,
        )
        
        # Step 6: Track targets
        detection_tuples = [
            (det.bbox, det.confidence) for det in fused_detections
        ]
        active_tracks = self.track_manager.update(detection_tuples)
        
        # Step 7: Log frame (if logging)
        if self.video_logger and self.video_logger.is_recording:
            metadata = {
                "detections": len(fused_detections),
                "tracks": len(active_tracks),
            }
            self.video_logger.log_frame(ir_frame, metadata)
        
        # Calculate timing
        latency_ms = (time.time() - start_time) * 1000
        self._frame_times.append(latency_ms)
        if len(self._frame_times) > 30:
            self._frame_times.pop(0)
        
        self._frame_count += 1
        
        # Calculate FPS
        if self._start_time > 0:
            elapsed = time.time() - self._start_time
            fps = self._frame_count / elapsed if elapsed > 0 else 0
        else:
            fps = 1000 / latency_ms if latency_ms > 0 else 0
        
        # Gather stats
        stats = {
            "frame": self._frame_count,
            "contrast": contrast,
            "bg_detections": len(bg_detections),
            "motion_detections": len(motion_detections),
            "cnn_detections": len(cnn_detections),
            "fused_detections": len(fused_detections),
            "active_tracks": len(active_tracks),
            "confirmed_tracks": self.track_manager.confirmed_count,
            "avg_latency_ms": np.mean(self._frame_times),
        }
        
        return PipelineResult(
            frame=frame,
            ir_frame=ir_frame,
            detections=fused_detections,
            tracks=active_tracks,
            fps=fps,
            latency_ms=latency_ms,
            stats=stats,
        )
    
    def run(self):
        """
        Run pipeline on loaded video.
        
        Yields:
            PipelineResult for each frame
        """
        if self.video_input is None:
            raise RuntimeError("No video loaded. Call load_video() first.")
        
        self._is_running = True
        self._start_time = time.time()
        self._frame_count = 0
        
        for frame in self.video_input:
            if not self._is_running:
                break
            
            result = self.process_frame(frame)
            yield result
        
        self._is_running = False
    
    def stop(self) -> None:
        """Stop pipeline execution."""
        self._is_running = False
    
    def reset(self) -> None:
        """Reset pipeline state."""
        self.track_manager.reset()
        self.bg_subtractor.reset()
        self.motion_detector.reset()
        self._frame_count = 0
        self._frame_times = []
    
    def get_summary(self) -> Dict:
        """Get pipeline summary."""
        return self.track_manager.get_summary()
    
    def export_tracks(self, output_path: str, format: str = "json") -> None:
        """Export track data."""
        self.track_manager.export_tracks(output_path, format)


def draw_tracks(
    frame: np.ndarray,
    tracks: List[Track],
    show_id: bool = True,
    show_trajectory: bool = True,
    trajectory_length: int = 30,
) -> np.ndarray:
    """
    Draw tracks on frame with symbology.
    
    Args:
        frame: Input frame
        tracks: List of tracks to draw
        show_id: Show track ID
        show_trajectory: Show trajectory line
        trajectory_length: Number of trajectory points
        
    Returns:
        Frame with tracks drawn
    """
    output = frame.copy()
    
    for track in tracks:
        x, y, w, h = track.bbox
        
        # Color based on state
        if track.state.name == "CONFIRMED":
            color = (0, 255, 0)  # Green
        elif track.state.name == "TENTATIVE":
            color = (0, 255, 255)  # Yellow
        else:
            color = (0, 0, 255)  # Red
        
        # Draw bounding box
        cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
        
        # Draw ID
        if show_id:
            label = f"ID:{track.track_id}"
            cv2.putText(
                output, label, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
            )
        
        # Draw trajectory
        if show_trajectory and len(track.trajectory) > 1:
            points = track.trajectory[-trajectory_length:]
            for i in range(1, len(points)):
                pt1 = points[i - 1]
                pt2 = points[i]
                cv2.line(output, pt1, pt2, color, 1)
    
    return output


def draw_stats(
    frame: np.ndarray,
    stats: Dict[str, Any],
) -> np.ndarray:
    """Draw statistics overlay on frame."""
    output = frame.copy()
    
    # Stats text
    lines = [
        f"FPS: {stats.get('fps', 0):.1f}",
        f"Tracks: {stats.get('confirmed_tracks', 0)}",
        f"Detections: {stats.get('fused_detections', 0)}",
        f"Latency: {stats.get('avg_latency_ms', 0):.1f}ms",
    ]
    
    y = 30
    for line in lines:
        cv2.putText(
            output, line, (10, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
        )
        y += 25
    
    return output
