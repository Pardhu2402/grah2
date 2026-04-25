"""
Video Input Handler
====================
Handles video input from files or cameras with support for multiple resolutions.
Optimized for aerial surveillance applications.
"""

import cv2
import numpy as np
from typing import Optional, Tuple, Generator
from pathlib import Path
from collections import deque
import time


class VideoInput:
    """
    Video input handler supporting multiple resolutions and bit depths.
    
    Supported resolutions:
        - 720p: 1280x720
        - 1080p (2MP): 1920x1080
        - 1440p (4MP): 2560x1440  
        - 4K (8MP): 3840x2160
    
    Supported bit depths:
        - 8-bit (recommended for prototype)
        - 4-bit (for FPGA deployment)
    
    Example:
        >>> video = VideoInput("path/to/video.mp4")
        >>> for frame in video:
        ...     process(frame)
        >>> video.release()
    """
    
    RESOLUTIONS = {
        "720p": (1280, 720),
        "1080p": (1920, 1080),
        "1440p": (2560, 1440),
        "4k": (3840, 2160),
    }
    
    def __init__(
        self,
        source: str | int,
        resolution: Optional[str] = None,
        bit_depth: int = 8,
        buffer_size: int = 10,
        fps: Optional[int] = None,
    ):
        """
        Initialize video input.
        
        Args:
            source: Video file path or camera index (0 for default camera)
            resolution: Target resolution ("720p", "1080p", "1440p", "4k")
                       If None, uses original video resolution
            bit_depth: Bit depth (4 or 8)
            buffer_size: Number of frames to buffer
            fps: Target FPS (None to use source FPS)
        """
        self.source = source
        self.resolution = resolution
        self.bit_depth = bit_depth
        self.buffer_size = buffer_size
        self.target_fps = fps
        
        # Open video capture
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video source: {source}")
        
        # Get original properties
        self.original_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.original_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.original_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Set target dimensions
        if resolution and resolution in self.RESOLUTIONS:
            self.target_width, self.target_height = self.RESOLUTIONS[resolution]
        else:
            self.target_width = self.original_width
            self.target_height = self.original_height
        
        # Frame buffer for smooth playback
        self.frame_buffer = deque(maxlen=buffer_size)
        
        # Stats
        self.frame_count = 0
        self.start_time = None
        self._is_running = False
        
    @property
    def frame_size(self) -> Tuple[int, int]:
        """Get target frame dimensions (width, height)."""
        return (self.target_width, self.target_height)
    
    @property
    def fps(self) -> float:
        """Get frames per second."""
        return self.target_fps if self.target_fps else self.original_fps
    
    @property
    def is_file(self) -> bool:
        """Check if source is a file (not camera)."""
        return isinstance(self.source, str)
    
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a single frame from the video source.
        
        Returns:
            Tuple of (success, frame). Frame is None if read failed.
        """
        ret, frame = self.cap.read()
        
        if not ret or frame is None:
            return False, None
        
        self.frame_count += 1
        
        # Resize if needed
        if (frame.shape[1] != self.target_width or 
            frame.shape[0] != self.target_height):
            frame = cv2.resize(
                frame, 
                (self.target_width, self.target_height),
                interpolation=cv2.INTER_LINEAR
            )
        
        # Convert bit depth if needed
        if self.bit_depth == 4:
            frame = self._convert_to_4bit(frame)
        
        return True, frame
    
    def _convert_to_4bit(self, frame: np.ndarray) -> np.ndarray:
        """
        Convert 8-bit frame to 4-bit depth.
        
        This quantizes values to 16 levels (0-15) and scales back to 0-255
        for display compatibility.
        """
        # Quantize to 4-bit (16 levels)
        frame_4bit = (frame >> 4) << 4
        return frame_4bit
    
    def __iter__(self) -> Generator[np.ndarray, None, None]:
        """Iterate over video frames."""
        self._is_running = True
        self.start_time = time.time()
        
        while self._is_running:
            ret, frame = self.read()
            if not ret:
                break
            yield frame
    
    def seek(self, frame_number: int) -> bool:
        """
        Seek to a specific frame.
        
        Args:
            frame_number: Target frame number (0-indexed)
            
        Returns:
            True if seek was successful.
        """
        if not self.is_file:
            return False
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        self.frame_count = frame_number
        return True
    
    def seek_time(self, seconds: float) -> bool:
        """
        Seek to a specific time.
        
        Args:
            seconds: Time in seconds
            
        Returns:
            True if seek was successful.
        """
        if not self.is_file:
            return False
        
        frame_number = int(seconds * self.original_fps)
        return self.seek(frame_number)
    
    def get_progress(self) -> float:
        """
        Get current playback progress.
        
        Returns:
            Progress as a value between 0.0 and 1.0
        """
        if self.total_frames <= 0:
            return 0.0
        return self.frame_count / self.total_frames
    
    def get_current_fps(self) -> float:
        """
        Get actual processing FPS.
        
        Returns:
            Current frames per second being processed.
        """
        if self.start_time is None or self.frame_count == 0:
            return 0.0
        elapsed = time.time() - self.start_time
        if elapsed == 0:
            return 0.0
        return self.frame_count / elapsed
    
    def stop(self) -> None:
        """Stop video iteration."""
        self._is_running = False
    
    def release(self) -> None:
        """Release video capture resources."""
        self._is_running = False
        if self.cap is not None:
            self.cap.release()
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()
        return False
    
    def __del__(self):
        """Destructor to ensure resources are released."""
        self.release()


def get_video_info(path: str) -> dict:
    """
    Get information about a video file.
    
    Args:
        path: Path to video file
        
    Returns:
        Dictionary with video properties
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    
    info = {
        "path": path,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "codec": int(cap.get(cv2.CAP_PROP_FOURCC)),
    }
    
    # Calculate duration
    if info["fps"] > 0:
        info["duration_seconds"] = info["total_frames"] / info["fps"]
    else:
        info["duration_seconds"] = 0
    
    cap.release()
    return info
