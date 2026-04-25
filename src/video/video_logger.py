"""
Video Logger
=============
Handles uncompressed video logging and replay functionality.
Supports raw frame storage and metadata logging.
"""

import cv2
import numpy as np
import os
import json
import time
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Generator
from datetime import datetime
import struct


class VideoLogger:
    """
    Logger for recording uncompressed video with metadata.
    
    Supports:
    - Raw frame storage (numpy format)
    - PNG sequence (lossless compression)
    - Metadata logging (timestamps, frame numbers, detections)
    
    Example:
        >>> logger = VideoLogger("data/logs", format="raw")
        >>> logger.start_recording("session_001")
        >>> for frame in video:
        ...     logger.log_frame(frame, metadata={"tracks": [...]})
        >>> logger.stop_recording()
    """
    
    def __init__(
        self,
        output_dir: str,
        format: str = "raw",
        include_metadata: bool = True,
        compression: int = 0,
    ):
        """
        Initialize the video logger.
        
        Args:
            output_dir: Directory to store logs
            format: "raw" (numpy) or "png_sequence"
            include_metadata: Whether to log metadata
            compression: PNG compression level (0-9) for png_sequence
        """
        self.output_dir = Path(output_dir)
        self.format = format.lower()
        self.include_metadata = include_metadata
        self.compression = compression
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Session state
        self._session_name: Optional[str] = None
        self._session_dir: Optional[Path] = None
        self._frame_count: int = 0
        self._start_time: Optional[float] = None
        self._metadata: List[Dict] = []
        self._is_recording: bool = False
        self._frame_shape: Optional[Tuple] = None
        
        # For raw format
        self._raw_file = None
    
    def start_recording(
        self, 
        session_name: Optional[str] = None,
        frame_shape: Optional[Tuple] = None,
    ) -> str:
        """
        Start a new recording session.
        
        Args:
            session_name: Name for the session. Auto-generated if None.
            frame_shape: Expected frame shape (height, width, channels)
            
        Returns:
            Session directory path
        """
        if self._is_recording:
            self.stop_recording()
        
        # Generate session name if not provided
        if session_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            session_name = f"session_{timestamp}"
        
        self._session_name = session_name
        self._session_dir = self.output_dir / session_name
        self._session_dir.mkdir(parents=True, exist_ok=True)
        
        self._frame_count = 0
        self._start_time = time.time()
        self._metadata = []
        self._is_recording = True
        self._frame_shape = frame_shape
        
        # Initialize raw file if using raw format
        if self.format == "raw":
            raw_path = self._session_dir / "frames.raw"
            self._raw_file = open(raw_path, "wb")
        
        # Create session info file
        session_info = {
            "session_name": session_name,
            "start_time": datetime.now().isoformat(),
            "format": self.format,
            "frame_shape": frame_shape,
        }
        
        info_path = self._session_dir / "session_info.json"
        with open(info_path, "w") as f:
            json.dump(session_info, f, indent=2)
        
        return str(self._session_dir)
    
    def log_frame(
        self,
        frame: np.ndarray,
        metadata: Optional[Dict] = None,
        timestamp: Optional[float] = None,
    ) -> int:
        """
        Log a single frame.
        
        Args:
            frame: Frame to log (BGR format)
            metadata: Optional metadata (detections, tracks, etc.)
            timestamp: Optional timestamp. Uses current time if None.
            
        Returns:
            Frame index
        """
        if not self._is_recording:
            raise RuntimeError("Not recording. Call start_recording() first.")
        
        frame_idx = self._frame_count
        
        # Store frame shape if not set
        if self._frame_shape is None:
            self._frame_shape = frame.shape
            self._update_session_info()
        
        # Save frame
        if self.format == "raw":
            self._save_frame_raw(frame)
        elif self.format == "png_sequence":
            self._save_frame_png(frame, frame_idx)
        
        # Log metadata
        if self.include_metadata:
            frame_metadata = {
                "frame_idx": frame_idx,
                "timestamp": timestamp if timestamp else time.time(),
                "elapsed": time.time() - self._start_time,
            }
            if metadata:
                frame_metadata.update(metadata)
            self._metadata.append(frame_metadata)
        
        self._frame_count += 1
        return frame_idx
    
    def _save_frame_raw(self, frame: np.ndarray) -> None:
        """Save frame in raw numpy format."""
        if self._raw_file:
            self._raw_file.write(frame.tobytes())
    
    def _save_frame_png(self, frame: np.ndarray, frame_idx: int) -> None:
        """Save frame as PNG."""
        frame_path = self._session_dir / f"frame_{frame_idx:08d}.png"
        params = [cv2.IMWRITE_PNG_COMPRESSION, self.compression]
        cv2.imwrite(str(frame_path), frame, params)
    
    def _update_session_info(self) -> None:
        """Update session info with frame shape."""
        if self._session_dir:
            info_path = self._session_dir / "session_info.json"
            if info_path.exists():
                with open(info_path, "r") as f:
                    info = json.load(f)
                info["frame_shape"] = list(self._frame_shape)
                with open(info_path, "w") as f:
                    json.dump(info, f, indent=2)
    
    def stop_recording(self) -> Dict:
        """
        Stop recording and finalize session.
        
        Returns:
            Session statistics
        """
        if not self._is_recording:
            return {}
        
        # Close raw file
        if self._raw_file:
            self._raw_file.close()
            self._raw_file = None
        
        # Save metadata
        if self.include_metadata and self._metadata:
            metadata_path = self._session_dir / "metadata.json"
            with open(metadata_path, "w") as f:
                json.dump(self._metadata, f, indent=2)
        
        # Save session stats
        duration = time.time() - self._start_time
        stats = {
            "total_frames": self._frame_count,
            "duration_seconds": duration,
            "avg_fps": self._frame_count / duration if duration > 0 else 0,
            "frame_shape": list(self._frame_shape) if self._frame_shape else None,
            "end_time": datetime.now().isoformat(),
        }
        
        stats_path = self._session_dir / "session_stats.json"
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)
        
        self._is_recording = False
        
        return stats
    
    @property
    def is_recording(self) -> bool:
        """Check if currently recording."""
        return self._is_recording
    
    @property
    def frame_count(self) -> int:
        """Get current frame count."""
        return self._frame_count


class VideoReplay:
    """
    Replays recorded video sessions.
    
    Example:
        >>> replay = VideoReplay("data/logs/session_001")
        >>> for frame, metadata in replay:
        ...     display(frame)
    """
    
    def __init__(self, session_dir: str):
        """
        Initialize replay from a recorded session.
        
        Args:
            session_dir: Path to session directory
        """
        self.session_dir = Path(session_dir)
        
        if not self.session_dir.exists():
            raise ValueError(f"Session directory not found: {session_dir}")
        
        # Load session info
        info_path = self.session_dir / "session_info.json"
        with open(info_path, "r") as f:
            self.session_info = json.load(f)
        
        self.format = self.session_info.get("format", "raw")
        self.frame_shape = tuple(self.session_info.get("frame_shape", []))
        
        # Load metadata if available
        metadata_path = self.session_dir / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path, "r") as f:
                self._metadata = json.load(f)
        else:
            self._metadata = []
        
        # Load stats
        stats_path = self.session_dir / "session_stats.json"
        if stats_path.exists():
            with open(stats_path, "r") as f:
                self.stats = json.load(f)
        else:
            self.stats = {}
        
        self._current_idx = 0
        self._raw_file = None
    
    @property
    def total_frames(self) -> int:
        """Get total number of frames."""
        return self.stats.get("total_frames", len(self._metadata))
    
    def _load_frame_raw(self, frame_idx: int) -> Optional[np.ndarray]:
        """Load frame from raw file."""
        if not self.frame_shape:
            return None
        
        raw_path = self.session_dir / "frames.raw"
        if not raw_path.exists():
            return None
        
        frame_size = np.prod(self.frame_shape)
        offset = frame_idx * frame_size
        
        with open(raw_path, "rb") as f:
            f.seek(offset)
            data = f.read(frame_size)
            if len(data) < frame_size:
                return None
            
            frame = np.frombuffer(data, dtype=np.uint8)
            frame = frame.reshape(self.frame_shape)
            return frame
    
    def _load_frame_png(self, frame_idx: int) -> Optional[np.ndarray]:
        """Load frame from PNG file."""
        frame_path = self.session_dir / f"frame_{frame_idx:08d}.png"
        if not frame_path.exists():
            return None
        return cv2.imread(str(frame_path))
    
    def get_frame(self, frame_idx: int) -> Tuple[Optional[np.ndarray], Optional[Dict]]:
        """
        Get a specific frame and its metadata.
        
        Args:
            frame_idx: Frame index
            
        Returns:
            Tuple of (frame, metadata)
        """
        # Load frame
        if self.format == "raw":
            frame = self._load_frame_raw(frame_idx)
        else:
            frame = self._load_frame_png(frame_idx)
        
        # Get metadata
        metadata = None
        if frame_idx < len(self._metadata):
            metadata = self._metadata[frame_idx]
        
        return frame, metadata
    
    def __iter__(self) -> Generator[Tuple[np.ndarray, Optional[Dict]], None, None]:
        """Iterate over all frames."""
        for i in range(self.total_frames):
            frame, metadata = self.get_frame(i)
            if frame is not None:
                yield frame, metadata
    
    def seek(self, frame_idx: int) -> None:
        """Seek to a specific frame."""
        self._current_idx = frame_idx
    
    def __len__(self) -> int:
        """Get total number of frames."""
        return self.total_frames
