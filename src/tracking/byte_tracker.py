"""
ByteTrack Multi-Object Tracker
===============================
High-performance multi-object tracker based on ByteTrack algorithm.
Handles 250+ simultaneous targets with occlusion handling.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass, field
from enum import Enum

from .kalman_filter import KalmanFilter, KalmanState
from .hungarian import HungarianMatcher, CascadeHungarianMatcher


class TrackState(Enum):
    """Track lifecycle states."""
    TENTATIVE = 0   # New track, not yet confirmed
    CONFIRMED = 1   # Confirmed track with sufficient hits
    LOST = 2        # Track lost, predicting only
    DELETED = 3     # Track marked for deletion


@dataclass
class Track:
    """
    Single target track.
    
    Attributes:
        track_id: Unique identifier
        state: Current track state (TENTATIVE, CONFIRMED, LOST, DELETED)
        kf: Kalman filter for state estimation
        hits: Number of successful matches
        misses: Consecutive misses
        age: Total frames since creation
        trajectory: History of center positions
    """
    track_id: int
    bbox: Tuple[int, int, int, int]
    confidence: float = 1.0
    state: TrackState = TrackState.TENTATIVE
    hits: int = 1
    misses: int = 0
    age: int = 0
    time_since_update: int = 0
    trajectory: List[Tuple[int, int]] = field(default_factory=list)
    
    # Kalman filter (initialized separately)
    kf: Optional[KalmanFilter] = field(default=None, repr=False)
    
    def __post_init__(self):
        """Initialize Kalman filter."""
        if self.kf is None:
            self.kf = KalmanFilter()
            self.kf.init_from_bbox(self.bbox)
        
        # Add initial position to trajectory
        state = self.kf.get_state()
        self.trajectory.append(state.center)
    
    def predict(self) -> KalmanState:
        """Predict next state."""
        self.age += 1
        self.time_since_update += 1
        state = self.kf.predict()
        self.bbox = state.bbox
        return state
    
    def update(self, bbox: Tuple[int, int, int, int], confidence: float = 1.0) -> KalmanState:
        """Update with measurement."""
        self.hits += 1
        self.misses = 0
        self.time_since_update = 0
        self.confidence = confidence
        
        state = self.kf.update_from_bbox(bbox)
        self.bbox = state.bbox
        
        # Update trajectory
        self.trajectory.append(state.center)
        if len(self.trajectory) > 100:
            self.trajectory.pop(0)
        
        return state
    
    def mark_missed(self) -> None:
        """Mark as missed."""
        self.misses += 1
    
    def get_state(self) -> KalmanState:
        """Get current state."""
        return self.kf.get_state()
    
    def get_velocity(self) -> Tuple[float, float]:
        """Get current velocity."""
        return self.kf.get_velocity()
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        state = self.get_state()
        return {
            "track_id": self.track_id,
            "bbox": self.bbox,
            "center": state.center,
            "velocity": self.get_velocity(),
            "confidence": self.confidence,
            "state": self.state.name,
            "age": self.age,
            "hits": self.hits,
        }


class ByteTracker:
    """
    ByteTrack-style multi-object tracker.
    
    Key features:
    - Two-stage association (high-conf then low-conf)
    - Supports 250+ simultaneous targets
    - Robust occlusion handling
    - High-speed target support (100 px/frame)
    
    Based on: https://arxiv.org/abs/2110.06864
    
    Example:
        >>> tracker = ByteTracker(max_age=300, min_hits=3)
        >>> for detections in video:
        ...     tracks = tracker.update(detections)
        ...     for track in tracks:
        ...         print(f"Track {track.track_id}: {track.bbox}")
    """
    
    def __init__(
        self,
        max_age: int = 300,       # 10 seconds at 30fps
        min_hits: int = 3,         # Minimum hits to confirm
        iou_threshold: float = 0.3,
        max_distance: float = 100,
        high_threshold: float = 0.6,
        low_threshold: float = 0.1,
        max_tracks: int = 300,
    ):
        """
        Initialize tracker.
        
        Args:
            max_age: Maximum frames to keep lost track
            min_hits: Minimum detections to confirm track
            iou_threshold: IoU threshold for matching
            max_distance: Maximum distance for matching (pixels)
            high_threshold: High confidence threshold
            low_threshold: Low confidence threshold
            max_tracks: Maximum number of simultaneous tracks
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.max_distance = max_distance
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.max_tracks = max_tracks
        
        # Matcher
        self.matcher = CascadeHungarianMatcher(
            high_threshold=high_threshold,
            low_threshold=low_threshold,
            iou_threshold=iou_threshold,
            max_distance=max_distance,
        )
        
        # Track storage
        self.tracks: List[Track] = []
        self._next_id = 1
        
        # Stats
        self.frame_count = 0
    
    def update(
        self,
        detections: List[Tuple[Tuple[int, int, int, int], float]],
    ) -> List[Track]:
        """
        Update tracker with new detections.
        
        Args:
            detections: List of (bbox, confidence) tuples
                       bbox is (x, y, width, height)
            
        Returns:
            List of active tracks (CONFIRMED and TENTATIVE)
        """
        self.frame_count += 1
        
        # Separate detections
        det_bboxes = [d[0] for d in detections]
        det_scores = [d[1] for d in detections]
        
        # Predict all tracks
        for track in self.tracks:
            track.predict()
        
        # Get track bboxes for matching
        track_bboxes = [track.bbox for track in self.tracks]
        track_ages = [track.time_since_update for track in self.tracks]
        
        # Match detections to tracks
        if det_bboxes and self.tracks:
            matches, unmatched_dets, unmatched_tracks = self.matcher.match(
                det_bboxes, det_scores, track_bboxes, track_ages
            )
        else:
            matches = []
            unmatched_dets = list(range(len(det_bboxes)))
            unmatched_tracks = list(range(len(self.tracks)))
        
        # Update matched tracks
        for det_idx, track_idx in matches:
            self.tracks[track_idx].update(
                det_bboxes[det_idx],
                det_scores[det_idx]
            )
            
            # Confirm tentative tracks
            if (self.tracks[track_idx].state == TrackState.TENTATIVE and
                self.tracks[track_idx].hits >= self.min_hits):
                self.tracks[track_idx].state = TrackState.CONFIRMED
            
            # Recover lost tracks
            if self.tracks[track_idx].state == TrackState.LOST:
                self.tracks[track_idx].state = TrackState.CONFIRMED
        
        # Mark unmatched tracks
        for track_idx in unmatched_tracks:
            self.tracks[track_idx].mark_missed()
            
            # Update state based on misses
            if self.tracks[track_idx].state == TrackState.CONFIRMED:
                if self.tracks[track_idx].misses > 0:
                    self.tracks[track_idx].state = TrackState.LOST
            
            # Delete old lost tracks
            if self.tracks[track_idx].time_since_update > self.max_age:
                self.tracks[track_idx].state = TrackState.DELETED
        
        # Create new tracks from unmatched detections
        for det_idx in unmatched_dets:
            # Only create if we haven't exceeded max tracks
            if len(self.tracks) < self.max_tracks:
                # Only create tracks for reasonably confident detections
                if det_scores[det_idx] >= self.low_threshold:
                    self._create_track(det_bboxes[det_idx], det_scores[det_idx])
        
        # Remove deleted tracks
        self.tracks = [t for t in self.tracks if t.state != TrackState.DELETED]
        
        # Return active tracks
        return [t for t in self.tracks if t.state in [TrackState.CONFIRMED, TrackState.TENTATIVE]]
    
    def _create_track(self, bbox: Tuple[int, int, int, int], confidence: float) -> Track:
        """Create new track."""
        track = Track(
            track_id=self._next_id,
            bbox=bbox,
            confidence=confidence,
            state=TrackState.TENTATIVE,
        )
        self._next_id += 1
        self.tracks.append(track)
        return track
    
    def get_confirmed_tracks(self) -> List[Track]:
        """Get only confirmed tracks."""
        return [t for t in self.tracks if t.state == TrackState.CONFIRMED]
    
    def get_all_tracks(self) -> List[Track]:
        """Get all tracks including lost."""
        return [t for t in self.tracks if t.state != TrackState.DELETED]
    
    def get_track_by_id(self, track_id: int) -> Optional[Track]:
        """Get track by ID."""
        for track in self.tracks:
            if track.track_id == track_id:
                return track
        return None
    
    def remove_track(self, track_id: int) -> bool:
        """Remove track by ID."""
        for i, track in enumerate(self.tracks):
            if track.track_id == track_id:
                self.tracks.pop(i)
                return True
        return False
    
    def reset(self) -> None:
        """Reset tracker state."""
        self.tracks = []
        self._next_id = 1
        self.frame_count = 0
    
    @property
    def track_count(self) -> int:
        """Get number of active tracks."""
        return len([t for t in self.tracks if t.state != TrackState.DELETED])
    
    @property
    def confirmed_count(self) -> int:
        """Get number of confirmed tracks."""
        return len(self.get_confirmed_tracks())
    
    def get_stats(self) -> dict:
        """Get tracker statistics."""
        states = {}
        for state in TrackState:
            states[state.name] = len([t for t in self.tracks if t.state == state])
        
        return {
            "frame_count": self.frame_count,
            "total_tracks": len(self.tracks),
            "active_tracks": self.track_count,
            "confirmed_tracks": self.confirmed_count,
            "next_id": self._next_id,
            "states": states,
        }
