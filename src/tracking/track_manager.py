"""
Track Manager
==============
High-level track management for 250+ simultaneous targets.
Handles track lifecycle, statistics, and data export.
"""

import json
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

from .byte_tracker import ByteTracker, Track, TrackState
from .occlusion_handler import OcclusionHandler


@dataclass
class TrackStatistics:
    """Statistics for a single track."""
    track_id: int
    total_frames: int
    confirmed_frames: int
    lost_frames: int
    avg_confidence: float
    max_speed: float
    total_distance: float
    start_position: Tuple[int, int]
    end_position: Tuple[int, int]


class TrackManager:
    """
    High-level manager for multi-target tracking.
    
    Integrates ByteTracker with occlusion handling and provides:
    - Unified tracking interface
    - Track statistics and analytics
    - Data export (JSON, CSV)
    - Target classification (extended vs point)
    
    Example:
        >>> manager = TrackManager(max_tracks=300, max_occlusion=300)
        >>> 
        >>> for frame, detections in video:
        ...     active_tracks = manager.update(detections)
        ...     for track in active_tracks:
        ...         draw_track(frame, track)
        >>> 
        >>> manager.export_tracks("tracks.json")
    """
    
    def __init__(
        self,
        max_tracks: int = 300,
        max_age: int = 300,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        max_distance: float = 100,
        max_occlusion: int = 300,
        extended_target_threshold: int = 2000,  # pixels² for extended target
    ):
        """
        Initialize track manager.
        
        Args:
            max_tracks: Maximum simultaneous tracks (supports 250+)
            max_age: Maximum frames to keep lost track
            min_hits: Minimum hits to confirm track
            iou_threshold: IoU threshold for matching
            max_distance: Maximum distance for matching
            max_occlusion: Maximum occlusion frames
            extended_target_threshold: Area threshold for extended vs point targets
        """
        self.max_tracks = max_tracks
        self.extended_target_threshold = extended_target_threshold
        
        # Initialize tracker
        self.tracker = ByteTracker(
            max_age=max_age,
            min_hits=min_hits,
            iou_threshold=iou_threshold,
            max_distance=max_distance,
            max_tracks=max_tracks,
        )
        
        # Initialize occlusion handler
        self.occlusion_handler = OcclusionHandler(
            max_occlusion_frames=max_occlusion,
        )
        
        # Track history for statistics
        self._track_history: Dict[int, List[Dict]] = {}
        self._track_stats: Dict[int, TrackStatistics] = {}
        
        # Frame counter
        self.frame_count = 0
        
        # User-designated tracks
        self._user_tracks: set = set()
    
    def update(
        self,
        detections: List[Tuple[Tuple[int, int, int, int], float]],
    ) -> List[Track]:
        """
        Update tracking with new detections.
        
        Args:
            detections: List of (bbox, confidence) tuples
            
        Returns:
            List of active tracks
        """
        self.frame_count += 1
        
        # Update tracker
        active_tracks = self.tracker.update(detections)
        
        # Update occlusion predictions
        self.occlusion_handler.update_predictions()
        
        # Handle occlusion for lost tracks
        self._handle_occlusions()
        
        # Update history
        for track in active_tracks:
            self._update_track_history(track)
        
        return active_tracks
    
    def _handle_occlusions(self) -> None:
        """Handle track occlusions."""
        for track in self.tracker.get_all_tracks():
            if track.state == TrackState.LOST:
                # Check if already in occlusion
                if track.track_id not in self.occlusion_handler.occluded_tracks:
                    # Start occlusion tracking
                    self.occlusion_handler.start_occlusion(
                        track.track_id,
                        track.bbox,
                        track.get_velocity(),
                        track.confidence,
                    )
            elif track.state == TrackState.CONFIRMED:
                # End occlusion if track is recovered
                self.occlusion_handler.end_occlusion(track.track_id)
    
    def _update_track_history(self, track: Track) -> None:
        """Update track history for statistics."""
        if track.track_id not in self._track_history:
            self._track_history[track.track_id] = []
        
        state = track.get_state()
        self._track_history[track.track_id].append({
            "frame": self.frame_count,
            "bbox": track.bbox,
            "center": state.center,
            "velocity": track.get_velocity(),
            "confidence": track.confidence,
            "state": track.state.name,
        })
    
    def get_confirmed_tracks(self) -> List[Track]:
        """Get only confirmed tracks."""
        return self.tracker.get_confirmed_tracks()
    
    def get_all_tracks(self) -> List[Track]:
        """Get all tracks including tentative and lost."""
        return self.tracker.get_all_tracks()
    
    def get_track(self, track_id: int) -> Optional[Track]:
        """Get track by ID."""
        return self.tracker.get_track_by_id(track_id)
    
    def designate_target(self, track_id: int) -> bool:
        """
        User-designate a track (mark as important).
        
        Args:
            track_id: Track to designate
            
        Returns:
            True if track exists and was designated
        """
        track = self.get_track(track_id)
        if track:
            self._user_tracks.add(track_id)
            return True
        return False
    
    def undesignate_target(self, track_id: int) -> bool:
        """Remove user designation from track."""
        if track_id in self._user_tracks:
            self._user_tracks.remove(track_id)
            return True
        return False
    
    def is_designated(self, track_id: int) -> bool:
        """Check if track is user-designated."""
        return track_id in self._user_tracks
    
    def get_designated_tracks(self) -> List[Track]:
        """Get all user-designated tracks."""
        return [t for t in self.get_all_tracks() if t.track_id in self._user_tracks]
    
    def classify_target(self, track: Track) -> str:
        """
        Classify target as extended or point.
        
        Extended targets: vehicles, ships, aircraft (large area)
        Point targets: drones, missiles, distant objects (small area)
        
        Args:
            track: Track to classify
            
        Returns:
            "extended" or "point"
        """
        x, y, w, h = track.bbox
        area = w * h
        
        if area >= self.extended_target_threshold:
            return "extended"
        return "point"
    
    def get_track_statistics(self, track_id: int) -> Optional[TrackStatistics]:
        """
        Get statistics for a track.
        
        Args:
            track_id: Track identifier
            
        Returns:
            TrackStatistics or None if not found
        """
        if track_id not in self._track_history:
            return None
        
        history = self._track_history[track_id]
        if not history:
            return None
        
        # Calculate statistics
        confidences = [h["confidence"] for h in history]
        velocities = [np.sqrt(h["velocity"][0]**2 + h["velocity"][1]**2) for h in history]
        
        # Calculate total distance
        total_distance = 0
        for i in range(1, len(history)):
            prev = history[i-1]["center"]
            curr = history[i]["center"]
            total_distance += np.sqrt((curr[0]-prev[0])**2 + (curr[1]-prev[1])**2)
        
        confirmed_frames = len([h for h in history if h["state"] == "CONFIRMED"])
        lost_frames = len([h for h in history if h["state"] == "LOST"])
        
        return TrackStatistics(
            track_id=track_id,
            total_frames=len(history),
            confirmed_frames=confirmed_frames,
            lost_frames=lost_frames,
            avg_confidence=np.mean(confidences),
            max_speed=max(velocities) if velocities else 0,
            total_distance=total_distance,
            start_position=history[0]["center"],
            end_position=history[-1]["center"],
        )
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Get tracking summary.
        
        Returns:
            Dictionary with tracking statistics
        """
        all_tracks = self.get_all_tracks()
        confirmed = self.get_confirmed_tracks()
        
        # Count by target type
        extended_count = sum(1 for t in confirmed if self.classify_target(t) == "extended")
        point_count = len(confirmed) - extended_count
        
        return {
            "frame_count": self.frame_count,
            "total_tracks": len(all_tracks),
            "confirmed_tracks": len(confirmed),
            "designated_tracks": len(self._user_tracks),
            "occluded_tracks": self.occlusion_handler.occluded_count,
            "extended_targets": extended_count,
            "point_targets": point_count,
            "tracker_stats": self.tracker.get_stats(),
        }
    
    def export_tracks(self, output_path: str, format: str = "json") -> None:
        """
        Export track data to file.
        
        Args:
            output_path: Output file path
            format: "json" or "csv"
        """
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == "json":
            self._export_json(path)
        elif format == "csv":
            self._export_csv(path)
        else:
            raise ValueError(f"Unknown format: {format}")
    
    def _export_json(self, path: Path) -> None:
        """Export to JSON format."""
        data = {
            "metadata": {
                "export_time": datetime.now().isoformat(),
                "total_frames": self.frame_count,
                "total_tracks": len(self._track_history),
            },
            "summary": self.get_summary(),
            "tracks": {},
        }
        
        for track_id, history in self._track_history.items():
            stats = self.get_track_statistics(track_id)
            data["tracks"][str(track_id)] = {
                "statistics": asdict(stats) if stats else None,
                "history": history,
            }
        
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
    
    def _export_csv(self, path: Path) -> None:
        """Export to CSV format."""
        import csv
        
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "frame", "track_id", "x", "y", "w", "h",
                "center_x", "center_y", "vx", "vy",
                "confidence", "state"
            ])
            
            for track_id, history in self._track_history.items():
                for h in history:
                    x, y, w, h_box = h["bbox"]
                    cx, cy = h["center"]
                    vx, vy = h["velocity"]
                    writer.writerow([
                        h["frame"], track_id, x, y, w, h_box,
                        cx, cy, vx, vy,
                        h["confidence"], h["state"]
                    ])
    
    def reset(self) -> None:
        """Reset all tracking state."""
        self.tracker.reset()
        self.occlusion_handler.occluded_tracks.clear()
        self._track_history.clear()
        self._track_stats.clear()
        self._user_tracks.clear()
        self.frame_count = 0
    
    @property
    def track_count(self) -> int:
        """Get current track count."""
        return self.tracker.track_count
    
    @property
    def confirmed_count(self) -> int:
        """Get confirmed track count."""
        return self.tracker.confirmed_count
