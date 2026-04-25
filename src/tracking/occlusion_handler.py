"""
Occlusion Handler
==================
Handles target occlusion scenarios for 10+ second occlusions.
Maintains track identity through occlusion using prediction and re-identification.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
from .kalman_filter import KalmanState


@dataclass
class OcclusionRecord:
    """Record of an occluded track."""
    track_id: int
    last_bbox: Tuple[int, int, int, int]
    last_velocity: Tuple[float, float]
    last_confidence: float
    frames_occluded: int
    predicted_position: Tuple[float, float]
    appearance_features: Optional[np.ndarray] = None


class OcclusionHandler:
    """
    Handles track occlusion and re-identification.
    
    Features:
    - Motion-based prediction during occlusion
    - Re-identification using appearance and motion
    - Configurable occlusion timeout (10+ seconds)
    
    Example:
        >>> handler = OcclusionHandler(max_occlusion_frames=300)
        >>> handler.start_occlusion(track)
        >>> # ... frames pass ...
        >>> matched = handler.try_reidentify(new_detection, candidates)
    """
    
    def __init__(
        self,
        max_occlusion_frames: int = 300,  # 10 seconds at 30fps
        velocity_decay: float = 0.98,     # Velocity decay per frame
        position_uncertainty_growth: float = 2.0,  # Uncertainty growth per frame
        reidentification_threshold: float = 0.5,
    ):
        """
        Initialize occlusion handler.
        
        Args:
            max_occlusion_frames: Maximum frames to maintain occluded track
            velocity_decay: Velocity decay factor during occlusion
            position_uncertainty_growth: Position uncertainty increase per frame
            reidentification_threshold: Threshold for re-identification match
        """
        self.max_occlusion_frames = max_occlusion_frames
        self.velocity_decay = velocity_decay
        self.position_uncertainty_growth = position_uncertainty_growth
        self.reidentification_threshold = reidentification_threshold
        
        # Occluded tracks storage
        self.occluded_tracks: Dict[int, OcclusionRecord] = {}
    
    def start_occlusion(
        self,
        track_id: int,
        last_bbox: Tuple[int, int, int, int],
        last_velocity: Tuple[float, float],
        confidence: float = 1.0,
        appearance_features: Optional[np.ndarray] = None,
    ) -> OcclusionRecord:
        """
        Start tracking an occluded target.
        
        Args:
            track_id: Track identifier
            last_bbox: Last known bounding box
            last_velocity: Last known velocity (vx, vy)
            confidence: Last confidence score
            appearance_features: Optional appearance embedding
            
        Returns:
            OcclusionRecord for the track
        """
        # Calculate last center position
        x, y, w, h = last_bbox
        center_x = x + w / 2
        center_y = y + h / 2
        
        record = OcclusionRecord(
            track_id=track_id,
            last_bbox=last_bbox,
            last_velocity=last_velocity,
            last_confidence=confidence,
            frames_occluded=0,
            predicted_position=(center_x, center_y),
            appearance_features=appearance_features,
        )
        
        self.occluded_tracks[track_id] = record
        return record
    
    def update_predictions(self) -> None:
        """
        Update predicted positions for all occluded tracks.
        Called each frame to maintain predictions.
        """
        expired_tracks = []
        
        for track_id, record in self.occluded_tracks.items():
            record.frames_occluded += 1
            
            # Check if expired
            if record.frames_occluded > self.max_occlusion_frames:
                expired_tracks.append(track_id)
                continue
            
            # Update predicted position using velocity
            vx, vy = record.last_velocity
            
            # Apply velocity decay
            decay = self.velocity_decay ** record.frames_occluded
            vx_decayed = vx * decay
            vy_decayed = vy * decay
            
            # Update position
            current_x, current_y = record.predicted_position
            new_x = current_x + vx_decayed
            new_y = current_y + vy_decayed
            
            record.predicted_position = (new_x, new_y)
        
        # Remove expired tracks
        for track_id in expired_tracks:
            del self.occluded_tracks[track_id]
    
    def get_predicted_bbox(
        self,
        track_id: int,
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Get predicted bounding box for an occluded track.
        
        Args:
            track_id: Track identifier
            
        Returns:
            Predicted bounding box or None if not found
        """
        if track_id not in self.occluded_tracks:
            return None
        
        record = self.occluded_tracks[track_id]
        x, y, w, h = record.last_bbox
        pred_x, pred_y = record.predicted_position
        
        return (int(pred_x - w/2), int(pred_y - h/2), w, h)
    
    def get_search_region(
        self,
        track_id: int,
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Get expanded search region for re-identification.
        
        The search region grows with occlusion duration.
        
        Args:
            track_id: Track identifier
            
        Returns:
            Search region as (x, y, w, h) or None
        """
        if track_id not in self.occluded_tracks:
            return None
        
        record = self.occluded_tracks[track_id]
        pred_bbox = self.get_predicted_bbox(track_id)
        
        if pred_bbox is None:
            return None
        
        x, y, w, h = pred_bbox
        
        # Expand search region based on uncertainty
        uncertainty = self.position_uncertainty_growth * record.frames_occluded
        
        # Also consider velocity magnitude
        vx, vy = record.last_velocity
        speed = np.sqrt(vx**2 + vy**2)
        uncertainty += speed * 0.5  # Add velocity-based uncertainty
        
        # Expand bounding box
        margin = int(uncertainty)
        return (
            x - margin,
            y - margin,
            w + 2 * margin,
            h + 2 * margin
        )
    
    def try_reidentify(
        self,
        detection_bbox: Tuple[int, int, int, int],
        detection_confidence: float,
        detection_features: Optional[np.ndarray] = None,
    ) -> Optional[int]:
        """
        Try to re-identify an occluded track from a detection.
        
        Args:
            detection_bbox: Detection bounding box
            detection_confidence: Detection confidence
            detection_features: Optional appearance features
            
        Returns:
            Matched track_id or None
        """
        if not self.occluded_tracks:
            return None
        
        det_x, det_y, det_w, det_h = detection_bbox
        det_center = (det_x + det_w/2, det_y + det_h/2)
        
        best_match = None
        best_score = self.reidentification_threshold
        
        for track_id, record in self.occluded_tracks.items():
            # Check if detection is within search region
            search_region = self.get_search_region(track_id)
            if search_region is None:
                continue
            
            sx, sy, sw, sh = search_region
            if not (sx <= det_center[0] <= sx + sw and sy <= det_center[1] <= sy + sh):
                continue
            
            # Calculate match score
            score = self._calculate_match_score(
                record, detection_bbox, detection_features
            )
            
            if score > best_score:
                best_score = score
                best_match = track_id
        
        return best_match
    
    def _calculate_match_score(
        self,
        record: OcclusionRecord,
        detection_bbox: Tuple[int, int, int, int],
        detection_features: Optional[np.ndarray],
    ) -> float:
        """Calculate match score between occluded track and detection."""
        score = 0.0
        
        # Position score
        det_x, det_y, det_w, det_h = detection_bbox
        det_center = (det_x + det_w/2, det_y + det_h/2)
        pred_center = record.predicted_position
        
        distance = np.sqrt(
            (det_center[0] - pred_center[0])**2 +
            (det_center[1] - pred_center[1])**2
        )
        
        # Normalize distance score
        max_distance = self.position_uncertainty_growth * record.frames_occluded + 50
        position_score = max(0, 1 - distance / max_distance)
        score += position_score * 0.5
        
        # Size score
        _, _, orig_w, orig_h = record.last_bbox
        size_ratio = min(det_w * det_h, orig_w * orig_h) / max(det_w * det_h, orig_w * orig_h)
        score += size_ratio * 0.3
        
        # Appearance score (if features available)
        if detection_features is not None and record.appearance_features is not None:
            cosine_sim = np.dot(detection_features, record.appearance_features) / (
                np.linalg.norm(detection_features) * np.linalg.norm(record.appearance_features) + 1e-6
            )
            appearance_score = (cosine_sim + 1) / 2  # Normalize to 0-1
            score += appearance_score * 0.2
        else:
            # No appearance features, give partial credit
            score += 0.1
        
        return score
    
    def end_occlusion(self, track_id: int) -> bool:
        """
        End occlusion for a track (re-identified or deleted).
        
        Args:
            track_id: Track identifier
            
        Returns:
            True if track was in occlusion, False otherwise
        """
        if track_id in self.occluded_tracks:
            del self.occluded_tracks[track_id]
            return True
        return False
    
    def get_all_occluded(self) -> List[int]:
        """Get list of all occluded track IDs."""
        return list(self.occluded_tracks.keys())
    
    def get_occlusion_duration(self, track_id: int) -> int:
        """Get occlusion duration in frames."""
        if track_id in self.occluded_tracks:
            return self.occluded_tracks[track_id].frames_occluded
        return 0
    
    @property
    def occluded_count(self) -> int:
        """Get number of occluded tracks."""
        return len(self.occluded_tracks)
