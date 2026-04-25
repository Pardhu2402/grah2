"""
Hungarian Algorithm
====================
Optimal assignment between detections and tracks using the Hungarian algorithm.
Handles 250+ targets efficiently.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from scipy.optimize import linear_sum_assignment


def iou(bbox1: Tuple[int, int, int, int], bbox2: Tuple[int, int, int, int]) -> float:
    """
    Calculate IoU between two bounding boxes.
    
    Args:
        bbox1, bbox2: Bounding boxes in (x, y, w, h) format
        
    Returns:
        IoU value between 0 and 1
    """
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2
    
    # Convert to (x1, y1, x2, y2) format
    box1 = (x1, y1, x1 + w1, y1 + h1)
    box2 = (x2, y2, x2 + w2, y2 + h2)
    
    # Calculate intersection
    inter_x1 = max(box1[0], box2[0])
    inter_y1 = max(box1[1], box2[1])
    inter_x2 = min(box1[2], box2[2])
    inter_y2 = min(box1[3], box2[3])
    
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    
    # Calculate union
    area1 = w1 * h1
    area2 = w2 * h2
    union_area = area1 + area2 - inter_area
    
    if union_area <= 0:
        return 0.0
    
    return inter_area / union_area


def euclidean_distance(
    center1: Tuple[float, float],
    center2: Tuple[float, float]
) -> float:
    """Calculate Euclidean distance between two points."""
    return np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)


class HungarianMatcher:
    """
    Hungarian algorithm-based matcher for detection-to-track association.
    
    Supports multiple cost metrics:
    - IoU-based cost
    - Distance-based cost
    - Combined cost
    
    Optimized for handling 250+ targets efficiently.
    
    Example:
        >>> matcher = HungarianMatcher(cost_metric="iou")
        >>> matches, unmatched_dets, unmatched_tracks = matcher.match(
        ...     detections, tracks
        ... )
    """
    
    def __init__(
        self,
        cost_metric: str = "iou",
        iou_threshold: float = 0.3,
        max_distance: float = 100.0,
        distance_weight: float = 0.5,
        iou_weight: float = 0.5,
    ):
        """
        Initialize matcher.
        
        Args:
            cost_metric: "iou", "distance", or "combined"
            iou_threshold: Minimum IoU for valid match (for IoU metric)
            max_distance: Maximum distance for valid match (for distance metric)
            distance_weight: Weight for distance in combined metric
            iou_weight: Weight for IoU in combined metric
        """
        self.cost_metric = cost_metric.lower()
        self.iou_threshold = iou_threshold
        self.max_distance = max_distance
        self.distance_weight = distance_weight
        self.iou_weight = iou_weight
    
    def match(
        self,
        detection_bboxes: List[Tuple[int, int, int, int]],
        track_bboxes: List[Tuple[int, int, int, int]],
        detection_scores: Optional[List[float]] = None,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        Match detections to tracks.
        
        Args:
            detection_bboxes: List of detection bounding boxes
            track_bboxes: List of predicted track bounding boxes
            detection_scores: Optional confidence scores for detections
            
        Returns:
            Tuple of:
                - matches: List of (detection_idx, track_idx) tuples
                - unmatched_detections: List of unmatched detection indices
                - unmatched_tracks: List of unmatched track indices
        """
        num_dets = len(detection_bboxes)
        num_tracks = len(track_bboxes)
        
        # Handle edge cases
        if num_dets == 0 and num_tracks == 0:
            return [], [], []
        if num_dets == 0:
            return [], [], list(range(num_tracks))
        if num_tracks == 0:
            return [], list(range(num_dets)), []
        
        # Build cost matrix
        cost_matrix = self._build_cost_matrix(
            detection_bboxes,
            track_bboxes,
            detection_scores
        )
        
        # Apply Hungarian algorithm
        det_indices, track_indices = linear_sum_assignment(cost_matrix)
        
        # Filter matches by threshold
        matches = []
        unmatched_dets = list(range(num_dets))
        unmatched_tracks = list(range(num_tracks))
        
        for det_idx, track_idx in zip(det_indices, track_indices):
            cost = cost_matrix[det_idx, track_idx]
            
            # Check if cost is valid (not rejected)
            if not self._is_valid_match(cost, detection_bboxes[det_idx], track_bboxes[track_idx]):
                continue
            
            matches.append((det_idx, track_idx))
            unmatched_dets.remove(det_idx)
            unmatched_tracks.remove(track_idx)
        
        return matches, unmatched_dets, unmatched_tracks
    
    def _build_cost_matrix(
        self,
        det_bboxes: List[Tuple[int, int, int, int]],
        track_bboxes: List[Tuple[int, int, int, int]],
        det_scores: Optional[List[float]] = None,
    ) -> np.ndarray:
        """Build cost matrix based on selected metric."""
        num_dets = len(det_bboxes)
        num_tracks = len(track_bboxes)
        
        cost_matrix = np.zeros((num_dets, num_tracks))
        
        for i, det_bbox in enumerate(det_bboxes):
            det_center = (det_bbox[0] + det_bbox[2]/2, det_bbox[1] + det_bbox[3]/2)
            
            for j, track_bbox in enumerate(track_bboxes):
                track_center = (track_bbox[0] + track_bbox[2]/2, track_bbox[1] + track_bbox[3]/2)
                
                if self.cost_metric == "iou":
                    # IoU cost (1 - IoU so lower is better)
                    iou_val = iou(det_bbox, track_bbox)
                    cost_matrix[i, j] = 1.0 - iou_val
                    
                elif self.cost_metric == "distance":
                    # Distance cost (normalized by max_distance)
                    dist = euclidean_distance(det_center, track_center)
                    cost_matrix[i, j] = min(dist / self.max_distance, 1.0)
                    
                elif self.cost_metric == "combined":
                    # Combined IoU + distance cost
                    iou_val = iou(det_bbox, track_bbox)
                    iou_cost = 1.0 - iou_val
                    
                    dist = euclidean_distance(det_center, track_center)
                    dist_cost = min(dist / self.max_distance, 1.0)
                    
                    cost_matrix[i, j] = (
                        self.iou_weight * iou_cost +
                        self.distance_weight * dist_cost
                    )
                
                # Incorporate detection score if provided
                if det_scores is not None:
                    score_factor = 1.0 - det_scores[i]  # Lower score = higher cost
                    cost_matrix[i, j] *= (1.0 + 0.2 * score_factor)
        
        return cost_matrix
    
    def _is_valid_match(
        self,
        cost: float,
        det_bbox: Tuple[int, int, int, int],
        track_bbox: Tuple[int, int, int, int],
    ) -> bool:
        """Check if a match is valid based on thresholds."""
        if self.cost_metric == "iou":
            iou_val = iou(det_bbox, track_bbox)
            return iou_val >= self.iou_threshold
            
        elif self.cost_metric == "distance":
            det_center = (det_bbox[0] + det_bbox[2]/2, det_bbox[1] + det_bbox[3]/2)
            track_center = (track_bbox[0] + track_bbox[2]/2, track_bbox[1] + track_bbox[3]/2)
            dist = euclidean_distance(det_center, track_center)
            return dist <= self.max_distance
            
        elif self.cost_metric == "combined":
            # Check both conditions
            iou_val = iou(det_bbox, track_bbox)
            det_center = (det_bbox[0] + det_bbox[2]/2, det_bbox[1] + det_bbox[3]/2)
            track_center = (track_bbox[0] + track_bbox[2]/2, track_bbox[1] + track_bbox[3]/2)
            dist = euclidean_distance(det_center, track_center)
            
            # At least one condition should be reasonably met
            return iou_val >= self.iou_threshold * 0.5 or dist <= self.max_distance
        
        return cost < 0.9  # Fallback threshold


class CascadeHungarianMatcher:
    """
    Cascade matching for handling multiple confidence levels.
    
    First matches high-confidence detections, then low-confidence.
    Based on ByteTrack's approach for better handling of occluded targets.
    """
    
    def __init__(
        self,
        high_threshold: float = 0.6,
        low_threshold: float = 0.1,
        iou_threshold: float = 0.3,
        max_distance: float = 100.0,
    ):
        """
        Initialize cascade matcher.
        
        Args:
            high_threshold: Threshold for high-confidence detections
            low_threshold: Threshold for low-confidence detections
            iou_threshold: IoU threshold for matching
            max_distance: Maximum distance for matching
        """
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        
        self.high_matcher = HungarianMatcher(
            cost_metric="combined",
            iou_threshold=iou_threshold,
            max_distance=max_distance,
        )
        
        self.low_matcher = HungarianMatcher(
            cost_metric="iou",
            iou_threshold=iou_threshold * 0.5,  # More lenient for low-conf dets
            max_distance=max_distance * 1.5,
        )
    
    def match(
        self,
        detection_bboxes: List[Tuple[int, int, int, int]],
        detection_scores: List[float],
        track_bboxes: List[Tuple[int, int, int, int]],
        track_ages: Optional[List[int]] = None,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        Cascade matching with high/low confidence separation.
        
        Args:
            detection_bboxes: List of detection bounding boxes
            detection_scores: Confidence scores for detections
            track_bboxes: List of predicted track bounding boxes
            track_ages: Optional ages (frames since update) for tracks
            
        Returns:
            Tuple of (matches, unmatched_detections, unmatched_tracks)
        """
        num_dets = len(detection_bboxes)
        
        # Separate high and low confidence detections
        high_conf_indices = []
        low_conf_indices = []
        
        for i, score in enumerate(detection_scores):
            if score >= self.high_threshold:
                high_conf_indices.append(i)
            elif score >= self.low_threshold:
                low_conf_indices.append(i)
        
        all_matches = []
        remaining_tracks = list(range(len(track_bboxes)))
        all_unmatched_dets = []
        
        # First stage: Match high-confidence detections
        if high_conf_indices and remaining_tracks:
            high_bboxes = [detection_bboxes[i] for i in high_conf_indices]
            high_scores = [detection_scores[i] for i in high_conf_indices]
            track_subset = [track_bboxes[i] for i in remaining_tracks]
            
            matches, unmatched_dets, unmatched_tracks = self.high_matcher.match(
                high_bboxes, track_subset, high_scores
            )
            
            # Map back to original indices
            for det_idx, track_idx in matches:
                all_matches.append((
                    high_conf_indices[det_idx],
                    remaining_tracks[track_idx]
                ))
            
            # Update remaining tracks
            matched_track_indices = [remaining_tracks[i] for _, i in matches]
            remaining_tracks = [t for t in remaining_tracks if t not in matched_track_indices]
            
            # Track unmatched high-conf detections
            all_unmatched_dets.extend([high_conf_indices[i] for i in unmatched_dets])
        else:
            all_unmatched_dets.extend(high_conf_indices)
        
        # Second stage: Match low-confidence detections to remaining tracks
        if low_conf_indices and remaining_tracks:
            low_bboxes = [detection_bboxes[i] for i in low_conf_indices]
            low_scores = [detection_scores[i] for i in low_conf_indices]
            track_subset = [track_bboxes[i] for i in remaining_tracks]
            
            matches, unmatched_dets, unmatched_tracks = self.low_matcher.match(
                low_bboxes, track_subset, low_scores
            )
            
            # Map back to original indices
            for det_idx, track_idx in matches:
                all_matches.append((
                    low_conf_indices[det_idx],
                    remaining_tracks[track_idx]
                ))
            
            # Update remaining tracks
            matched_track_indices = [remaining_tracks[i] for _, i in matches]
            remaining_tracks = [t for t in remaining_tracks if t not in matched_track_indices]
            
            # Track unmatched low-conf detections
            all_unmatched_dets.extend([low_conf_indices[i] for i in unmatched_dets])
        else:
            all_unmatched_dets.extend(low_conf_indices)
        
        return all_matches, sorted(all_unmatched_dets), sorted(remaining_tracks)
