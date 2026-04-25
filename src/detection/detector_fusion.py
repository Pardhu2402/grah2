"""
Detector Fusion
================
Fuses detections from multiple detection methods for improved accuracy.
Combines background subtraction, motion detection, and CNN outputs.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
from .background_subtractor import Detection


def iou(box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
    """
    Calculate Intersection over Union between two boxes.
    
    Args:
        box1, box2: Boxes in (x, y, w, h) format
        
    Returns:
        IoU value between 0 and 1
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # Convert to (x1, y1, x2, y2)
    x1_max = x1 + w1
    y1_max = y1 + h1
    x2_max = x2 + w2
    y2_max = y2 + h2
    
    # Calculate intersection
    inter_x1 = max(x1, x2)
    inter_y1 = max(y1, y2)
    inter_x2 = min(x1_max, x2_max)
    inter_y2 = min(y1_max, y2_max)
    
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    
    # Calculate union
    area1 = w1 * h1
    area2 = w2 * h2
    union_area = area1 + area2 - inter_area
    
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area


class DetectorFusion:
    """
    Fuses detections from multiple sources.
    
    Fusion methods:
    - weighted: Weighted combination of detectors
    - union: Keep all detections with NMS
    - intersection: Only keep overlapping detections
    - cascade: Use fast detector then refine with CNN
    
    Example:
        >>> fusion = DetectorFusion(method="weighted", bg_weight=0.4, cnn_weight=0.6)
        >>> combined = fusion.fuse(bg_detections, motion_detections, cnn_detections)
    """
    
    def __init__(
        self,
        method: str = "weighted",
        bg_weight: float = 0.4,
        motion_weight: float = 0.3,
        cnn_weight: float = 0.6,
        iou_threshold: float = 0.5,
        nms_threshold: float = 0.4,
        min_confidence: float = 0.2,
    ):
        """
        Initialize detector fusion.
        
        Args:
            method: Fusion method ("weighted", "union", "intersection", "cascade")
            bg_weight: Weight for background subtraction detections
            motion_weight: Weight for motion detections
            cnn_weight: Weight for CNN detections
            iou_threshold: IoU threshold for matching detections
            nms_threshold: NMS threshold for final output
            min_confidence: Minimum confidence for output detections
        """
        self.method = method.lower()
        self.bg_weight = bg_weight
        self.motion_weight = motion_weight
        self.cnn_weight = cnn_weight
        self.iou_threshold = iou_threshold
        self.nms_threshold = nms_threshold
        self.min_confidence = min_confidence
    
    def fuse(
        self,
        bg_detections: Optional[List[Detection]] = None,
        motion_detections: Optional[List[Detection]] = None,
        cnn_detections: Optional[List[Detection]] = None,
    ) -> List[Detection]:
        """
        Fuse detections from multiple sources.
        
        Args:
            bg_detections: Detections from background subtraction
            motion_detections: Detections from motion detection
            cnn_detections: Detections from CNN detector
            
        Returns:
            Fused list of detections
        """
        bg_detections = bg_detections or []
        motion_detections = motion_detections or []
        cnn_detections = cnn_detections or []
        
        if self.method == "weighted":
            return self._fuse_weighted(bg_detections, motion_detections, cnn_detections)
        elif self.method == "union":
            return self._fuse_union(bg_detections, motion_detections, cnn_detections)
        elif self.method == "intersection":
            return self._fuse_intersection(bg_detections, motion_detections, cnn_detections)
        elif self.method == "cascade":
            return self._fuse_cascade(bg_detections, motion_detections, cnn_detections)
        else:
            raise ValueError(f"Unknown fusion method: {self.method}")
    
    def _fuse_weighted(
        self,
        bg_dets: List[Detection],
        motion_dets: List[Detection],
        cnn_dets: List[Detection],
    ) -> List[Detection]:
        """
        Fuse with weighted confidence boosting.
        
        If a detection is confirmed by multiple sources, boost its confidence.
        """
        all_dets = []
        
        # Add weighted detections
        for det in bg_dets:
            weighted_det = Detection(
                bbox=det.bbox,
                confidence=det.confidence * self.bg_weight,
                center=det.center,
                area=det.area,
                contour=det.contour
            )
            all_dets.append((weighted_det, 'bg'))
        
        for det in motion_dets:
            weighted_det = Detection(
                bbox=det.bbox,
                confidence=det.confidence * self.motion_weight,
                center=det.center,
                area=det.area,
                contour=det.contour
            )
            all_dets.append((weighted_det, 'motion'))
        
        for det in cnn_dets:
            # CNN detections usually have higher quality
            weighted_det = Detection(
                bbox=det.bbox,
                confidence=det.confidence * self.cnn_weight,
                center=det.center,
                area=det.area,
                contour=det.contour
            )
            all_dets.append((weighted_det, 'cnn'))
        
        if not all_dets:
            return []
        
        # Merge overlapping detections
        merged = self._merge_overlapping([d[0] for d in all_dets])
        
        # Apply NMS
        return self._apply_nms(merged)
    
    def _fuse_union(
        self,
        bg_dets: List[Detection],
        motion_dets: List[Detection],
        cnn_dets: List[Detection],
    ) -> List[Detection]:
        """Keep all unique detections after NMS."""
        all_dets = bg_dets + motion_dets + cnn_dets
        return self._apply_nms(all_dets)
    
    def _fuse_intersection(
        self,
        bg_dets: List[Detection],
        motion_dets: List[Detection],
        cnn_dets: List[Detection],
    ) -> List[Detection]:
        """
        Only keep detections that appear in multiple sources.
        High precision, lower recall.
        """
        result = []
        
        # Prefer CNN detections, confirm with BG or motion
        for cnn_det in cnn_dets:
            confirmed = False
            
            # Check if confirmed by background subtraction
            for bg_det in bg_dets:
                if iou(cnn_det.bbox, bg_det.bbox) > self.iou_threshold:
                    confirmed = True
                    break
            
            # Check if confirmed by motion
            if not confirmed:
                for motion_det in motion_dets:
                    if iou(cnn_det.bbox, motion_det.bbox) > self.iou_threshold:
                        confirmed = True
                        break
            
            if confirmed:
                # Boost confidence for confirmed detections
                boosted = Detection(
                    bbox=cnn_det.bbox,
                    confidence=min(1.0, cnn_det.confidence * 1.5),
                    center=cnn_det.center,
                    area=cnn_det.area,
                )
                result.append(boosted)
        
        # Also check BG+motion intersection (without CNN)
        for bg_det in bg_dets:
            for motion_det in motion_dets:
                if iou(bg_det.bbox, motion_det.bbox) > self.iou_threshold:
                    # Check not already in result
                    duplicate = False
                    for r in result:
                        if iou(bg_det.bbox, r.bbox) > self.iou_threshold:
                            duplicate = True
                            break
                    
                    if not duplicate:
                        merged = self._merge_two(bg_det, motion_det)
                        result.append(merged)
        
        return self._apply_nms(result)
    
    def _fuse_cascade(
        self,
        bg_dets: List[Detection],
        motion_dets: List[Detection],
        cnn_dets: List[Detection],
    ) -> List[Detection]:
        """
        Cascade fusion: Use fast detectors to filter, then use CNN.
        
        Fast detectors (BG, motion) identify regions of interest.
        CNN refines detections in those regions.
        """
        # If no CNN detections, fall back to BG+motion
        if not cnn_dets:
            return self._fuse_weighted(bg_dets, motion_dets, [])
        
        result = []
        
        # Use BG+motion as attention regions
        attention_regions = []
        for det in bg_dets + motion_dets:
            # Expand region slightly
            x, y, w, h = det.bbox
            margin = max(w, h) // 4
            expanded = (
                max(0, x - margin),
                max(0, y - margin),
                w + 2 * margin,
                h + 2 * margin
            )
            attention_regions.append(expanded)
        
        # Filter CNN detections by attention regions
        for cnn_det in cnn_dets:
            in_attention = False
            for region in attention_regions:
                if iou(cnn_det.bbox, region) > 0.1:  # Low threshold for overlap
                    in_attention = True
                    break
            
            if in_attention:
                # CNN detection in attention region - high confidence
                boosted = Detection(
                    bbox=cnn_det.bbox,
                    confidence=min(1.0, cnn_det.confidence * 1.2),
                    center=cnn_det.center,
                    area=cnn_det.area,
                )
                result.append(boosted)
            else:
                # CNN detection outside attention - keep but lower confidence
                result.append(cnn_det)
        
        return self._apply_nms(result)
    
    def _merge_overlapping(self, detections: List[Detection]) -> List[Detection]:
        """Merge overlapping detections."""
        if len(detections) <= 1:
            return detections
        
        # Group overlapping detections
        groups = []
        used = set()
        
        for i, det1 in enumerate(detections):
            if i in used:
                continue
            
            group = [det1]
            used.add(i)
            
            for j, det2 in enumerate(detections[i+1:], i+1):
                if j in used:
                    continue
                
                if iou(det1.bbox, det2.bbox) > self.iou_threshold:
                    group.append(det2)
                    used.add(j)
            
            groups.append(group)
        
        # Merge each group
        merged = []
        for group in groups:
            if len(group) == 1:
                merged.append(group[0])
            else:
                merged.append(self._merge_group(group))
        
        return merged
    
    def _merge_group(self, detections: List[Detection]) -> Detection:
        """Merge a group of overlapping detections."""
        # Weight by confidence
        total_conf = sum(d.confidence for d in detections)
        if total_conf == 0:
            total_conf = 1
        
        # Weighted average of bounding boxes
        x = sum(d.bbox[0] * d.confidence for d in detections) / total_conf
        y = sum(d.bbox[1] * d.confidence for d in detections) / total_conf
        w = sum(d.bbox[2] * d.confidence for d in detections) / total_conf
        h = sum(d.bbox[3] * d.confidence for d in detections) / total_conf
        
        # Boost confidence for multi-source detections
        merged_conf = min(1.0, max(d.confidence for d in detections) * (1 + 0.2 * (len(detections) - 1)))
        
        return Detection(
            bbox=(int(x), int(y), int(w), int(h)),
            confidence=merged_conf,
            center=(int(x + w/2), int(y + h/2)),
            area=int(w * h),
        )
    
    def _merge_two(self, det1: Detection, det2: Detection) -> Detection:
        """Merge two detections."""
        return self._merge_group([det1, det2])
    
    def _apply_nms(self, detections: List[Detection]) -> List[Detection]:
        """Apply Non-Maximum Suppression."""
        if not detections:
            return []
        
        # Filter by minimum confidence
        detections = [d for d in detections if d.confidence >= self.min_confidence]
        
        if not detections:
            return []
        
        # Convert to format for NMS
        boxes = np.array([
            [d.bbox[0], d.bbox[1], d.bbox[0] + d.bbox[2], d.bbox[1] + d.bbox[3]]
            for d in detections
        ])
        scores = np.array([d.confidence for d in detections])
        
        # Apply NMS
        indices = cv2.dnn.NMSBoxes(
            boxes.tolist(),
            scores.tolist(),
            self.min_confidence,
            self.nms_threshold
        )
        
        if len(indices) > 0:
            indices = indices.flatten()
            return [detections[i] for i in indices]
        
        return []


class AdaptiveFusion(DetectorFusion):
    """
    Adaptive fusion that adjusts weights based on scene conditions.
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._detection_history = []
    
    def fuse(
        self,
        bg_detections: Optional[List[Detection]] = None,
        motion_detections: Optional[List[Detection]] = None,
        cnn_detections: Optional[List[Detection]] = None,
    ) -> List[Detection]:
        """Fuse with adaptive weights."""
        bg_detections = bg_detections or []
        motion_detections = motion_detections or []
        cnn_detections = cnn_detections or []
        
        # Update weights based on detection counts
        self._adapt_weights(
            len(bg_detections),
            len(motion_detections),
            len(cnn_detections)
        )
        
        return super().fuse(bg_detections, motion_detections, cnn_detections)
    
    def _adapt_weights(
        self,
        bg_count: int,
        motion_count: int,
        cnn_count: int,
    ) -> None:
        """Adapt weights based on detector performance."""
        total = bg_count + motion_count + cnn_count + 1  # +1 to avoid division by zero
        
        # If CNN is producing fewer detections, rely more on BG/motion
        if cnn_count == 0 and (bg_count > 0 or motion_count > 0):
            self.bg_weight = 0.5
            self.motion_weight = 0.5
            self.cnn_weight = 0.0
        else:
            # Normal operation
            self.bg_weight = 0.3
            self.motion_weight = 0.2
            self.cnn_weight = 0.5
