import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import math

@dataclass
class Detection:
    bbox: List[float]  # [x1, y1, x2, y2]
    confidence: float
    class_id: int = 0  # person class

@dataclass
class TrackedObject:
    track_id: int
    bbox: List[float]  # [x1, y1, x2, y2]
    center: Tuple[float, float]
    confidence: float
    age: int
    trail: List[Tuple[float, float]]  # History of center points

class PersonTracker:
    """
    Simple tracking implementation using centroid tracking with Kalman filter-like prediction.
    Alternative to DeepSORT for simpler deployment without external dependencies.
    """
    
    def __init__(self, max_disappeared: int = 30, max_distance: float = 100):
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.next_object_id = 0
        self.objects: Dict[int, TrackedObject] = {}
        self.disappeared: Dict[int, int] = {}
        
    def register(self, detection: Detection) -> TrackedObject:
        """Register a new object for tracking."""
        bbox = detection.bbox
        center = self._get_center(bbox)
        
        tracked_obj = TrackedObject(
            track_id=self.next_object_id,
            bbox=bbox,
            center=center,
            confidence=detection.confidence,
            age=0,
            trail=[center]
        )
        
        self.objects[self.next_object_id] = tracked_obj
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1
        
        return tracked_obj
    
    def deregister(self, object_id: int):
        """Remove an object from tracking."""
        if object_id in self.objects:
            del self.objects[object_id]
        if object_id in self.disappeared:
            del self.disappeared[object_id]
    
    def _get_center(self, bbox: List[float]) -> Tuple[float, float]:
        """Calculate center point of bounding box."""
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        return (center_x, center_y)
    
    def _calculate_distance(self, point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
        """Calculate Euclidean distance between two points."""
        return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def _predict_next_position(self, tracked_obj: TrackedObject) -> Tuple[float, float]:
        """Simple prediction based on recent movement."""
        if len(tracked_obj.trail) < 2:
            return tracked_obj.center
        
        # Use last two positions to predict next position
        last_pos = tracked_obj.trail[-1]
        prev_pos = tracked_obj.trail[-2]
        
        dx = last_pos[0] - prev_pos[0]
        dy = last_pos[1] - prev_pos[1]
        
        predicted_x = last_pos[0] + dx
        predicted_y = last_pos[1] + dy
        
        return (predicted_x, predicted_y)
    
    def update(self, detections: List[Detection], frame: Optional[np.ndarray] = None) -> List[TrackedObject]:
        """
        Update tracker with new detections.
        
        Args:
            detections: List of detections from YOLO
            frame: Current frame (optional, for future enhancements)
            
        Returns:
            List of currently tracked objects
        """
        if len(detections) == 0:
            # Mark all existing objects as disappeared
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return list(self.objects.values())
        
        # If no existing objects, register all detections as new
        if len(self.objects) == 0:
            for detection in detections:
                self.register(detection)
            return list(self.objects.values())
        
        # Compute distance matrix between existing objects and new detections
        object_centers = []
        object_ids = []
        
        for object_id, tracked_obj in self.objects.items():
            predicted_center = self._predict_next_position(tracked_obj)
            object_centers.append(predicted_center)
            object_ids.append(object_id)
        
        detection_centers = [self._get_center(det.bbox) for det in detections]
        
        # Compute distance matrix
        D = np.zeros((len(object_centers), len(detection_centers)))
        for i in range(len(object_centers)):
            for j in range(len(detection_centers)):
                D[i][j] = self._calculate_distance(object_centers[i], detection_centers[j])
        
        # Assign detections to existing objects
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]
        
        used_row_indices = set()
        used_col_indices = set()
        
        for (row, col) in zip(rows, cols):
            if row in used_row_indices or col in used_col_indices:
                continue
            
            if D[row, col] > self.max_distance:
                continue
            
            # Update existing object
            object_id = object_ids[row]
            detection = detections[col]
            
            new_center = self._get_center(detection.bbox)
            self.objects[object_id].bbox = detection.bbox
            self.objects[object_id].center = new_center
            self.objects[object_id].confidence = detection.confidence
            self.objects[object_id].age += 1
            
            # Update trail (keep last 10 positions)
            self.objects[object_id].trail.append(new_center)
            if len(self.objects[object_id].trail) > 10:
                self.objects[object_id].trail = self.objects[object_id].trail[-10:]
            
            self.disappeared[object_id] = 0
            
            used_row_indices.add(row)
            used_col_indices.add(col)
        
        # Handle unmatched detections and objects
        unused_row_indices = set(range(0, D.shape[0])).difference(used_row_indices)
        unused_col_indices = set(range(0, D.shape[1])).difference(used_col_indices)
        
        # Mark unmatched objects as disappeared
        for row in unused_row_indices:
            object_id = object_ids[row]
            self.disappeared[object_id] += 1
            if self.disappeared[object_id] > self.max_disappeared:
                self.deregister(object_id)
        
        # Register new objects for unmatched detections
        for col in unused_col_indices:
            self.register(detections[col])
        
        return list(self.objects.values())
    
    def get_tracked_objects(self) -> List[TrackedObject]:
        """Get all currently tracked objects."""
        return list(self.objects.values())
    
    def reset(self):
        """Reset the tracker state."""
        self.objects.clear()
        self.disappeared.clear()
        self.next_object_id = 0


class DeepSORTTracker:
    """
    Placeholder for DeepSORT implementation.
    For production use, integrate with deep_sort_realtime or similar library.
    """
    
    def __init__(self):
        self.tracker = PersonTracker()  # Fallback to simple tracker
        print("Warning: Using simple tracker instead of DeepSORT. Install deep_sort_realtime for DeepSORT.")
    
    def update(self, detections: List[Detection], frame: Optional[np.ndarray] = None) -> List[TrackedObject]:
        return self.tracker.update(detections, frame)
    
    def reset(self):
        self.tracker.reset()


class ByteTrackTracker:
    """
    Placeholder for ByteTrack implementation.
    For production use, integrate with yolox or similar library.
    """
    
    def __init__(self):
        self.tracker = PersonTracker()  # Fallback to simple tracker
        print("Warning: Using simple tracker instead of ByteTrack. Install yolox for ByteTrack.")
    
    def update(self, detections: List[Detection], frame: Optional[np.ndarray] = None) -> List[TrackedObject]:
        return self.tracker.update(detections, frame)
    
    def reset(self):
        self.tracker.reset()