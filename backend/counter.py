import cv2
import numpy as np
from typing import List, Tuple, Dict, Set
from tracker import TrackedObject
import math

class LineCounter:
    """
    Line-based counting system for IN/OUT detection.
    Tracks when objects cross a defined counting line.
    """
    
    def __init__(self):
        self.counting_line_y = None
        self.line_start_x = 0
        self.line_end_x = 0
        self.in_count = 0
        self.out_count = 0
        self.crossed_objects: Dict[int, str] = {}  # track_id -> last_position ('above'/'below')
        self.counted_objects: Set[int] = set()  # Objects that have been counted in current session
        self.buffer_zone = 20  # Pixels of buffer to avoid noise
        
    def set_counting_line(self, y_position: int, frame_width: int, margin: int = 50):
        """
        Set the counting line position.
        
        Args:
            y_position: Y coordinate of the counting line
            frame_width: Width of the frame
            margin: Margin from frame edges
        """
        self.counting_line_y = y_position
        self.line_start_x = margin
        self.line_end_x = frame_width - margin
        
        # Reset counts when line is repositioned
        self.reset_counts()
    
    def reset_counts(self):
        """Reset all counting data."""
        self.in_count = 0
        self.out_count = 0
        self.crossed_objects.clear()
        self.counted_objects.clear()
    
    def get_line_coords(self) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """Get line coordinates for drawing."""
        if self.counting_line_y is None:
            return ((0, 0), (0, 0))
        
        return ((self.line_start_x, self.counting_line_y), 
                (self.line_end_x, self.counting_line_y))
    
    def _is_object_crossing_line(self, center: Tuple[float, float]) -> bool:
        """Check if object center is within the line's X bounds."""
        x, y = center
        return self.line_start_x <= x <= self.line_end_x
    
    def _get_object_position_relative_to_line(self, center: Tuple[float, float]) -> str:
        """
        Determine if object is above or below the counting line.
        
        Args:
            center: (x, y) center coordinates of the object
            
        Returns:
            'above' if object is above the line, 'below' if below
        """
        _, y = center
        return 'above' if y < self.counting_line_y else 'below'
    
    def _has_crossed_line(self, track_id: int, current_position: str) -> Tuple[bool, str]:
        """
        Check if an object has crossed the counting line.
        
        Args:
            track_id: Unique identifier of the tracked object
            current_position: Current position relative to line ('above'/'below')
            
        Returns:
            (has_crossed, direction) where direction is 'in' or 'out'
        """
        if track_id not in self.crossed_objects:
            # First time seeing this object
            self.crossed_objects[track_id] = current_position
            return False, ""
        
        previous_position = self.crossed_objects[track_id]
        
        # Check for line crossing
        if previous_position != current_position:
            self.crossed_objects[track_id] = current_position
            
            # Determine direction based on crossing
            if previous_position == 'above' and current_position == 'below':
                return True, 'in'  # Crossing downward = IN
            elif previous_position == 'below' and current_position == 'above':
                return True, 'out'  # Crossing upward = OUT
        
        return False, ""
    
    def update_counts(self, tracked_objects: List[TrackedObject]):
        """
        Update IN/OUT counts based on tracked objects.
        
        Args:
            tracked_objects: List of currently tracked objects
        """
        if self.counting_line_y is None:
            return
        
        current_track_ids = set()
        
        for obj in tracked_objects:
            track_id = obj.track_id
            center = obj.center
            current_track_ids.add(track_id)
            
            # Only count objects that are crossing the line horizontally
            if not self._is_object_crossing_line(center):
                continue
            
            # Check if object is far enough from line to avoid noise
            distance_from_line = abs(center[1] - self.counting_line_y)
            if distance_from_line > self.buffer_zone:
                current_position = self._get_object_position_relative_to_line(center)
                has_crossed, direction = self._has_crossed_line(track_id, current_position)
                
                if has_crossed and track_id not in self.counted_objects:
                    if direction == 'in':
                        self.in_count += 1
                    elif direction == 'out':
                        self.out_count += 1
                    
                    # Mark this object as counted to prevent double counting
                    self.counted_objects.add(track_id)
        
        # Clean up tracking data for objects that are no longer visible
        disappeared_objects = set(self.crossed_objects.keys()) - current_track_ids
        for track_id in disappeared_objects:
            if track_id in self.crossed_objects:
                del self.crossed_objects[track_id]
            # Keep counted_objects to prevent double counting if object reappears
    
    def get_stats(self) -> Dict[str, int]:
        """Get current counting statistics."""
        return {
            'in_count': self.in_count,
            'out_count': self.out_count,
            'net_count': self.in_count - self.out_count
        }
    
    def draw_counting_line(self, frame: np.ndarray, color: Tuple[int, int, int] = (0, 255, 255), 
                          thickness: int = 3) -> np.ndarray:
        """
        Draw the counting line on the frame.
        
        Args:
            frame: Input frame
            color: Line color in BGR format
            thickness: Line thickness
            
        Returns:
            Frame with counting line drawn
        """
        if self.counting_line_y is None:
            return frame
        
        start_point, end_point = self.get_line_coords()
        cv2.line(frame, start_point, end_point, color, thickness)
        
        # Add arrow indicators for direction
        mid_x = (start_point[0] + end_point[0]) // 2
        
        # IN arrow (pointing down)
        cv2.arrowedLine(frame, 
                       (mid_x - 30, self.counting_line_y - 15),
                       (mid_x - 30, self.counting_line_y + 15),
                       (0, 255, 0), 2, tipLength=0.3)
        cv2.putText(frame, "IN", (mid_x - 40, self.counting_line_y - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # OUT arrow (pointing up)
        cv2.arrowedLine(frame, 
                       (mid_x + 30, self.counting_line_y + 15),
                       (mid_x + 30, self.counting_line_y - 15),
                       (0, 0, 255), 2, tipLength=0.3)
        cv2.putText(frame, "OUT", (mid_x + 20, self.counting_line_y + 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        return frame


class ZoneCounter:
    """
    Zone-based counting system as alternative to line counting.
    Defines entry and exit zones for more robust counting.
    """
    
    def __init__(self):
        self.entry_zone = None  # (x1, y1, x2, y2)
        self.exit_zone = None   # (x1, y1, x2, y2)
        self.in_count = 0
        self.out_count = 0
        self.object_states: Dict[int, str] = {}  # track_id -> state ('entry'/'exit'/'counted_in'/'counted_out')
    
    def set_zones(self, frame_width: int, frame_height: int, zone_height: int = 100):
        """
        Set entry and exit zones.
        
        Args:
            frame_width: Width of the frame
            frame_height: Height of the frame
            zone_height: Height of each zone
        """
        center_y = frame_height // 2
        
        # Entry zone (above center)
        self.entry_zone = (50, center_y - zone_height, frame_width - 50, center_y)
        
        # Exit zone (below center)
        self.exit_zone = (50, center_y, frame_width - 50, center_y + zone_height)
    
    def _point_in_zone(self, point: Tuple[float, float], zone: Tuple[int, int, int, int]) -> bool:
        """Check if point is inside zone."""
        x, y = point
        x1, y1, x2, y2 = zone
        return x1 <= x <= x2 and y1 <= y <= y2
    
    def update_counts(self, tracked_objects: List[TrackedObject]):
        """Update counts based on zone transitions."""
        if self.entry_zone is None or self.exit_zone is None:
            return
        
        for obj in tracked_objects:
            track_id = obj.track_id
            center = obj.center
            
            current_state = self.object_states.get(track_id, 'unknown')
            
            # Check zone occupancy
            in_entry = self._point_in_zone(center, self.entry_zone)
            in_exit = self._point_in_zone(center, self.exit_zone)
            
            # State transitions
            if in_entry and current_state not in ['counted_in', 'entry']:
                self.object_states[track_id] = 'entry'
            elif in_exit and current_state == 'entry':
                self.object_states[track_id] = 'counted_in'
                self.in_count += 1
            elif in_exit and current_state not in ['counted_out', 'exit']:
                self.object_states[track_id] = 'exit'
            elif in_entry and current_state == 'exit':
                self.object_states[track_id] = 'counted_out'
                self.out_count += 1
    
    def draw_zones(self, frame: np.ndarray) -> np.ndarray:
        """Draw entry and exit zones on frame."""
        if self.entry_zone is None or self.exit_zone is None:
            return frame
        
        # Draw entry zone (green)
        x1, y1, x2, y2 = self.entry_zone
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, "ENTRY", (x1 + 10, y1 + 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Draw exit zone (red)
        x1, y1, x2, y2 = self.exit_zone
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(frame, "EXIT", (x1 + 10, y1 + 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        return frame