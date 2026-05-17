import cv2
import numpy as np
from typing import List, Tuple, Dict, Any
from tracker import Detection, TrackedObject
import colorsys

def process_detections(yolo_results) -> List[Detection]:
    """
    Convert YOLO results to Detection objects.
    
    Args:
        yolo_results: YOLO model results object
        
    Returns:
        List of Detection objects
    """
    detections = []
    
    if len(yolo_results.boxes) > 0:
        boxes = yolo_results.boxes.xyxy.cpu().numpy()
        scores = yolo_results.boxes.conf.cpu().numpy()
        classes = yolo_results.boxes.cls.cpu().numpy() if yolo_results.boxes.cls is not None else None
        
        for i, (box, score) in enumerate(zip(boxes, scores)):
            class_id = int(classes[i]) if classes is not None else 0
            
            # Filter for 'Person' class only (class_id = 5 based on your model classes)
            # Model classes: ['Earplug', 'Gloves', 'Goggles', 'Helmet', 'Mask', 'Person', 'Shoes', 'Vest']
            # Person is at index 5
            if class_id == 5:  # Only process Person detections
                detection = Detection(
                    bbox=box.tolist(),
                    confidence=float(score),
                    class_id=class_id
                )
                detections.append(detection)
    
    return detections

def generate_colors(num_colors: int) -> List[Tuple[int, int, int]]:
    """
    Generate distinct colors for tracking visualization.
    
    Args:
        num_colors: Number of colors to generate
        
    Returns:
        List of BGR color tuples
    """
    colors = []
    for i in range(num_colors):
        hue = i / num_colors
        rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
        bgr = tuple(int(c * 255) for c in reversed(rgb))
        colors.append(bgr)
    return colors

def draw_bounding_box(frame: np.ndarray, bbox: List[float], label: str, 
                     color: Tuple[int, int, int], thickness: int = 2) -> np.ndarray:
    """
    Draw bounding box with label on frame.
    
    Args:
        frame: Input frame
        bbox: Bounding box coordinates [x1, y1, x2, y2]
        label: Text label to display
        color: Box color in BGR format
        thickness: Box line thickness
        
    Returns:
        Frame with bounding box drawn
    """
    x1, y1, x2, y2 = map(int, bbox)
    
    # Draw bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    
    # Draw label background
    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
    cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                 (x1 + label_size[0] + 10, y1), color, -1)
    
    # Draw label text
    cv2.putText(frame, label, (x1 + 5, y1 - 5), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return frame

def draw_trail(frame: np.ndarray, trail: List[Tuple[float, float]], 
               color: Tuple[int, int, int], max_length: int = 30) -> np.ndarray:
    """
    Draw tracking trail for an object.
    
    Args:
        frame: Input frame
        trail: List of center points in the trail
        color: Trail color in BGR format
        max_length: Maximum number of points to draw
        
    Returns:
        Frame with trail drawn
    """
    if len(trail) < 2:
        return frame
    
    # Limit trail length
    trail_points = trail[-max_length:] if len(trail) > max_length else trail
    
    # Draw trail lines with fading effect
    for i in range(1, len(trail_points)):
        alpha = i / len(trail_points)  # Fade effect
        thickness = max(1, int(3 * alpha))
        
        pt1 = (int(trail_points[i-1][0]), int(trail_points[i-1][1]))
        pt2 = (int(trail_points[i][0]), int(trail_points[i][1]))
        
        # Apply alpha to color
        faded_color = tuple(int(c * alpha) for c in color)
        
        cv2.line(frame, pt1, pt2, faded_color, thickness)
    
    return frame

def draw_center_point(frame: np.ndarray, center: Tuple[float, float], 
                     color: Tuple[int, int, int], radius: int = 4) -> np.ndarray:
    """
    Draw center point of tracked object.
    
    Args:
        frame: Input frame
        center: Center coordinates (x, y)
        color: Point color in BGR format
        radius: Point radius
        
    Returns:
        Frame with center point drawn
    """
    center_int = (int(center[0]), int(center[1]))
    cv2.circle(frame, center_int, radius, color, -1)
    cv2.circle(frame, center_int, radius + 2, (255, 255, 255), 1)
    
    return frame

def draw_counting_info(frame: np.ndarray, in_count: int, out_count: int, 
                      position: str = "top-left") -> np.ndarray:
    """
    Draw counting information on frame.
    
    Args:
        frame: Input frame
        in_count: Number of IN crossings
        out_count: Number of OUT crossings
        position: Position to draw info ("top-left", "top-right", etc.)
        
    Returns:
        Frame with counting info drawn
    """
    net_count = in_count - out_count
    
    # Define text lines
    lines = [
        f"IN: {in_count}",
        f"OUT: {out_count}",
        f"NET: {net_count}"
    ]
    
    # Calculate position
    height, width = frame.shape[:2]
    font_scale = 0.8
    thickness = 2
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Get text dimensions
    text_sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
    max_width = max(size[0] for size in text_sizes)
    line_height = max(size[1] for size in text_sizes) + 10
    
    # Calculate starting position based on position parameter
    if position == "top-left":
        start_x, start_y = 20, 40
    elif position == "top-right":
        start_x, start_y = width - max_width - 40, 40
    elif position == "bottom-left":
        start_x, start_y = 20, height - len(lines) * line_height - 20
    else:  # bottom-right
        start_x, start_y = width - max_width - 40, height - len(lines) * line_height - 20
    
    # Draw background rectangle
    bg_x1 = start_x - 10
    bg_y1 = start_y - 30
    bg_x2 = start_x + max_width + 20
    bg_y2 = start_y + len(lines) * line_height
    
    # Semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 0, 0), -1)
    frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
    
    # Draw text lines
    colors = [(0, 255, 0), (0, 0, 255), (255, 255, 0)]  # Green, Red, Yellow
    
    for i, (line, color) in enumerate(zip(lines, colors)):
        y_pos = start_y + i * line_height
        cv2.putText(frame, line, (start_x, y_pos), font, font_scale, color, thickness)
    
    return frame

def draw_results(frame: np.ndarray, tracked_objects: List[TrackedObject], 
                line_coords: Tuple[Tuple[int, int], Tuple[int, int]], 
                in_count: int, out_count: int, 
                show_trails: bool = True, show_ids: bool = True) -> np.ndarray:
    """
    Draw complete visualization with all tracking results.
    
    Args:
        frame: Input frame
        tracked_objects: List of tracked objects
        line_coords: Counting line coordinates
        in_count: Current IN count
        out_count: Current OUT count
        show_trails: Whether to show object trails
        show_ids: Whether to show object IDs
        
    Returns:
        Annotated frame
    """
    result_frame = frame.copy()
    
    # Generate colors for different track IDs
    if tracked_objects:
        max_id = max(obj.track_id for obj in tracked_objects)
        colors = generate_colors(max_id + 1)
    else:
        colors = []
    
    # Draw tracked objects
    for obj in tracked_objects:
        color = colors[obj.track_id % len(colors)] if colors else (0, 255, 0)
        
        # Draw bounding box
        label = f"ID:{obj.track_id}" if show_ids else "Person"
        if obj.confidence > 0:
            label += f" {obj.confidence:.2f}"
        
        result_frame = draw_bounding_box(result_frame, obj.bbox, label, color)
        
        # Draw center point
        result_frame = draw_center_point(result_frame, obj.center, color)
        
        # Draw trail
        if show_trails and len(obj.trail) > 1:
            result_frame = draw_trail(result_frame, obj.trail, color)
    
    # Draw counting line
    if line_coords[0] != (0, 0) or line_coords[1] != (0, 0):
        start_point, end_point = line_coords
        cv2.line(result_frame, start_point, end_point, (0, 255, 255), 3)
        
        # Add direction arrows
        mid_x = (start_point[0] + end_point[0]) // 2
        mid_y = start_point[1]  # Line is horizontal
        
        # IN arrow (pointing down)
        cv2.arrowedLine(result_frame, 
                       (mid_x - 30, mid_y - 15),
                       (mid_x - 30, mid_y + 15),
                       (0, 255, 0), 2, tipLength=0.3)
        cv2.putText(result_frame, "IN", (mid_x - 40, mid_y - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # OUT arrow (pointing up)
        cv2.arrowedLine(result_frame, 
                       (mid_x + 30, mid_y + 15),
                       (mid_x + 30, mid_y - 15),
                       (0, 0, 255), 2, tipLength=0.3)
        cv2.putText(result_frame, "OUT", (mid_x + 20, mid_y + 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    # Draw counting information
    result_frame = draw_counting_info(result_frame, in_count, out_count, "top-left")
    
    # Add timestamp
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(result_frame, timestamp, (10, frame.shape[0] - 10),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return result_frame

def resize_frame(frame: np.ndarray, max_width: int = 1280, max_height: int = 720) -> np.ndarray:
    """
    Resize frame while maintaining aspect ratio.
    
    Args:
        frame: Input frame
        max_width: Maximum width
        max_height: Maximum height
        
    Returns:
        Resized frame
    """
    height, width = frame.shape[:2]
    
    # Calculate scaling factor
    scale_w = max_width / width
    scale_h = max_height / height
    scale = min(scale_w, scale_h, 1.0)  # Don't upscale
    
    if scale < 1.0:
        new_width = int(width * scale)
        new_height = int(height * scale)
        frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
    
    return frame

def validate_video_file(file_path: str) -> bool:
    """
    Validate if file is a readable video.
    
    Args:
        file_path: Path to video file
        
    Returns:
        True if valid video file, False otherwise
    """
    try:
        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            return False
        
        # Try to read first frame
        ret, _ = cap.read()
        cap.release()
        
        return ret
    except Exception:
        return False

def validate_image_file(file_path: str) -> bool:
    """
    Validate if file is a readable image.
    
    Args:
        file_path: Path to image file
        
    Returns:
        True if valid image file, False otherwise
    """
    try:
        image = cv2.imread(file_path)
        return image is not None
    except Exception:
        return False

def get_video_info(file_path: str) -> Dict[str, Any]:
    """
    Get video file information.
    
    Args:
        file_path: Path to video file
        
    Returns:
        Dictionary with video information
    """
    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        return {}
    
    info = {
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'duration': cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    }
    
    cap.release()
    return info