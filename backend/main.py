from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import cv2
from ultralytics import YOLO
import tempfile
import os
from pathlib import Path
from typing import Dict, Any
import shutil

from tracker import PersonTracker
from counter import LineCounter
from utils import process_detections, draw_results

app = FastAPI(title="Person Detection and Counting API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load custom trained model for person detection
model_path = "../models/best.pt"
if os.path.exists(model_path):
    model = YOLO(model_path)
    print(f"✅ Loaded custom person detection model: {model_path}")
    
    # Display model class information
    if hasattr(model.model, 'names'):
        class_names = model.model.names
        print(f"📋 Model classes: {list(class_names.values())}")
        
        # Find person class index
        person_class_id = None
        for class_id, class_name in class_names.items():
            if class_name.lower() == 'person':
                person_class_id = class_id
                break
        
        if person_class_id is not None:
            print(f"🎯 Person class found at index: {person_class_id}")
        else:
            print("⚠️  Warning: No 'Person' class found in model!")
else:
    # Fallback to default model if best.pt not found
    model = YOLO("yolov8n.pt")
    print("⚠️  Custom model not found. Using default YOLOv8n model.")
    print(f"To use your custom model, place 'best.pt' in: {os.path.abspath(model_path)}")
tracker = PersonTracker()
counter = LineCounter()

UPLOAD_DIR = Path("../runs")
UPLOAD_DIR.mkdir(exist_ok=True)

@app.get("/")
async def root():
    return {"message": "Person Detection and Counting API"}

@app.post("/detect_image")
async def detect_image(file: UploadFile = File(...)) -> Dict[str, Any]:
    """
    Detect persons in an uploaded image and return bounding boxes with detection results.
    """
    print(f"📷 Received image upload: {file.filename}, Content-Type: {file.content_type}, Size: {file.size if hasattr(file, 'size') else 'unknown'}")
    
    # More flexible content type checking
    allowed_types = ["image/", "application/octet-stream"]  # Some browsers send octet-stream
    if file.content_type and not any(file.content_type.startswith(t) for t in allowed_types):
        raise HTTPException(status_code=400, detail=f"Invalid file type: {file.content_type}. Expected image file.")
    
    # Validate filename extension as backup
    if file.filename:
        allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
        file_ext = Path(file.filename).suffix.lower()
        if file_ext not in allowed_extensions:
            raise HTTPException(status_code=400, detail=f"Invalid file extension: {file_ext}. Allowed: {allowed_extensions}")
    
    try:
        # Read file content
        content = await file.read()
        print(f"📊 Read {len(content)} bytes from uploaded file")
        
        if len(content) == 0:
            raise HTTPException(status_code=400, detail="Empty file uploaded")
        
        # Create temporary file with proper extension
        file_ext = Path(file.filename).suffix.lower() if file.filename else ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as temp_file:
            temp_file.write(content)
            temp_file.flush()
            
            print(f"💾 Saved temporary file: {temp_file.name}")
            
            # Try to read image with OpenCV
            image = cv2.imread(temp_file.name)
            if image is None:
                print(f"❌ OpenCV failed to read image: {temp_file.name}")
                # Try with different flags
                image = cv2.imread(temp_file.name, cv2.IMREAD_COLOR)
                if image is None:
                    image = cv2.imread(temp_file.name, cv2.IMREAD_UNCHANGED)
                    if image is not None and len(image.shape) == 3 and image.shape[2] == 4:
                        # Convert RGBA to RGB
                        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
                
                if image is None:
                    raise HTTPException(status_code=400, detail="Could not process image. Please ensure it's a valid image file.")
            
            print(f"🔍 Running detection on image shape: {image.shape}")
            
            # Use custom trained model (no class filtering since it's trained for person detection)
            results = model(image)
            print(f"✅ Model inference completed. Found {len(results[0].boxes) if len(results) > 0 and hasattr(results[0], 'boxes') else 0} detections")
            
            detections = []
            annotated_image = image.copy()
            
            if len(results) > 0 and hasattr(results[0], 'boxes') and len(results[0].boxes) > 0:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                scores = results[0].boxes.conf.cpu().numpy()
                classes = results[0].boxes.cls.cpu().numpy() if hasattr(results[0].boxes, 'cls') else None
                
                print(f"📊 Found {len(boxes)} total detections")
                
                person_count = 0
                for i, (box, score) in enumerate(zip(boxes, scores)):
                    class_id = int(classes[i]) if classes is not None else 0
                    
                    # Only process Person class (class_id = 5)
                    # Model classes: ['Earplug', 'Gloves', 'Goggles', 'Helmet', 'Mask', 'Person', 'Shoes', 'Vest']
                    if class_id == 5:  # Person class
                        x1, y1, x2, y2 = box.astype(int)
                        
                        detections.append({
                            "bbox": [int(x1), int(y1), int(x2), int(y2)],
                            "confidence": float(score),
                            "class": "person"
                        })
                        
                        cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(annotated_image, f"Person {score:.2f}", 
                                  (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                        person_count += 1
                        print(f"  Person {person_count}: bbox=({x1},{y1},{x2},{y2}), conf={score:.3f}")
                    else:
                        # Log other detections but don't process them
                        class_names = ['Earplug', 'Gloves', 'Goggles', 'Helmet', 'Mask', 'Person', 'Shoes', 'Vest']
                        class_name = class_names[class_id] if class_id < len(class_names) else f"Unknown_{class_id}"
                        print(f"  Ignoring {class_name} detection (class_id={class_id}, conf={score:.3f})")
                
                print(f"✅ Filtered to {person_count} person detections out of {len(boxes)} total")
            else:
                print("ℹ️  No detections found in image")
            
            # Create output filename with timestamp to avoid conflicts
            import datetime
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_filename = f"detected_{timestamp}_{file.filename}" if file.filename else f"detected_{timestamp}.jpg"
            output_path = UPLOAD_DIR / safe_filename
            
            # Ensure output directory exists
            output_path.parent.mkdir(exist_ok=True)
            
            success = cv2.imwrite(str(output_path), annotated_image)
            if not success:
                print(f"❌ Failed to save output image: {output_path}")
                raise HTTPException(status_code=500, detail="Failed to save processed image")
            
            print(f"💾 Saved result image: {output_path}")
            
            os.unlink(temp_file.name)
            
            return {
                "detections": detections,
                "total_persons": len(detections),
                "output_image": str(output_path),
                "success": True
            }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")

@app.post("/detect_video")
async def detect_video(file: UploadFile = File(...)) -> Dict[str, Any]:
    """
    Process video for person detection, tracking, and IN/OUT counting.
    """
    print(f"🎬 Received video upload: {file.filename}, Content-Type: {file.content_type}, Size: {file.size if hasattr(file, 'size') else 'unknown'}")
    
    # More flexible content type checking for videos
    allowed_types = ["video/", "application/octet-stream"]
    if file.content_type and not any(file.content_type.startswith(t) for t in allowed_types):
        raise HTTPException(status_code=400, detail=f"Invalid file type: {file.content_type}. Expected video file.")
    
    # Validate filename extension as backup
    if file.filename:
        allowed_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm', '.m4v'}
        file_ext = Path(file.filename).suffix.lower()
        if file_ext not in allowed_extensions:
            raise HTTPException(status_code=400, detail=f"Invalid file extension: {file_ext}. Allowed: {allowed_extensions}")
    
    try:
        # Read file content
        content = await file.read()
        print(f"📊 Read {len(content)} bytes from uploaded video")
        
        if len(content) == 0:
            raise HTTPException(status_code=400, detail="Empty video file uploaded")
        
        # Create temporary file with proper extension
        file_ext = Path(file.filename).suffix.lower() if file.filename else ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as temp_file:
            temp_file.write(content)
            temp_file.flush()
            
            print(f"💾 Saved temporary video file: {temp_file.name}")
            
            cap = cv2.VideoCapture(temp_file.name)
            if not cap.isOpened():
                print(f"❌ Failed to open video file: {temp_file.name}")
                raise HTTPException(status_code=400, detail="Could not open video file. Please ensure it's a valid video format.")
            
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            output_path = UPLOAD_DIR / f"processed_{file.filename}"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
            
            counter.set_counting_line(height // 2, width)
            tracker.reset()
            
            frame_count = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Use custom trained model and filter for Person class only
                results = model(frame)
                
                if len(results[0].boxes) > 0:
                    # Process detections with class filtering (only Person class)
                    detections = process_detections(results[0])
                    if frame_count % 30 == 0:  # Log every 30 frames to avoid spam
                        total_detections = len(results[0].boxes)
                        person_detections = len(detections)
                        print(f"Frame {frame_count}: {total_detections} total detections → {person_detections} person detections")
                    
                    tracked_objects = tracker.update(detections, frame)
                    counter.update_counts(tracked_objects)
                    
                    annotated_frame = draw_results(
                        frame, tracked_objects, counter.get_line_coords(),
                        counter.in_count, counter.out_count
                    )
                else:
                    tracked_objects = tracker.update([], frame)
                    counter.update_counts(tracked_objects)
                    annotated_frame = draw_results(
                        frame, [], counter.get_line_coords(),
                        counter.in_count, counter.out_count
                    )
                
                out.write(annotated_frame)
                frame_count += 1
            
            cap.release()
            out.release()
            os.unlink(temp_file.name)
            
            stats = {
                "total_frames": frame_count,
                "in_count": counter.in_count,
                "out_count": counter.out_count,
                "net_count": counter.in_count - counter.out_count,
                "output_video": str(output_path),
                "success": True
            }
            
            return stats
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")

@app.get("/download/{filename}")
async def download_file(filename: str):
    """
    Download processed files.
    """
    file_path = UPLOAD_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    
    return FileResponse(
        path=file_path,
        filename=filename,
        media_type='application/octet-stream'
    )

@app.delete("/cleanup")
async def cleanup_files():
    """
    Clean up processed files in runs directory.
    """
    try:
        shutil.rmtree(UPLOAD_DIR)
        UPLOAD_DIR.mkdir(exist_ok=True)
        return {"message": "Cleanup completed successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Cleanup error: {str(e)}")

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8080, reload=True)