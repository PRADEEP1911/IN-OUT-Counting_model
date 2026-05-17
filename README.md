# Person Detection and Counting System

A complete computer vision system for detecting and counting people using YOLOv8, built with FastAPI backend and Streamlit frontend. The system provides accurate person detection in images and real-time tracking with IN/OUT counting for video streams.

## 🚀 Features

- **Person Detection**: Detect persons in images with bounding boxes and confidence scores
- **Video Tracking**: Track persons across video frames with unique IDs
- **IN/OUT Counting**: Count people crossing a defined line with directional awareness
- **Web Interface**: User-friendly Streamlit frontend for easy interaction
- **REST API**: FastAPI backend with comprehensive endpoints
- **Robust Tracking**: Custom tracking algorithm with trail visualization
- **Multiple Formats**: Support for various image and video formats

## 🏗️ System Architecture

```
┌─────────────────┐    HTTP/REST API    ┌──────────────────┐
│  Streamlit UI   │ ◄─────────────────► │   FastAPI        │
│  (Frontend)     │                     │   (Backend)      │
└─────────────────┘                     └──────────────────┘
                                                 │
                                                 ▼
                                        ┌──────────────────┐
                                        │   YOLOv8 Model   │
                                        │   + Tracking     │
                                        │   + Counting     │
                                        └──────────────────┘
```

## 📁 Project Structure

```
project/
├── backend/
│   ├── main.py              # FastAPI server and endpoints
│   ├── tracker.py           # Person tracking implementation
│   ├── counter.py           # IN/OUT counting logic
│   ├── utils.py             # Utility functions
│   └── requirements.txt     # Backend dependencies
│
├── frontend/
│   ├── app.py               # Streamlit web interface
│   └── requirements.txt     # Frontend dependencies
│
├── runs/                    # Output directory for processed files
├── models/                  # Directory for YOLO model weights
└── README.md               # This file
```

## 🛠️ Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- At least 4GB RAM for video processing
- GPU recommended for faster processing (optional)
- Custom trained YOLOv8 model file (`best.pt`) for optimal person detection

### Backend Setup

1. **Navigate to backend directory:**
   ```bash
   cd backend
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Setup your custom model:**
   ```bash
   # Option 1: Use the setup script (recommended)
   python setup_model.py
   
   # Option 2: Manual setup
   # Copy your best.pt file to the models directory:
   # cp /path/to/your/best.pt models/best.pt
   ```
   
   **Note:** If `best.pt` is not found, the system will automatically fall back to the default YOLOv8 model.

### Frontend Setup

1. **Open new terminal and navigate to frontend directory:**
   ```bash
   cd frontend
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Usage

### Starting the System

1. **Start the FastAPI backend:**
   ```bash
   cd backend
   python main.py
   ```
   The backend will start at `http://localhost:8080`

2. **In another terminal, start the Streamlit frontend:**
   ```bash
   cd frontend
   streamlit run app.py
   ```
   The frontend will open at `http://localhost:8501`

### Using the Web Interface

#### Image Detection
1. Select "Image Detection" mode in the sidebar
2. Upload an image file (JPG, PNG, etc.)
3. Click "🔍 Detect Persons"
4. View results with bounding boxes and statistics

#### Video Processing
1. Select "Video Processing" mode in the sidebar
2. Upload a video file (MP4, AVI, MOV, etc.)
3. Click "▶️ Process Video"
4. Wait for processing (may take several minutes)
5. View processed video with tracking and counting results

### API Usage (Advanced)

You can also use the REST API directly:

#### Image Detection
```bash
curl -X POST "http://localhost:8080/detect_image" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@your_image.jpg"
```

#### Video Processing
```bash
curl -X POST "http://localhost:8080/detect_video" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@your_video.mp4"
```

## 📊 Understanding the Results

### Image Detection Output
- **Bounding Boxes**: Green rectangles around detected persons
- **Confidence Scores**: Detection confidence (0.0-1.0)
- **Person IDs**: Unique identifiers for each detection
- **Statistics**: Total count and average confidence

### Video Processing Output
- **Tracking Trails**: Colored lines showing person movement paths
- **Unique IDs**: Persistent identifiers across frames
- **Counting Line**: Yellow line for IN/OUT detection
- **Directional Arrows**: Green (IN) and Red (OUT) indicators
- **Real-time Counts**: Running totals displayed on video
- **Net Count**: Difference between IN and OUT counts

### Counting Logic
- **IN Count**: Persons crossing the line from top to bottom
- **OUT Count**: Persons crossing the line from bottom to top
- **Net Count**: IN - OUT (positive means more entries than exits)
- **Line Position**: Automatically set at video center, can be customized

## ⚙️ Configuration

### Tracking Parameters

Edit `backend/tracker.py` to customize tracking behavior:

```python
class PersonTracker:
    def __init__(self, 
                 max_disappeared: int = 30,    # Frames before object is removed
                 max_distance: float = 100):   # Maximum distance for matching
```

### Counting Parameters

Edit `backend/counter.py` to customize counting behavior:

```python
class LineCounter:
    def __init__(self):
        self.buffer_zone = 20  # Pixels buffer to avoid noise
```

### Model Selection

The system automatically uses your custom `best.pt` model if available. The model loading logic in `backend/main.py`:

```python
# Automatic model selection
model_path = "../models/best.pt"
if os.path.exists(model_path):
    model = YOLO(model_path)  # Your custom trained model
    print(f"Loaded custom person detection model: {model_path}")
else:
    model = YOLO("yolov8n.pt")  # Fallback to default
    print("Custom model not found. Using default YOLOv8n model.")
```

**Custom Model Benefits:**
- Trained specifically for your use case
- Better accuracy for your specific scenarios
- Optimized detection thresholds
- Domain-specific person detection

**Your Model Classes:**
- The system automatically filters for 'Person' class only
- Model classes: `['Earplug', 'Gloves', 'Goggles', 'Helmet', 'Mask', 'Person', 'Shoes', 'Vest']`
- Only 'Person' detections (class index 5) are used for counting
- All other PPE equipment is ignored for counting purposes

## 🎯 Performance Tips

### For Better Accuracy
- Use larger YOLO models (yolov8l.pt or yolov8x.pt)
- Ensure good lighting in videos
- Avoid crowded scenes for better tracking
- Use higher resolution videos

### For Better Speed
- Use smaller YOLO models (yolov8n.pt or yolov8s.pt)
- Resize videos to lower resolution
- Use GPU if available
- Process shorter video segments

### Memory Optimization
- Close unused applications
- Use smaller video files for testing
- Monitor RAM usage during processing

## 🐛 Troubleshooting

### Backend Issues

**Backend won't start:**
```bash
# Check if port 8000 is available
lsof -i :8000

# Kill process using port 8000
kill -9 $(lsof -t -i:8000)
```

**YOLO model download fails:**
```bash
# Manually download model
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt -P models/
```

**Out of memory errors:**
- Reduce video resolution
- Use smaller YOLO model
- Process shorter video segments
- Increase system RAM

### Frontend Issues

**Cannot connect to backend:**
- Ensure backend is running on port 8000
- Check firewall settings
- Verify BACKEND_URL in frontend/app.py

**Video processing too slow:**
- Use GPU acceleration if available
- Reduce video resolution or duration
- Use yolov8n.pt model for faster processing

**Upload failures:**
- Check file formats (supported: mp4, avi, mov, jpg, png)
- Verify file size limits
- Ensure stable network connection

## 🔧 Advanced Usage

### Custom Counting Lines

Modify line position in `backend/counter.py`:

```python
def set_counting_line(self, y_position: int, frame_width: int, margin: int = 50):
    self.counting_line_y = y_position  # Custom Y position
    # Set to 1/3 from top: y_position = frame_height // 3
    # Set to 2/3 from top: y_position = 2 * frame_height // 3
```

### Adding New Detection Classes

To detect other objects besides persons, modify `backend/main.py`:

```python
# Current: classes=[0] (person only)
results = model(image, classes=[0, 1, 2])  # person, bicycle, car
```

### Batch Processing

For processing multiple files:

```bash
# Create batch processing script
for file in *.mp4; do
    curl -X POST "http://localhost:8080/detect_video" \
         -F "file=@$file" \
         -o "${file%.mp4}_results.json"
done
```

## 📈 API Reference

### Endpoints

| Endpoint | Method | Description | Parameters |
|----------|--------|-------------|------------|
| `/` | GET | Health check | None |
| `/detect_image` | POST | Process image | file: image file |
| `/detect_video` | POST | Process video | file: video file |
| `/download/{filename}` | GET | Download result | filename: string |
| `/cleanup` | DELETE | Clean temp files | None |

### Response Formats

**Image Detection Response:**
```json
{
  "detections": [
    {
      "bbox": [x1, y1, x2, y2],
      "confidence": 0.95,
      "class": "person"
    }
  ],
  "total_persons": 3,
  "output_image": "path/to/result.jpg",
  "success": true
}
```

**Video Processing Response:**
```json
{
  "total_frames": 1200,
  "in_count": 15,
  "out_count": 12,
  "net_count": 3,
  "output_video": "path/to/result.mp4",
  "success": true
}
```

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/new-feature`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/new-feature`)
5. Create Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Ultralytics YOLOv8** - Object detection model
- **FastAPI** - High-performance web framework
- **Streamlit** - Rapid web app development
- **OpenCV** - Computer vision operations
- **PyTorch** - Deep learning framework

## 📞 Support

For issues and questions:
1. Check the troubleshooting section
2. Create an issue on GitHub
3. Review the API documentation
4. Check system requirements

---

**Built with ❤️ for computer vision applications**