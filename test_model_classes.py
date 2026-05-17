#!/usr/bin/env python3
"""
Test script to verify model class filtering is working correctly.
"""

import os
import sys
sys.path.append('backend')

def test_model_loading():
    """Test if the model loads correctly and shows class information."""
    print("🔬 Testing model class filtering...")
    
    try:
        from ultralytics import YOLO
        
        # Try to load the custom model
        model_path = "models/best.pt"
        if os.path.exists(model_path):
            print(f"✅ Found custom model: {model_path}")
            model = YOLO(model_path)
            
            # Get model information
            if hasattr(model.model, 'names'):
                class_names = model.model.names
                print(f"📋 Model classes: {class_names}")
                
                # Find person class
                person_class_id = None
                for class_id, class_name in class_names.items():
                    if class_name.lower() == 'person':
                        person_class_id = class_id
                        break
                
                if person_class_id is not None:
                    print(f"✅ Person class found at index: {person_class_id}")
                else:
                    print("❌ Person class not found in model!")
                    print("Available classes:")
                    for class_id, class_name in class_names.items():
                        print(f"  {class_id}: {class_name}")
            else:
                print("⚠️  Cannot access model class names")
                
        else:
            print(f"❌ Model file not found: {model_path}")
            print("Please run: python setup_model.py")
            
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Please install requirements: pip install -r backend/requirements.txt")
    except Exception as e:
        print(f"❌ Error: {e}")

def test_detection_filtering():
    """Test the detection filtering function."""
    print("\n🧪 Testing detection filtering...")
    
    try:
        # Import the utilities
        from backend.utils import process_detections
        from backend.tracker import Detection
        
        # Create a mock YOLO result object
        class MockBox:
            def __init__(self, boxes, scores, classes):
                self.xyxy = MockTensor(boxes)
                self.conf = MockTensor(scores) 
                self.cls = MockTensor(classes)
        
        class MockTensor:
            def __init__(self, data):
                self.data = data
            def cpu(self):
                return self
            def numpy(self):
                import numpy as np
                return np.array(self.data)
        
        class MockResult:
            def __init__(self, boxes, scores, classes):
                self.boxes = MockBox(boxes, scores, classes)
        
        # Test data with mixed classes
        boxes = [[100, 100, 200, 200], [300, 300, 400, 400], [500, 500, 600, 600]]
        scores = [0.9, 0.8, 0.7]
        classes = [3, 5, 7]  # Helmet, Person, Vest
        
        mock_result = MockResult(boxes, scores, classes)
        
        # Test filtering
        detections = process_detections(mock_result)
        
        print(f"📊 Input: 3 detections (Helmet, Person, Vest)")
        print(f"📊 Output: {len(detections)} detections")
        
        if len(detections) == 1:
            print("✅ Filtering works correctly - only Person detected")
            detection = detections[0]
            print(f"   Person bbox: {detection.bbox}")
            print(f"   Person confidence: {detection.confidence}")
        else:
            print("❌ Filtering not working correctly")
            for i, det in enumerate(detections):
                print(f"   Detection {i+1}: {det.bbox}, conf={det.confidence}")
                
    except Exception as e:
        print(f"❌ Error testing filtering: {e}")
        import traceback
        traceback.print_exc()

def main():
    """Run all tests."""
    print("🧪 Model Class Testing")
    print("=" * 50)
    
    test_model_loading()
    test_detection_filtering()
    
    print("\n💡 Summary:")
    print("- The system should only process 'Person' class (index 5)")
    print("- All other classes (Earplug, Gloves, etc.) should be ignored")
    print("- Check backend console logs for detailed filtering information")

if __name__ == "__main__":
    main()