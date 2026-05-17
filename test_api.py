#!/usr/bin/env python3
"""
Test script for debugging API connectivity and file upload issues.
"""

import requests
import time
from pathlib import Path

BACKEND_URL = "http://localhost:8080"

def test_backend_connection():
    """Test basic backend connectivity."""
    print("🔌 Testing backend connection...")
    try:
        response = requests.get(f"{BACKEND_URL}/", timeout=5)
        if response.status_code == 200:
            print("✅ Backend is running and accessible")
            print(f"   Response: {response.json()}")
            return True
        else:
            print(f"❌ Backend responded with status {response.status_code}")
            return False
    except requests.ConnectionError:
        print("❌ Cannot connect to backend. Is it running on port 8080?")
        return False
    except requests.Timeout:
        print("❌ Connection timeout. Backend might be overloaded.")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def test_image_upload():
    """Test image upload with a simple test image."""
    print("\n📸 Testing image upload...")
    
    # Create a simple test image
    try:
        import cv2
        import numpy as np
        
        # Create a simple test image (blue background with white rectangle)
        test_image = np.zeros((400, 600, 3), dtype=np.uint8)
        test_image[:] = (255, 100, 100)  # Blue background
        cv2.rectangle(test_image, (200, 100), (400, 300), (255, 255, 255), -1)  # White rectangle
        
        # Save test image
        test_image_path = "test_image.jpg"
        cv2.imwrite(test_image_path, test_image)
        print(f"📁 Created test image: {test_image_path}")
        
        # Upload test image
        with open(test_image_path, 'rb') as f:
            files = {"file": ("test_image.jpg", f.read(), "image/jpeg")}
        
        print("📤 Uploading test image...")
        response = requests.post(f"{BACKEND_URL}/detect_image", files=files, timeout=30)
        
        print(f"📥 Response status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Image upload successful!")
            print(f"   Detections found: {result.get('total_persons', 0)}")
            print(f"   Success flag: {result.get('success', False)}")
            if result.get('detections'):
                print(f"   First detection: {result['detections'][0]}")
        else:
            print(f"❌ Image upload failed: {response.text}")
            try:
                error_detail = response.json()
                print(f"   Error details: {error_detail}")
            except:
                pass
        
        # Cleanup
        Path(test_image_path).unlink(missing_ok=True)
        
    except ImportError:
        print("❌ OpenCV not available for creating test image")
        return False
    except Exception as e:
        print(f"❌ Error during image upload test: {e}")
        return False

def test_file_size_limits():
    """Test various file size scenarios."""
    print("\n📏 Testing file size handling...")
    
    try:
        # Test empty file
        files = {"file": ("empty.jpg", b"", "image/jpeg")}
        response = requests.post(f"{BACKEND_URL}/detect_image", files=files, timeout=10)
        print(f"Empty file test: Status {response.status_code}")
        
        # Test very small file
        files = {"file": ("small.jpg", b"small content", "image/jpeg")}
        response = requests.post(f"{BACKEND_URL}/detect_image", files=files, timeout=10)
        print(f"Small invalid file test: Status {response.status_code}")
        
    except Exception as e:
        print(f"❌ File size test error: {e}")

def main():
    """Run all tests."""
    print("🧪 API Testing Script")
    print("=" * 50)
    
    # Test 1: Backend connection
    if not test_backend_connection():
        print("\n💡 To start the backend:")
        print("   cd backend")
        print("   python main.py")
        return
    
    # Test 2: Image upload
    test_image_upload()
    
    # Test 3: File size limits
    test_file_size_limits()
    
    print("\n✅ Testing completed!")
    print("\n💡 If issues persist:")
    print("   1. Check backend console for detailed error logs")
    print("   2. Verify your custom model (best.pt) is properly placed")
    print("   3. Ensure all dependencies are installed")
    print("   4. Try with different image formats (PNG, JPG)")

if __name__ == "__main__":
    main()