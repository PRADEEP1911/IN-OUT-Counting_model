#!/usr/bin/env python3
"""
Script to help setup the custom person detection model.
"""

import shutil
from pathlib import Path

def setup_custom_model():
    """Setup custom person detection model."""
    
    # Define paths
    project_dir = Path(__file__).parent
    models_dir = project_dir / "models"
    best_pt_destination = models_dir / "best.pt"
    
    print("🔧 Setting up custom person detection model...")
    print(f"Project directory: {project_dir}")
    print(f"Models directory: {models_dir}")
    
    # Create models directory if it doesn't exist
    models_dir.mkdir(exist_ok=True)
    print(f"✅ Created models directory: {models_dir}")
    
    # Look for best.pt in common locations
    possible_locations = [
        project_dir / "best.pt",
        Path.cwd() / "best.pt",
        Path.home() / "Downloads" / "best.pt",
        Path("/home/softsuave/Documents/Yolo_Models/person_count_model/best.pt")
    ]
    
    source_file = None
    for location in possible_locations:
        if location.exists():
            source_file = location
            print(f"📍 Found best.pt at: {location}")
            break
    
    if source_file:
        # Copy the model to the models directory
        shutil.copy2(source_file, best_pt_destination)
        print(f"✅ Copied custom model to: {best_pt_destination}")
        
        # Verify the copy
        if best_pt_destination.exists():
            size_mb = best_pt_destination.stat().st_size / (1024 * 1024)
            print(f"✅ Model file size: {size_mb:.1f} MB")
            print("🎉 Custom person detection model is ready!")
        else:
            print("❌ Failed to copy model file")
            return False
    else:
        print("❌ best.pt not found in any of these locations:")
        for location in possible_locations:
            print(f"   - {location}")
        
        print("\n📝 To use your custom model:")
        print(f"   1. Copy your best.pt file to: {best_pt_destination}")
        print("   2. Or place it in the project root directory")
        print("   3. Then run the backend with: cd backend && python main.py")
        return False
    
    return True

if __name__ == "__main__":
    success = setup_custom_model()
    
    if success:
        print("\n🚀 Next steps:")
        print("   1. Start the backend: cd backend && python main.py")
        print("   2. Start the frontend: cd frontend && streamlit run app.py")
        print("   3. Your custom person detection model will be used automatically!")
    else:
        print("\n⚠️  The system will fall back to the default YOLOv8 model if best.pt is not found.")