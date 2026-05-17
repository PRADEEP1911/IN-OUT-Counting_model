import streamlit as st
import requests
import numpy as np
from PIL import Image
import io
import tempfile
import os
from pathlib import Path

# Configure Streamlit page
st.set_page_config(
    page_title="Person Detection & Counting",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# FastAPI backend URL
BACKEND_URL = "http://localhost:8080"

def check_backend_connection():
    """Check if FastAPI backend is running."""
    try:
        response = requests.get(f"{BACKEND_URL}/", timeout=5)
        return response.status_code == 200
    except requests.RequestException:
        return False

def upload_and_detect_image(uploaded_file):
    """Upload image to backend and get detection results."""
    try:
        # Get file content
        file_content = uploaded_file.getvalue()
        file_name = uploaded_file.name
        file_type = uploaded_file.type
        
        print(f"📤 Uploading image: {file_name}, type: {file_type}, size: {len(file_content)} bytes")
        
        # Prepare files for multipart upload
        files = {"file": (file_name, file_content, file_type)}
        
        with st.spinner("Detecting persons in image..."):
            response = requests.post(
                f"{BACKEND_URL}/detect_image", 
                files=files, 
                timeout=60,  # Increased timeout
                headers={"Accept": "application/json"}
            )
        
        print(f"📥 Response status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Detection successful: {result.get('total_persons', 0)} persons found")
            return result
        else:
            error_msg = f"Detection failed (Status {response.status_code})"
            try:
                error_detail = response.json()
                if "detail" in error_detail:
                    error_msg += f": {error_detail['detail']}"
            except:
                error_msg += f": {response.text}"
            
            st.error(error_msg)
            print(f"❌ {error_msg}")
            return None
            
    except requests.Timeout:
        st.error("Request timed out. The image might be too large or the server is busy.")
        return None
    except requests.ConnectionError:
        st.error("Could not connect to the backend server. Please ensure it's running.")
        return None
    except requests.RequestException as e:
        st.error(f"Upload error: {str(e)}")
        print(f"❌ Request exception: {e}")
        return None
    except Exception as e:
        st.error(f"Unexpected error: {str(e)}")
        print(f"❌ Unexpected error: {e}")
        return None

def upload_and_process_video(uploaded_file):
    """Upload video to backend and get processing results."""
    try:
        
        # Get file content
        file_content = uploaded_file.getvalue()
        file_name = uploaded_file.name
        file_type = uploaded_file.type
        
        print(f"📤 Uploading video: {file_name}, type: {file_type}, size: {len(file_content)} bytes")
        
        # Prepare files for multipart upload
        files = {"file": (file_name, file_content, file_type)}
        
        with st.spinner("Processing video... This may take several minutes."):
            progress_bar = st.progress(0)
            status_text = st.empty()
            status_text.text("Uploading video to server...")
            
            # Start the request with increased timeout for video processing
            progress_bar.progress(25)
            response = requests.post(
                f"{BACKEND_URL}/detect_video", 
                files=files, 
                timeout=600,  # 10 minutes for video processing
                headers={"Accept": "application/json"}
            )
            progress_bar.progress(100)
            status_text.text("Processing completed!")
        
        print(f"📥 Response status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Video processing successful: IN={result.get('in_count', 0)}, OUT={result.get('out_count', 0)}")
            return result
        else:
            error_msg = f"Video processing failed (Status {response.status_code})"
            try:
                error_detail = response.json()
                if "detail" in error_detail:
                    error_msg += f": {error_detail['detail']}"
            except:
                error_msg += f": {response.text}"
            
            st.error(error_msg)
            print(f"❌ {error_msg}")
            return None
            
    except requests.Timeout:
        st.error("Video processing timed out. The video might be too long or complex.")
        return None
    except requests.ConnectionError:
        st.error("Could not connect to the backend server. Please ensure it's running.")
        return None
    except requests.RequestException as e:
        st.error(f"Upload error: {str(e)}")
        print(f"❌ Request exception: {e}")
        return None
    except Exception as e:
        st.error(f"Unexpected error: {str(e)}")
        print(f"❌ Unexpected error: {e}")
        return None

def display_image_results(result_data, original_image):
    """Display image detection results."""
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Original Image")
        st.image(original_image, use_column_width=True)
    
    with col2:
        st.subheader("Detection Results")
        
        # Display processed image if available
        if "output_image" in result_data:
            try:
                # Try to get processed image from backend
                download_response = requests.get(
                    f"{BACKEND_URL}/download/{Path(result_data['output_image']).name}",
                    timeout=10
                )
                if download_response.status_code == 200:
                    processed_image = Image.open(io.BytesIO(download_response.content))
                    st.image(processed_image, use_column_width=True)
                    
                    # Add download button for processed image
                    st.download_button(
                        label="📥 Download Processed Image",
                        data=download_response.content,
                        file_name=f"detected_{Path(result_data['output_image']).name}",
                        mime="image/jpeg",
                        use_container_width=True
                    )
                else:
                    st.warning("Processed image not available")
                    st.image(original_image, use_column_width=True)
            except Exception as e:
                st.warning(f"Could not load processed image: {str(e)}")
                st.image(original_image, use_column_width=True)
    
    # Display detection statistics
    st.subheader("Detection Statistics")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Persons Detected", result_data.get("total_persons", 0))
    
    with col2:
        st.metric("Average Confidence",
                 f"{np.mean([det['confidence'] for det in result_data.get('detections', [])]) * 100:.1f}%"
                 if result_data.get('detections') else "N/A")
    
    with col3:
        st.metric("Detection Success", "✅" if result_data.get("success", False) else "❌")
    
    # Display detection details
    # if result_data.get("detections"):
    #     st.subheader("Detection Details")
    #     detection_df = []
    #     for i, detection in enumerate(result_data["detections"]):
    #         detection_df.append({
    #             "Person #": i + 1,
    #             "Confidence": f"{detection['confidence']:.3f}",
    #             "Bounding Box": f"({detection['bbox'][0]}, {detection['bbox'][1]}) to ({detection['bbox'][2]}, {detection['bbox'][3]})",
    #             "Width": detection['bbox'][2] - detection['bbox'][0],
    #             "Height": detection['bbox'][3] - detection['bbox'][1]
    #         })
        
    #     st.dataframe(detection_df, use_container_width=True)
        
    #     # Add download button for detection data as JSON
    #     import json
    #     detection_json = json.dumps(result_data, indent=2)
    #     st.download_button(
    #         label="📄 Download Detection Data (JSON)",
    #         data=detection_json,
    #         file_name="detection_results.json",
    #         mime="application/json",
    #         help="Download detailed detection results in JSON format"
    #     )

def display_video_results(result_data):
    """Display video processing results."""
    st.subheader("Video Processing Results")
    
    # Display statistics
    col1, col2, col3= st.columns(3)
    
    with col1:
        st.metric("IN Count", result_data.get("in_count", 0), 
                 delta=None, delta_color="normal")
    
    with col2:
        st.metric("OUT Count", result_data.get("out_count", 0),
                 delta=None, delta_color="normal")
    
    with col3:
        net_count = result_data.get("net_count", 0)
        delta_color = "normal" if net_count == 0 else ("off" if net_count < 0 else "normal")
        st.metric("Net Count", net_count, delta_color=delta_color)
    
    # with col4:
    #     st.metric("Total Frames", result_data.get("total_frames", 0))
    
    # Display processed video if available
    if "output_video" in result_data:
        # st.subheader("Processed Video")
        
        try:
            # Download processed video
            video_name = Path(result_data["output_video"]).name
            download_response = requests.get(
                f"{BACKEND_URL}/download/{video_name}",
                timeout=30
            )
            
            if download_response.status_code == 200:
                # Display video and download options
                col1, col2 = st.columns([3, 1])
                
                with col2:
                    # Save video temporarily and display
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
                        tmp_file.write(download_response.content)
                        tmp_file.flush()
                        
                        # Display video
                        # st.video(tmp_file.name)
                        
                        # Cleanup
                        os.unlink(tmp_file.name)
                
                with col1:
                    # Add download button for processed video
                    video_size_mb = len(download_response.content) / (1024 * 1024)
                    st.download_button(
                        label=f"📥 Download Video\n({video_size_mb:.1f} MB)",
                        data=download_response.content,
                        file_name=f"{video_name}",
                        mime="video/mp4",
                        use_container_width=True,
                        help="Download the processed video with person tracking and counting"
                    )
                    
                    # Additional download info
                    st.info(f"📊 **Video Stats:**\n- Size: {video_size_mb:.1f} MB\n- Format: MP4\n- Contains: Tracking + Counts")
                    
            else:
                st.error("Could not download processed video")
                
        except Exception as e:
            st.error(f"Error displaying video: {str(e)}")
    
    # Add download button for video processing data as JSON
    # st.subheader("📊 Processing Data")
    # col1, col2 = st.columns(2)
    
    # with col1:
    #     # Summary statistics
    #     st.write("**Processing Summary:**")
    #     summary_data = {
    #         "in_count": result_data.get("in_count", 0),
    #         "out_count": result_data.get("out_count", 0),
    #         "net_count": result_data.get("net_count", 0),
    #         "total_frames": result_data.get("total_frames", 0)
    #     }
    #     st.json(summary_data)
    
    # with col2:
    #     # Download JSON data
    #     import json
    #     processing_json = json.dumps(result_data, indent=2)
    #     st.download_button(
    #         label="📄 Download Processing Data (JSON)",
    #         data=processing_json,
    #         file_name="video_processing_results.json",
    #         mime="application/json",
    #         help="Download detailed video processing results in JSON format",
    #         use_container_width=True
    #     )
    
    # Progress summary
    # if result_data.get("success", False):
    #     st.success("Video processing completed successfully!")
        
    #     # Additional insights
    #     if result_data.get("total_frames", 0) > 0:
    #         fps_estimate = result_data["total_frames"] / max(1, result_data.get("duration", 1))
    #         st.info(f"📹 Video processed at approximately {fps_estimate:.1f} FPS")
        
    #     if result_data.get("in_count", 0) > 0 or result_data.get("out_count", 0) > 0:
    #         st.info("🚶 Movement detected across counting line")
    # else:
    #     st.error("Video processing encountered issues")

def cleanup_backend_files():
    """Clean up processed files on backend."""
    try:
        response = requests.delete(f"{BACKEND_URL}/cleanup", timeout=10)
        if response.status_code == 200:
            st.success("Backend files cleaned up successfully")
        else:
            st.warning("Could not clean up backend files")
    except requests.RequestException as e:
        st.warning(f"Cleanup request failed: {str(e)}")

def main():
    """Main Streamlit application."""
    
    # Header
    st.title("👥 Person Detection & Counting System")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("🎛️ Settings")
        
        # Backend status
        st.subheader("Backend Status")
        if check_backend_connection():
            st.success("✅ Connected to FastAPI backend")
        else:
            st.error("❌ Cannot connect to FastAPI backend")
            st.warning("Please make sure the backend is running at http://localhost:8000")
            st.code("cd backend && python main.py")
            return
        
        st.markdown("---")
        
        # Mode selection
        mode = st.radio(
            "Select Mode:",
            ["Image Detection", "Video Processing"],
            index=0
        )
        
        # st.markdown("---")
        
        # # Additional options
        # st.subheader("Options")
        
        # if st.button("🧹 Clean Up Backend Files", help="Remove processed files from backend"):
        #     cleanup_backend_files()
        
        # # Instructions
        # st.markdown("---")
        # st.subheader("📋 Instructions")
        
        # if mode == "Image Detection":
        #     st.markdown("""
        #     **Image Detection Mode:**
        #     1. Upload an image file (JPG, PNG, etc.)
        #     2. The system will detect all persons
        #     3. View results with bounding boxes
        #     4. Download processed image and detection data
        #     5. Check detection statistics
        #     """)
        # else:
        #     st.markdown("""
        #     **Video Processing Mode:**
        #     1. Upload a video file (MP4, AVI, etc.)
        #     2. The system will track persons and count IN/OUT crossings
        #     3. View processed video with tracking visualization
        #     4. Download processed video and counting data
        #     5. Check counting statistics
            
        #     ⚠️ **Note:** Video processing may take several minutes depending on video length and resolution.
        #     """)
        
        # # Download options info
        # st.markdown("---")
        # st.subheader("💾 Download Options")
        # st.markdown("""
        # **Available Downloads:**
        # - 🖼️ **Processed Images/Videos** - With bounding boxes and annotations
        # - 📄 **JSON Data** - Detection coordinates, confidence scores, and statistics
        # - 📊 **Processing Results** - Complete analysis data for further use
        # """)
        
        # # File size guidance
        # st.info("""
        # 💡 **File Size Tips:**
        # - Images: Usually 1-5 MB
        # - Videos: 10-500+ MB depending on length
        # - JSON files: < 1 MB
        # """)
        
        # # Technical info
        # with st.expander("🔧 Technical Details"):
        #     st.markdown("""
        #     **Processing Details:**
        #     - Model: Custom YOLOv8 (PPE Safety Dataset)
        #     - Classes: Person detection only (ignores helmets, vests, etc.)
        #     - Tracking: Centroid-based with unique IDs
        #     - Counting: Line-crossing detection (IN/OUT)
        #     - Output: MP4 videos, JPEG images, JSON data
        #     """)
    
    # Main content area
    if mode == "Image Detection":
        st.header("🖼️ Image Detection")
        
        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=['jpg', 'jpeg', 'png', 'bmp', 'tiff'],
            help="Upload an image to detect persons"
        )
        
        if uploaded_file is not None:
            # Display upload info  
            st.info(f"📁 **{uploaded_file.name}** ({uploaded_file.size / (1024*1024):.2f} MB)")
            
            # Process image
            if st.button("🔍 Detect Persons", type="primary"):
                # Show original image
                original_image = Image.open(uploaded_file)
                
                # Get detection results
                results = upload_and_detect_image(uploaded_file)
                
                if results:
                    display_image_results(results, original_image)
                else:
                    st.error("Detection failed. Please try again.")
    
    else:  # Video Processing
        st.header("🎬 Video Processing")
        
        uploaded_file = st.file_uploader(
            "Choose a video file",
            type=['mp4', 'avi', 'mov', 'mkv', 'wmv'],
            help="Upload a video to track persons and count crossings"
        )
        
        if uploaded_file is not None:
            # Display upload info  
            st.info(f"📁 **{uploaded_file.name}** ({uploaded_file.size / (1024*1024):.2f} MB)")
            
            # Display uploaded video
            try:
                st.video(uploaded_file)  # Pass the uploaded file object directly
            except Exception as e:
                st.warning(f"Could not preview video: {str(e)}")
                st.info("Video uploaded successfully. Click 'Process Video' to continue.")
            
            # Warning for large files
            if uploaded_file.size > 100 * 1024 * 1024:  # 100MB
                st.warning("⚠️ Large video file detected. Processing may take a long time.")
            
            # Process video
            if st.button("▶️ Process Video", type="primary"):
                results = upload_and_process_video(uploaded_file)
                
                if results:
                    display_video_results(results)
                else:
                    st.error("Video processing failed. Please try again.")
    
    # Footer
    st.markdown("---")
    # st.markdown("""
    # <div style='text-align: center; color: gray;'>
    #     <p>Person Detection & Counting System | Built with YOLOv8, FastAPI & Streamlit</p>
    # </div>
    # """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()