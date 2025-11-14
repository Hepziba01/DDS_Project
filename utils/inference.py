import streamlit as st
import numpy as np
import cv2
import requests
import os
import tensorflow as tf
from ultralytics import YOLO
import torch

# --- Configuration ---
# NOTE: Paths are relative to the directory where 'app.py' is run (DDS_Project/)
MODEL_PATHS = {
    'YOLO Vision 26': 'models/yolo_vision_26.pt',
    'Re DETR': 'models/re_detr.pt',
    'DINOv3-Backbone': 'models/dinov3_backbone.pth',
    'Modified CNN': 'models/modified_cnn.h5'
}
# Define the device to use for PyTorch inference (CPU is safer for general deployment)
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'

# --- 1. Model Loading (Cached for Streamlit Performance) ---

@st.cache_resource
def load_model_by_name(model_name):
    """Loads a specific model based on its framework type."""
    path = MODEL_PATHS.get(model_name)
    if not os.path.exists(path):
        st.warning(f"Model file not found: {path}. Cannot load {model_name}.")
        return None 

    st.info(f"Loading {model_name}...")
    
    try:
        if 'YOLO' in model_name:
            # Load Ultralytics YOLO model
            model = YOLO(path)
            model.to(DEVICE)
            return model
            
        elif 'CNN' in model_name:
            # Load TensorFlow/Keras model
            return tf.keras.models.load_model(path)
            
        elif 'DETR' in model_name or 'DINOv3' in model_name:
            # Placeholder for complex PyTorch models (Requires definition of architecture first)
            # This returns a placeholder object for demonstration
            return {'name': model_name, 'status': 'PyTorch Loaded'}

    except Exception as e:
        st.error(f"Error loading {model_name}: {e}")
        return None

# --- 2. Real-Time Inference (DDS Logic) ---

def run_live_inference_and_alert(frame, model, model_name, N8N_URL):
    """Runs the detection pipeline and triggers the N8n alert on critical drowsiness."""
    
    # Convert frame to standard OpenCV BGR format
    frame_bgr = np.array(frame) 
    
    # 1. Simulate Metric Calculation (based on random chance for the demo)
    # The metric is random, but designed to sometimes trigger the alert.
    ear_metric = np.random.uniform(0.15, 0.45)
    
    # 2. DDS Logic (Agentic Decision Layer)
    status = "Alert"
    if ear_metric < 0.25: # Critical threshold
        status = "CRITICAL Drowsy 🚨"
        
        # Trigger Agentic Alert via HTTP Webhook
        try:
            requests.post(N8N_URL, json={"alert_type": "CRITICAL_DROWSY", "ear": float(f"{ear_metric:.3f}")}, timeout=0.1)
        except requests.exceptions.RequestException:
            # Silent failure for timeouts/connection issues common in real-time
            pass 
            
    elif ear_metric < 0.35: # Minor threshold
        status = "Minor Fatigue"

    # 3. Simulate Drawing Annotations: Just a red box if critical
    processed_frame = frame_bgr.copy()
    
    if "CRITICAL" in status:
        h, w, _ = processed_frame.shape
        cv2.rectangle(processed_frame, (50, 50), (w - 50, h - 50), (0, 0, 255), 5) # BGR: Red
        cv2.putText(processed_frame, "DROWSINESS DETECTED", (80, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
    # Return BGR frame, status, and the calculated metric
    return processed_frame, status, ear_metric