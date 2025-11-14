# app.py
import streamlit as st
import numpy as np
import cv2
import os
import requests
import torch
import tensorflow as tf
from ultralytics import YOLO, RTDETR
from transformers import AutoModel, AutoImageProcessor
from torchvision import transforms
from PIL import Image
from huggingface_hub import login
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# --- Hugging Face Login (Needed for DINOv3 config/processor) ---
# Replace "YOUR_HF_TOKEN_HERE" with your actual token
# Consider using Streamlit secrets or environment variables for deployment
hf_token = "YOUR_HF_TOKEN_HERE" 

try:
    login(token=hf_token)
    print("✅ Hugging Face Login Successful.") # Logs to console
except Exception as e:
    # Don't exit, but warn the user DINOv3 might fail
    st.warning(f"Hugging Face login failed: {e}. DINOv3 may not load correctly.")
    print(f"❌ Hugging Face Login Failed: {e}") 
# --- End Login ---


# --- Configuration & Model Paths ---
MODEL_PATHS = {
    'YOLO': 'models/yolo_v26_2class.pt',      # Assumes 0: eyes_opened, 1: eyes_closed
    'RT-DETR': 'models/re_detr_auto.pt',    # Assumes 0: eyes_opened, 1: eyes_closed
    'DINOv3': 'models/dinov3_classifier.pth', # Assumes 0: alert, 1: drowsy
    'CNN': 'models/modified_cnn.h5'         # Assumes 0: alert, 1: drowsy (adjust if needed)
}

# Define class names for different model types (adjust if your labels differ)
DETECTION_CLASS_NAMES = {0: 'eyes_opened', 1: 'eyes_closed'}
CLASSIFICATION_CLASS_NAMES = {0: 'alert', 1: 'drowsy'} 
# You might need separate names if CNN classes differ from DINOv3

# --- DINOv3 Model Definition (Needed for loading state_dict) ---
# Make sure this matches the class used during DINOv3 training
class DINOv3Classifier(torch.nn.Module):
    def __init__(self, backbone, num_classes):
        super().__init__()
        self.backbone = backbone
        feature_dim = getattr(backbone.config, 'hidden_size', 768)
        self.classifier = torch.nn.Sequential(
            torch.nn.LayerNorm(feature_dim),
            torch.nn.Linear(feature_dim, num_classes)
        )
    def forward(self, pixel_values):
        outputs = self.backbone(pixel_values=pixel_values)
        pooled_features = outputs.last_hidden_state[:, 0]
        return self.classifier(pooled_features)

# --- Model Loading (Cached) ---
@st.cache_resource # Cache the loaded model object
def load_active_model(model_name):
    """Loads the specified model using its respective library."""
    path = MODEL_PATHS.get(model_name)
    model = None
    
    if not path or not os.path.exists(path):
        st.error(f"Model file not found for {model_name} at '{path}'. Please check the path.")
        return None

    try:
        if model_name == 'YOLO':
            model = YOLO(path)
            print(f"Loaded YOLO model from {path}")
        elif model_name == 'RT-DETR':
            model = RTDETR(path)
            print(f"Loaded RT-DETR model from {path}")
        elif model_name == 'DINOv3':
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            # Load backbone config first to build the model structure
            backbone = AutoModel.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m", trust_remote_code=True)
            model = DINOv3Classifier(backbone, num_classes=len(CLASSIFICATION_CLASS_NAMES))
            # Load the saved state dictionary
            model.load_state_dict(torch.load(path, map_location=device))
            model.to(device)
            model.eval() # Set to evaluation mode
            # Store device and processor for inference
            model.device = device 
            model.processor = AutoImageProcessor.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m")
            print(f"Loaded DINOv3 model from {path} onto {device}")
        elif model_name == 'CNN':
            # Check for GPU availability for TensorFlow
            gpus = tf.config.list_physical_devices('GPU')
            if gpus:
                print(f"TensorFlow GPU(s) detected: {gpus}")
            else:
                print("No TensorFlow GPU detected. Loading CNN on CPU.")
            model = tf.keras.models.load_model(path)
            print(f"Loaded Keras CNN model from {path}")
            # Optional: Print model summary to console when loaded
            # model.summary() 
        else:
            st.error(f"Unknown model type: {model_name}")
            return None
            
        st.success(f"{model_name} model loaded successfully!")
        return model

    except Exception as e:
        st.error(f"Error loading {model_name}: {e}")
        print(f"ERROR loading {model_name}: {e}")
        # import traceback
        # traceback.print_exc() # Uncomment for detailed stack trace in console
        return None

# --- Inference Function ---
def run_inference(frame, model, model_name):
    """Runs inference using the loaded model and returns results."""
    processed_frame = frame.copy()
    status = "Error"
    metric_value = 0.0
    threshold_value = 0.0 # Example
    metric_name = "N/A"
    
    try:
        # --- Detection Models (YOLO, RT-DETR) ---
        if model_name in ['YOLO', 'RT-DETR']:
            threshold_value = 0.25 # Confidence threshold for detection
            results = model(frame, verbose=False) # Run inference, suppress console output
            
            detected_objects = results[0].boxes # Access detected boxes
            num_eyes_closed = 0
            num_eyes_detected = 0

            for box in detected_objects:
                if box.conf > threshold_value: # Apply confidence threshold
                    x1, y1, x2, y2 = map(int, box.xyxy[0]) # Get coordinates
                    class_id = int(box.cls[0])
                    label = DETECTION_CLASS_NAMES.get(class_id, "Unknown")
                    confidence = float(box.conf[0])
                    
                    # Draw bounding box
                    color = (0, 0, 255) if label == 'eyes_closed' else (0, 255, 0) # Red if closed, Green if open
                    cv2.rectangle(processed_frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(processed_frame, f"{label} ({confidence:.2f})", (x1, y1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                    if label == 'eyes_closed':
                        num_eyes_closed += 1
                    num_eyes_detected += 1

            # Determine status based on detections
            if num_eyes_detected == 0:
                status = "No Eyes Detected"
            elif num_eyes_closed > 0: # Drowsy if at least one eye is closed
                status = "Drowsy"
            else: # Both eyes detected and open
                status = "Alert"
                
            # Simulate EAR or use confidence as a metric (replace later)
            metric_name = "Avg Confidence"
            if len(detected_objects.conf) > 0:
                 metric_value = detected_objects.conf.mean().item() # Average confidence
            else:
                 metric_value = 0.0

        # --- Classification Models (DINOv3, CNN) ---
        elif model_name == 'DINOv3':
            device = model.device
            processor = model.processor
            
            # Preprocess using Hugging Face processor (or manual transforms matching training)
            inputs = processor(images=Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), return_tensors="pt").to(device)
            
            with torch.no_grad():
                outputs = model(inputs['pixel_values'])
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted_class_idx = torch.max(probabilities, 1)

            predicted_class_name = CLASSIFICATION_CLASS_NAMES.get(predicted_class_idx.item(), "Unknown")
            metric_value = confidence.item()
            metric_name = "Confidence"
            threshold_value = 0.7 # Example confidence threshold

            # Determine status (assuming class 1 is 'drowsy')
            status = "Drowsy" if predicted_class_name == 'drowsy' and metric_value > threshold_value else "Alert"

        elif model_name == 'CNN':
            # Preprocess for Keras CNN (Resize and Normalize/Rescale)
            # IMPORTANT: Adjust this preprocessing to match exactly how the CNN was trained
            img_resized = cv2.resize(frame, (224, 224)) # Assuming 224x224 input
            img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
            img_array = tf.keras.preprocessing.image.img_to_array(img_rgb)
            # Rescale if model expects [0, 1] input range:
            img_array = img_array / 255.0 
            img_batch = np.expand_dims(img_array, axis=0) # Create a batch

            # Predict
            predictions = model.predict(img_batch, verbose=0)[0] # verbose=0 suppresses progress bar
            predicted_class_idx = np.argmax(predictions)
            confidence = predictions[predicted_class_idx]

            predicted_class_name = CLASSIFICATION_CLASS_NAMES.get(predicted_class_idx, "Unknown") # Adjust index if needed
            metric_value = confidence
            metric_name = "Confidence"
            threshold_value = 0.7 # Example confidence threshold
            
            # Determine status (assuming class 1 is 'drowsy')
            status = "Drowsy" if predicted_class_name == 'drowsy' and metric_value > threshold_value else "Alert"

    except Exception as e:
        st.error(f"Inference error with {model_name}: {e}")
        print(f"ERROR during inference with {model_name}: {e}")
        status = "Inference Error"
        # import traceback
        # traceback.print_exc() # Uncomment for detailed stack trace

    # Add status text overlay regardless of model type
    status_color = (0, 0, 255) if "Drowsy" in status else (0, 255, 0) # Red if drowsy, Green if alert
    cv2.putText(processed_frame, f"Status: {status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)
    if metric_name != "N/A":
        cv2.putText(processed_frame, f"{metric_name}: {metric_value:.3f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if threshold_value > 0:
         cv2.putText(processed_frame, f"(Thresh: {threshold_value})", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    return processed_frame, status, metric_value, threshold_value, metric_name

# --- Plotting Functions ---
# (Using placeholders - replace with actual plotting from evaluation results)
@st.cache_data # Cache the generated data
def get_simulated_metrics_data():
    """Returns simulated metrics DataFrame."""
    # Replace this with loading actual metrics from your evaluation runs
    data = {
        'model': ['YOLO', 'RT-DETR', 'DINOv3', 'CNN'],
        'accuracy': [0.96, 0.97, 0.98, 0.95], # Example values
        'precision': [0.95, 0.97, 0.98, 0.94],
        'recall': [0.97, 0.96, 0.98, 0.95],
        'f1_score': [0.96, 0.97, 0.98, 0.95],
        # Example CM data (adjust dimensions and values based on real evaluations)
        # For detectors (2 classes: open, closed)
        'cm_data': [
            np.array([[350, 15], [10, 380]]),  # YOLO CM (Open, Closed)
            np.array([[360, 10], [5, 390]]),   # DETR CM (Open, Closed)
        # For classifiers (2 classes: alert, drowsy)
            np.array([[400, 5], [8, 410]]),    # DINOv3 CM (Alert, Drowsy)
            np.array([[390, 12], [15, 405]])   # CNN CM (Alert, Drowsy)
        ]
    }
    return pd.DataFrame(data)

def generate_metrics_bar_chart(df):
    """Generates a bar chart comparing model metrics."""
    fig, ax = plt.subplots(figsize=(10, 6))
    df_melted = df.melt(id_vars='model', var_name='Metric', value_name='Score', 
                       value_vars=['accuracy', 'precision', 'recall', 'f1_score']) # Explicitly select metric columns
    sns.barplot(data=df_melted, x='model', y='Score', hue='Metric', ax=ax)
    ax.set_title('Model Performance Comparison')
    ax.set_ylabel('Score')
    ax.set_xlabel('Model')
    ax.tick_params(axis='x', rotation=15) # Less rotation
    ax.set_ylim(bottom=max(0.0, df_melted['Score'].min() - 0.05), top=1.01) # Dynamic Y limits
    ax.legend(title='Metric', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.close(fig) 
    return fig

def generate_confusion_matrix_plot(cm_array, model_name, class_labels):
    """Generates a heatmap plot for a confusion matrix."""
    fig, ax = plt.subplots(figsize=(4, 3)) # Adjusted size
    sns.heatmap(cm_array, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_labels, yticklabels=class_labels, ax=ax, cbar=False) 
    ax.set_title(f'{model_name} CM')
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    plt.tight_layout()
    plt.close(fig) 
    return fig

# --- Streamlit App UI ---

def main():
    st.set_page_config(page_title="Drowsiness Detector", layout="wide", initial_sidebar_state="expanded")

    # --- Sidebar ---
    st.sidebar.title("⚙️ Configuration")
    N8N_WEBHOOK_URL = st.sidebar.text_input("N8n Webhook URL (Optional):", "")
    st.sidebar.info("If provided, critical 'Drowsy' alerts will be sent to this URL.")
    st.sidebar.markdown("---")
    st.sidebar.header("Select Model")
    # Use radio buttons in sidebar for model selection
    st.session_state.selected_model = st.sidebar.radio(
        "Choose a model:",
        list(MODEL_PATHS.keys()),
        index=list(MODEL_PATHS.keys()).index(st.session_state.get('selected_model', list(MODEL_PATHS.keys())[0])) # Maintain selection
    )
    
    # Load the selected model immediately when selection changes
    active_model = load_active_model(st.session_state.selected_model)

    # --- Main Page ---
    st.title("👁️ Driver Drowsiness Detection System")

    tab_live, tab_metrics = st.tabs(["🔴 Live Demo", "📊 Performance Metrics"])

    # --- Live Demo Tab ---
    with tab_live:
        st.header(f"Real-Time Monitoring with: **{st.session_state.selected_model}**")
        
        col_cam, col_status = st.columns([2, 1])

        with col_cam:
            st.info("Allow camera access and click 'Capture image' below.")
            img_file_buffer = st.camera_input("Capture Driver Face", key="camera_capture", label_visibility="collapsed")

        with col_status:
            st.subheader("Analysis Results")
            status_placeholder = st.empty() # Placeholder for status metric
            metric_placeholder = st.empty() # Placeholder for metric value
            alert_placeholder = st.empty()  # Placeholder for alert message

        if img_file_buffer is not None:
            # Read image
            bytes_data = img_file_buffer.getvalue()
            cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)

            if active_model:
                with st.spinner(f"Running {st.session_state.selected_model} inference..."):
                    # Run actual inference
                    processed_frame, status, metric_value, threshold_value, metric_name = run_inference(cv2_img, active_model, st.session_state.selected_model)

                # Update placeholders in the status column
                status_placeholder.metric(label="Detected Status", value=status)
                metric_placeholder.text(f"{metric_name}: {metric_value:.3f} (Threshold: {threshold_value})")

                # Show alert message and potentially send webhook
                if "Drowsy" in status:
                    alert_placeholder.warning("🚨 Drowsiness Detected!")
                    # Send webhook if URL is provided and status is critical (adjust condition if needed)
                    if N8N_WEBHOOK_URL and status == "Drowsy": # Modify condition if you have different levels
                         try:
                             # Send essential info
                             payload = {"alert_type": "DROWSINESS_DETECTED", 
                                        "model_used": st.session_state.selected_model, 
                                        "metric_value": float(f"{metric_value:.3f}"),
                                        "status": status}
                             requests.post(N8N_WEBHOOK_URL, json=payload, timeout=2) # Added timeout
                             st.sidebar.success("Webhook alert sent!")
                         except requests.exceptions.RequestException as webhook_err:
                             st.sidebar.error(f"Webhook failed: {webhook_err}")
                             print(f"ERROR sending webhook: {webhook_err}")
                elif "Error" in status:
                     alert_placeholder.error("An error occurred during inference.")
                else:
                    alert_placeholder.success("✅ Driver Alert")

                # Display processed image
                with col_cam:
                    st.image(processed_frame, channels="BGR", caption="Processed Image", use_container_width=True)

            else:
                 with col_cam:
                     st.image(cv2_img, channels="BGR", caption="Original Image (Model Load Failed)", use_container_width=True)
                 alert_placeholder.error(f"Model '{st.session_state.selected_model}' failed to load. Cannot run inference.")
        
        else:
             status_placeholder.info("Waiting for camera capture...")


    # --- Metrics Tab ---
    with tab_metrics:
        st.header("📊 Model Performance Comparison")
        st.info("Metrics based on pre-calculated evaluation results (replace `get_simulated_metrics_data` with actual data loading).")
        
        metrics_df = get_simulated_metrics_data()

        # 1. Quantitative Table
        st.subheader("1. Quantitative Metrics")
        st.dataframe(metrics_df[['model', 'accuracy', 'precision', 'recall', 'f1_score']].set_index('model').style.highlight_max(axis=0, color='lightgreen'), 
                     use_container_width=True) # Use use_container_width

        # 2. Bar Chart
        st.subheader("2. Performance Visualization")
        try:
            bar_chart_fig = generate_metrics_bar_chart(metrics_df)
            st.pyplot(bar_chart_fig)
        except Exception as plot_err:
            st.error(f"Could not generate bar chart: {plot_err}")

        # 3. Confusion Matrices
        st.subheader("3. Confusion Matrices")
        cm_cols = st.columns(len(metrics_df))

        # Determine appropriate class labels based on model type
        # This assumes YOLO/DETR are for eyes, DINO/CNN are for alert/drowsy
        detector_labels = list(DETECTION_CLASS_NAMES.values()) # ['eyes_opened', 'eyes_closed']
        classifier_labels = list(CLASSIFICATION_CLASS_NAMES.values()) # ['alert', 'drowsy']

        for i, model_name in enumerate(metrics_df['model']):
             with cm_cols[i]:
                 st.markdown(f"**{model_name}**")
                 try:
                     cm_array = metrics_df.loc[metrics_df['model'] == model_name, 'cm_data'].iloc[0]
                     # Choose labels based on model type
                     if model_name in ['YOLO', 'RT-DETR']:
                          cm_labels = detector_labels
                          if cm_array.shape != (2, 2): # Add validation if CM shape is wrong
                              st.warning(f"Expected 2x2 CM for {model_name}, got {cm_array.shape}. Using default labels.")
                              cm_labels = [f"Class {j}" for j in range(cm_array.shape[0])]
                     elif model_name in ['DINOv3', 'CNN']:
                          cm_labels = classifier_labels
                          if cm_array.shape != (2, 2):
                              st.warning(f"Expected 2x2 CM for {model_name}, got {cm_array.shape}. Using default labels.")
                              cm_labels = [f"Class {j}" for j in range(cm_array.shape[0])]
                     else: # Fallback
                          cm_labels = [f"Class {j}" for j in range(cm_array.shape[0])]
                     
                     cm_fig = generate_confusion_matrix_plot(cm_array, model_name, cm_labels)
                     st.pyplot(cm_fig)
                 except IndexError:
                      st.error(f"Could not find CM data for {model_name}.")
                 except Exception as cm_err:
                      st.error(f"Plotting error for {model_name}: {cm_err}")

if __name__ == '__main__':
    main()