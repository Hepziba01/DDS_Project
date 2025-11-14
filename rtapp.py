import streamlit as st
import numpy as np
import cv2
import os
import requests
from ultralytics import RTDETR

# Path for RT-DETR
MODEL_PATH = 'models/re_detr_auto.pt'
CLASS_NAMES = {0: 'eyes_opened', 1: 'eyes_closed'}

# ---------------------------------------------------------
# Load RT-DETR (Cached)
# ---------------------------------------------------------
@st.cache_resource
def load_rtdetr():
    if not os.path.exists(MODEL_PATH):
        st.error(f"RT-DETR model not found at {MODEL_PATH}")
        return None

    try:
        model = RTDETR(MODEL_PATH)
        st.success("RT-DETR loaded successfully.")
        return model
    except Exception as e:
        st.error(f"Failed to load RT-DETR: {e}")
        return None

# ---------------------------------------------------------
# RT-DETR Inference
# ---------------------------------------------------------
def run_rtdetr_inference(frame, model):
    processed_frame = frame.copy()
    threshold = 0.25 

    status = "Alert"
    detected_objects = model(frame, verbose=False)[0].boxes

    eyes_closed = 0

    for box in detected_objects:
        if box.conf > threshold:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            label = CLASS_NAMES.get(cls, "Unknown")
            conf = float(box.conf[0])

            color = (0, 0, 255) if label == 'eyes_closed' else (0, 255, 0)
            cv2.rectangle(processed_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(processed_frame, f"{label} ({conf:.2f})",
                        (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            if label == "eyes_closed":
                eyes_closed += 1

    if eyes_closed > 0:
        status = "Drowsy"

    cv2.putText(processed_frame, f"Status: {status}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255) if status == "Drowsy" else (0, 255, 0), 2)

    return processed_frame, status

# ---------------------------------------------------------
# Streamlit App
# ---------------------------------------------------------
def main():
    st.set_page_config(page_title="RT-DETR Driver Fatigue Detector", layout="wide")
    st.title("Driver Fatigue Detection using RT-DETR")

    # Webhook input
    webhook_url = st.sidebar.text_input("N8N Webhook URL (optional):")

    # Load model
    model = load_rtdetr()

    st.write("Capture image below:")
    img_buffer = st.camera_input("Camera Capture")

    if img_buffer is not None and model:
        frame = cv2.imdecode(np.frombuffer(img_buffer.getvalue(), np.uint8), cv2.IMREAD_COLOR)

        with st.spinner("Running RT-DETR inference..."):
            processed_frame, status = run_rtdetr_inference(frame, model)

        st.image(processed_frame, channels="BGR", caption="Processed Image")

        if status == "Drowsy":
            st.error("⚠️ Drowsiness Detected!")

            if webhook_url:
                try:
                    payload = {"alert": "DROWSY", "model": "RT-DETR"}
                    requests.post(webhook_url, json=payload, timeout=2)
                    st.sidebar.success("Webhook sent.")
                except Exception as e:
                    st.sidebar.error(f"Webhook failed: {e}")
        else:
            st.success("Driver is Alert ✅")

if __name__ == "__main__":
    main()
