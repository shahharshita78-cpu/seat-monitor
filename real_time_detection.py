import streamlit as st
import cv2
from ultralytics import YOLO
import torch
import glob
import os
import time

# -------------------------
# Page config
# -------------------------
st.set_page_config(page_title="ESP32 Seat Detection", layout="wide")

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"
st.sidebar.success(f"Device: {device}")

# Load YOLO model
model_paths = glob.glob("runs/**/weights/best.pt", recursive=True)
if not model_paths:
    st.error("❌ No trained model found!")
    st.stop()
model_path = max(model_paths, key=os.path.getmtime)
model = YOLO(model_path)
model.to(device)
st.sidebar.info(f"Loaded model: {model_path}")

# ESP32 URL input
esp32_url = st.text_input("Enter ESP32-CAM stream URL:", "http://192.168.31.114/stream")

# Streaming control
if "streaming" not in st.session_state:
    st.session_state.streaming = False

def start_stream():
    st.session_state.streaming = True

def stop_stream():
    st.session_state.streaming = False

# Start/Stop buttons
col1, col2 = st.columns(2)
col1.button("▶️ Start Stream", key="start_btn", on_click=start_stream)
col2.button("🔴 Stop Stream", key="stop_btn", on_click=stop_stream)

stframe = st.empty()
status_text = st.empty()
count_text = st.empty()

# -------------------------
# Streaming loop
# -------------------------
if esp32_url and st.session_state.streaming:
    cap = cv2.VideoCapture(esp32_url)
    if not cap.isOpened():
        st.error("⚠️ Cannot connect to ESP32-CAM")
        st.session_state.streaming = False
    else:
        st.success("✅ Connected! Streaming...")

    while st.session_state.streaming:
        ret, frame = cap.read()
        if not ret:
            st.error("❌ Stream disconnected")
            st.session_state.streaming = False
            break

        # YOLO prediction
        results = model.predict(frame, conf=0.5, verbose=False, device=device)

        # Initialize counts
        vacant_count = 0
        occupied_count = 0

        # Draw boxes for all detections
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls)
                conf = float(box.conf)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                label = model.names[cls_id]
                
                # Count
                if label == "vacant":
                    vacant_count += 1
                    color = (0, 255, 0)
                else:
                    occupied_count += 1
                    color = (0, 0, 255)

                # Draw box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label} ({conf:.2f})", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Display counts in dashboard
        count_text.markdown(f"**Vacant Seats:** {vacant_count} | **Occupied Seats:** {occupied_count}")

        # Display live feed
        stframe.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        time.sleep(0.03)  # ~30 FPS

    cap.release()
    st.warning("🛑 Stream stopped")
