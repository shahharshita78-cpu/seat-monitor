import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
import time

# -------------------------------
# Streamlit UI Setup
# -------------------------------
st.set_page_config(page_title="Classroom Seat Monitor", layout="wide")
st.title("Classroom Seat Monitor")
st.subheader("Live detection of vacant and occupied seats")

# -------------------------------
# Load YOLO model
# -------------------------------
model = YOLO("runs/detect/train3/weights/best.pt")  # Update path if needed

# -------------------------------
# Camera Stream Setup
# -------------------------------
stream_url = "http://192.168.31.114/stream"  # replace with your ESP32 stream URL

frame_placeholder = st.empty()
col1, col2 = st.columns(2)
vacant_placeholder = col1.empty()
occupied_placeholder = col2.empty()

# -------------------------------
# Start / Stop Buttons
# -------------------------------
if "running" not in st.session_state:
    st.session_state.running = False

start = st.button("▶ Start Detection")
stop = st.button("⏹ Stop Detection")

if start:
    st.session_state.running = True
if stop:
    st.session_state.running = False

# -------------------------------
# Detection Logic
# -------------------------------
if st.session_state.running:
    cap = cv2.VideoCapture(stream_url)
    if not cap.isOpened():
        st.error("❌ Cannot access camera stream")
    else:
        last_detection_time = 0
        hold_duration = 1.5  # seconds to hold last detection
        last_vacant = 0
        last_occupied = 0

        while st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                st.warning("⚠️ Failed to get frame from camera")
                break

            # Enhance image for clarity
            frame = cv2.convertScaleAbs(frame, alpha=1.4, beta=15)

            # YOLO inference
            results = model.predict(frame, conf=0.25, iou=0.45, device="cpu", verbose=False)
            annotated_frame = results[0].plot() if len(results) > 0 else frame

            # Count vacant and occupied
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                classes = boxes.cls.cpu().numpy()
                vacant_count = int(np.sum(classes == 0))
                occupied_count = int(np.sum(classes == 1))
                last_vacant = vacant_count
                last_occupied = occupied_count
                last_detection_time = time.time()
            elif time.time() - last_detection_time < hold_duration:
                vacant_count = last_vacant
                occupied_count = last_occupied
            else:
                vacant_count = 0
                occupied_count = 0

            # Update metrics
            vacant_placeholder.metric("Vacant Seats", vacant_count)
            occupied_placeholder.metric("Occupied Seats", occupied_count)

            # Display frame
            annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(annotated_frame, channels="RGB", width="stretch")

            time.sleep(0.05)  # ~20 FPS

        cap.release()
