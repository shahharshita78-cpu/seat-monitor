import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
import time

# -------------------------------
# Streamlit UI Setup
# -------------------------------
st.set_page_config(page_title="Classroom Seat Monitor", layout="wide")
st.title("🎥 Classroom Seat Monitor")
st.subheader("Real-time detection of vacant and occupied seats")

# -------------------------------
# Load YOLO model
# -------------------------------
model = YOLO("runs/detect/train3/weights/best.pt")  # Update with your model path

# -------------------------------
# Stream URL (ESP32-CAM)
# -------------------------------
stream_url = "http://192.168.31.114/stream"  # Replace with your ESP32 IP

# Placeholders
frame_placeholder = st.empty()
col1, col2, col3 = st.columns(3)
vacant_placeholder = col1.empty()
occupied_placeholder = col2.empty()
fps_placeholder = col3.empty()

# Start / Stop buttons
if "running" not in st.session_state:
    st.session_state.running = False

start = st.button("🚀 Start Detection")
stop = st.button("🛑 Stop Detection")

if start:
    st.session_state.running = True

if stop:
    st.session_state.running = False

# -------------------------------
# Detection loop
# -------------------------------
if st.session_state.running:
    cap = cv2.VideoCapture(stream_url)
    if not cap.isOpened():
        st.error("❌ Could not connect to ESP32-CAM stream.")
    else:
        frame_count = 0
        prev_time = time.time()

        while st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                st.warning("⚠️ Stream interrupted.")
                break

            # --- Frame Enhancements ---
            frame = cv2.convertScaleAbs(frame, alpha=1.3, beta=30)  # brightness/contrast
            frame = cv2.GaussianBlur(frame, (3, 3), 0)

            # Process every 2nd frame to improve speed
            if frame_count % 2 == 0:
                start_time = time.time()
                results = model.predict(frame, conf=0.45, device="cpu", verbose=False)
                end_time = time.time()
                fps = 1 / (end_time - start_time)

                annotated_frame = results[0].plot() if len(results) > 0 else frame

                boxes = results[0].boxes
                classes = boxes.cls.cpu().numpy() if boxes is not None and len(boxes) > 0 else np.array([])
                vacant_count = np.sum(classes == 0)
                occupied_count = np.sum(classes == 1)

                # Update metrics
                vacant_placeholder.metric("🪑 Vacant Seats", int(vacant_count))
                occupied_placeholder.metric("👥 Occupied Seats", int(occupied_count))
                fps_placeholder.metric("⚡ FPS", f"{fps:.1f}")

                # Show video
                annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(annotated_frame, channels="RGB", width="stretch")

            frame_count += 1
            time.sleep(0.02)  # small delay for stability

        cap.release()
