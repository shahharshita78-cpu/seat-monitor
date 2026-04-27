import streamlit as st
import cv2
from ultralytics import YOLO
import torch
import time
import os

# -------------------------
# Page config
# -------------------------
st.set_page_config(page_title="ESP32 Smart Seat Detection", layout="wide")

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"
st.sidebar.success(f"Device: {device}")

# -------------------------
# Load YOLO model
# -------------------------
MODEL_PATH = "yolov5su.pt"

if not os.path.exists(MODEL_PATH):
    st.error(f"❌ Model file '{MODEL_PATH}' not found in current directory!")
    st.stop()

model = YOLO(MODEL_PATH)
model.to(device)
st.sidebar.info(f"✅ Loaded model: {MODEL_PATH}")

# -------------------------
# ESP32 Stream Setup
# -------------------------
esp32_url = st.text_input("Enter ESP32-CAM stream URL:", "http://10.23.129.135/stream")
total_seats = st.number_input("Enter total number of seats available:", min_value=1, value=10, step=1)

# Streaming control
if "streaming" not in st.session_state:
    st.session_state.streaming = False

def start_stream():
    st.session_state.streaming = True

def stop_stream():
    st.session_state.streaming = False

col1, col2 = st.columns(2)
col1.button("▶️ Start Stream", key="start_btn", on_click=start_stream)
col2.button("🔴 Stop Stream", key="stop_btn", on_click=stop_stream)

stframe = st.empty()
count_text = st.empty()

# -------------------------
# Helper: IOU Calculation
# -------------------------
def iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area > 0 else 0

# -------------------------
# Streaming Loop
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
            st.error("❌ Failed to read frame from ESP32-CAM")
            st.session_state.streaming = False
            break

        # Run YOLO prediction
        results = model.predict(frame, conf=0.5, verbose=False, device=device)

        persons, chairs = [], []

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls)
                conf = float(box.conf)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                label = model.names[cls_id].lower()

                if label in ["person", "human"]:
                    persons.append(((x1, y1, x2, y2), conf))
                elif label in ["chair", "seat"]:
                    chairs.append(((x1, y1, x2, y2), conf))

        occupied_count, vacant_count = 0, 0
        matched_persons = set()

        # Case 1: Use overlap if chairs detected
        for chair_idx, (chair_box, chair_conf) in enumerate(chairs):
            occupied = False
            best_conf = chair_conf

            for p_idx, (person_box, person_conf) in enumerate(persons):
                overlap = iou(chair_box, person_box)
                if overlap > 0.3:
                    occupied = True
                    best_conf = max(person_conf, chair_conf)
                    matched_persons.add(p_idx)
                    break

            if occupied:
                occupied_count += 1
                color = (0, 0, 255)
                label = f"Occupied ({best_conf:.2f})"
            else:
                color = (0, 255, 0)
                label = f"Vacant ({best_conf:.2f})"

            (x1, y1, x2, y2) = chair_box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Case 2: Handle persons without visible chairs
        unmatched_persons = len(persons) - len(matched_persons)
        if unmatched_persons > 0:
            occupied_count += unmatched_persons  # assume hidden chairs occupied

        # Adjust vacant based on total seats
        vacant_count = max(total_seats - occupied_count, 0)

        # Draw persons (optional visual aid)
        for (x1, y1, x2, y2), conf in persons:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
            cv2.putText(frame, f"Person ({conf:.2f})", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)

        # -------------------------
        # Display Stats
        # -------------------------
        count_text.markdown(
            f"### 🪑 Total Seats: {total_seats} | 🔴 Occupied: {occupied_count} | 🟢 Vacant: {vacant_count} | 👤 Persons: {len(persons)} | 💺 Chairs: {len(chairs)}"
        )

        stframe.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")
        time.sleep(0.03)

    cap.release()
    st.warning("🛑 Stream stopped")
