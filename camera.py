import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import time

# --- UPGRADED, VERSATILE PROCESSING FUNCTION ---
def apply_pro_filter(
    img_bgr,
    contrast=1.0,
    brightness=0,
    saturation=0,
    tint_bgr=None,
    tint_intensity=0.0,
    soft_focus_amount=0.0,
    highlight_bloom=0.0,
    grain_amount=0
):
    """
    A comprehensive function to create a wide range of authentic camera looks.
    """
    processed_img = img_bgr.copy().astype(np.float32)

    # 1. Brightness and Contrast
    processed_img = processed_img * contrast + brightness

    # 2. Saturation
    if saturation != 0:
        hsv = cv2.cvtColor(np.clip(processed_img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        h, s, v = cv2.split(hsv)
        s *= (1 + saturation / 100.0)
        hsv = cv2.merge([h, s, v])
        processed_img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    # 3. Color Tinting
    if tint_bgr is not None and tint_intensity > 0:
        overlay = np.full(processed_img.shape, tint_bgr, dtype=np.float32)
        processed_img = (processed_img * (1 - tint_intensity)) + (overlay * tint_intensity)

    # 4. Highlight Bloom
    if highlight_bloom > 0:
        gray = cv2.cvtColor(np.clip(processed_img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        _, bright_mask = cv2.threshold(gray, 210, 255, cv2.THRESH_BINARY)
        blurred_mask = cv2.GaussianBlur(bright_mask, (99, 99), 0)
        glow = cv2.cvtColor(blurred_mask, cv2.COLOR_GRAY2BGR).astype(np.float32)
        processed_img += glow * highlight_bloom

    # 5. Overall Soft Focus
    if soft_focus_amount > 0:
        blurred = cv2.GaussianBlur(processed_img, (0, 0), sigmaX=15)
        processed_img = (processed_img * (1 - soft_focus_amount)) + (blurred * soft_focus_amount)
    
    # 6. Film Grain
    if grain_amount > 0:
        noise = np.random.randint(-grain_amount, grain_amount, processed_img.shape, dtype=np.int16)
        processed_img = processed_img.astype(np.int16) + noise

    # Final clip and conversion
    processed_img = np.clip(processed_img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)

# --- EXPANDED PRESET LIBRARY ---
PRESETS = {
    "Instax Mini Film": {
        "description": "Bright, milky, and soft with vibrant colors. The classic instant film look.",
        "params": {"contrast": 0.9, "brightness": 25, "saturation": 25, "tint_bgr": (10, 25, 30), "tint_intensity": 0.2, "soft_focus_amount": 0.15, "highlight_bloom": 0.0, "grain_amount": 0}
    },
    "Kodak Film": {
        "description": "Rich, warm tones with deep colors and a subtle grain. Classic analog feel.",
        "params": {"contrast": 1.1, "brightness": 5, "saturation": 20, "tint_bgr": (10, 50, 100), "tint_intensity": 0.15, "soft_focus_amount": 0.0, "highlight_bloom": 0.0, "grain_amount": 8}
    },
    "Canon G7X": {
        "description": "Clean, crisp, and vibrant. The look of a modern high-quality digital camera.",
        "params": {"contrast": 1.05, "brightness": 0, "saturation": 15, "tint_bgr": (5, 0, -5), "tint_intensity": 0.1, "soft_focus_amount": 0.0, "highlight_bloom": 0.0, "grain_amount": 0}
    },
    "90s Digicam Flash": {
        "description": "High contrast, blown-out highlights, and a cool magenta cast. Pure nostalgia.",
        "params": {"contrast": 1.25, "brightness": 5, "saturation": 15, "tint_bgr": (10, 0, 15), "tint_intensity": 0.15, "soft_focus_amount": 0.0, "highlight_bloom": 0.2, "grain_amount": 0}
    },
    "Faded Polaroid": {
        "description": "Dreamy and faded with a strong blue/cyan color shift.",
        "params": {"contrast": 0.8, "brightness": 30, "saturation": -25, "tint_bgr": (30, 20, 10), "tint_intensity": 0.3, "soft_focus_amount": 0.2, "highlight_bloom": 0.05, "grain_amount": 5}
    },
}

# --- Streamlit App Layout ---
st.set_page_config(page_title="📸 ESP32 Film Camera", layout="wide")
st.title("📸 ESP32 Film Camera")
st.markdown("Select a film style for a **live filtered preview** and capture the perfect shot!")

# --- Sidebar for Controls ---
st.sidebar.title("📷 Film Styles")
preset_options = list(PRESETS.keys())
preset_choice = st.sidebar.selectbox("Choose a film style:", preset_options, index=0)

if preset_choice in PRESETS:
    st.sidebar.info(PRESETS[preset_choice]["description"])
    params_to_apply = PRESETS[preset_choice]["params"]

# --- Main App ---
col1, col2 = st.columns(2)

with col1:
    st.header("Live Preview")
    esp32_url = st.text_input("Enter ESP32-CAM stream URL:", "http://192.168.31.114/stream")

    if "captured_image" not in st.session_state: st.session_state.captured_image = None
    if "previewing" not in st.session_state: st.session_state.previewing = False

    c1, c2, c3 = st.columns(3)
    if c1.button("▶️ Start Preview"):
        st.session_state.previewing = True
        st.session_state.captured_image = None

    if c2.button("⏹ Stop Preview"): st.session_state.previewing = False
    
    capture_btn = c3.button("🔴 Capture")
    preview_container = st.empty()

if st.session_state.previewing:
    try:
        cap = cv2.VideoCapture(esp32_url)
        if not cap.isOpened():
            st.error("⚠️ Cannot connect to ESP32-CAM stream. Check the URL and your network.")
            st.stop()
        
        while st.session_state.previewing:
            ret, frame = cap.read()
            if not ret:
                st.warning("Stream disconnected. Trying to reconnect..."); time.sleep(2)
                cap.release(); cap = cv2.VideoCapture(esp32_url); continue

            # --- LIVE FILTER APPLICATION ---
            # The filter is now applied to every frame for the preview
            processed_frame_rgb = apply_pro_filter(frame, **params_to_apply)
            
            preview_container.image(processed_frame_rgb, caption=f"Live Preview: {preset_choice}", width=480)

            if capture_btn:
                # Capture the already-processed frame
                img = Image.fromarray(processed_frame_rgb)
                st.session_state.captured_image = img
                st.session_state.previewing = False
                st.success(f"✨ Image captured with '{preset_choice}' style!")
                break
    finally:
        if 'cap' in locals() and cap.isOpened(): cap.release()
    st.rerun()

with col2:
    st.header("Processed Capture")
    if st.session_state.captured_image:
        st.image(st.session_state.captured_image, caption=f"Processed with '{preset_choice}' style")
        
        img_bytes = io.BytesIO()
        st.session_state.captured_image.save(img_bytes, format="JPEG", quality=95)
        
        st.download_button(
            label="💾 Download Processed Image", data=img_bytes.getvalue(),
            file_name=f"capture_{preset_choice.replace(' ', '_').lower()}.jpg", mime="image/jpeg"
        )
    else:
        st.info("Start the preview and capture an image. It will appear here after processing.")