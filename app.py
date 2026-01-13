import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Leaf Disease Detection",
    page_icon="🌿",
    layout="centered"
)

st.title("🌿 Leaf Disease Detection")
st.write("Two-Stage CNN: Plant → Apple Disease")

# =========================
# LOAD MODELS (CACHED)
# =========================
@st.cache_resource
def load_models():
    plant_model = tf.keras.models.load_model("plant_classifier_final.keras")
    apple_model = tf.keras.models.load_model("apple_disease_mobilenetv2_final.keras")
    return plant_model, apple_model

plant_model, apple_model = load_models()

# =========================
# CLASS NAMES (MUST MATCH TRAINING ORDER)
# =========================
plant_classes = ['Apple', 'Bell_pepper', 'Cherry', 'Peach', 'Raspberry', 'Soyabean', 'Strawberry','grape']
apple_disease_classes =['Apple_Scab_Leaf', 'Apple_leaf', 'Apple_rust_leaf']

IMG_SIZE = 224

# =========================
# PREPROCESS FUNCTION
# =========================
def preprocess_pil_image(pil_img):
    img = np.array(pil_img)

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    return img

# =========================
# INPUT MODE SELECTION
# =========================
st.subheader("📥 Choose Input Method")
input_mode = st.radio("Select input type:", ["Upload Image", "Use Webcam"])

image = None

# -------- Upload --------
if input_mode == "Upload Image":
    uploaded_file = st.file_uploader(
        "Upload a leaf image",
        type=["jpg", "jpeg", "png","jfif"]
    )
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

# -------- Webcam --------
elif input_mode == "Use Webcam":
    camera_image = st.camera_input("Capture leaf image")
    if camera_image is not None:
        image = Image.open(camera_image).convert("RGB")
        st.image(image, caption="Captured Image", use_column_width=True)

# =========================
# PREDICTION
# =========================
if image is not None and st.button("🔍 Predict"):
    img = preprocess_pil_image(image)

    # -------- Stage 1: Plant --------
    plant_pred = plant_model.predict(img, verbose=0)
    plant_idx = np.argmax(plant_pred)
    plant_name = plant_classes[plant_idx]
    plant_conf = float(plant_pred[0][plant_idx])

    st.subheader("🌿 Plant Prediction")
    st.write(f"**Plant:** {plant_name}")
    st.progress(min(plant_conf, 1.0))
    st.write(f"Confidence: `{plant_conf:.2f}`")

    # -------- Stage 2: Apple Disease --------
    if plant_name == "Apple":
        disease_pred = apple_model.predict(img, verbose=0)
        disease_idx = np.argmax(disease_pred)
        disease_name = apple_disease_classes[disease_idx]
        disease_conf = float(disease_pred[0][disease_idx])

        st.subheader("🍎 Apple Disease Prediction")
        st.write(f"**Disease:** {disease_name}")
        st.progress(min(disease_conf, 1.0))
        st.write(f"Confidence: `{disease_conf:.2f}`")
    else:
        st.info("Disease classification is available only for Apple.")

