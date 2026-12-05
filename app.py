"""
Streamlit app for Cat vs Dog CNN classifier.
Loads cat_dog_model.keras (produced by train_model.py)
"""

import streamlit as st
import numpy as np
from PIL import Image
from tensorflow import keras

st.set_page_config(page_title="Cat vs Dog Classifier", page_icon="🐾")

@st.cache_resource
def load_model():
    return keras.models.load_model("cat_dog_model.keras")

model = load_model()

# IMPORTANT: this must match train_ds.class_names printed during training.
# Typically alphabetical: ['cats', 'dogs'] -> 0 = cat, 1 = dog
CLASS_NAMES = ["Cat", "Dog"]

st.title("🐾 Cat vs Dog Classifier")
st.caption("CNN trained from scratch (TensorFlow/Keras)")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "avif", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")  # RGB — matches training pipeline
    st.image(image, caption="Uploaded image", use_container_width=True)

    # Preprocess: resize + normalize, same as training
    resized = image.resize((256, 256))
    arr = np.array(resized, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)  # shape (1, 256, 256, 3)

    if st.button("Classify"):
        prediction = model.predict(arr)[0][0]  # sigmoid output, 0..1
        label = CLASS_NAMES[1] if prediction >= 0.5 else CLASS_NAMES[0]
        confidence = prediction if prediction >= 0.5 else 1 - prediction

        st.success(f"Prediction: **{label}** ({confidence * 100:.1f}% confidence)")
