import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input

# Load model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("best_model.h5")

model = load_model()

# Classes (عدلهم حسب الداتا عندك)
class_names = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']

# UI
st.set_page_config(page_title="Image Classification AI", layout="centered")

st.title("🧠 Image Classification Dashboard")
st.write("Upload an image and let AI classify it 🚀")

uploaded_file = st.file_uploader("📤 Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    img_resized = img.resize((224, 224))
    img_array = np.array(img_resized)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    preds = model.predict(img_array)[0]

    # Top prediction
    top_class = class_names[np.argmax(preds)]
    confidence = np.max(preds)

    st.subheader("🔍 Prediction")
    st.write(f"Class: **{top_class}**")
    st.write(f"Confidence: **{confidence:.2f}**")

    # Top 3
    st.subheader("📊 Top 3 Predictions")
    top3_idx = np.argsort(preds)[-3:][::-1]

    for i in top3_idx:
        st.write(f"{class_names[i]} → {preds[i]:.2f}")

    # Bar chart
    st.subheader("📈 Probability Distribution")
    st.bar_chart(preds)
