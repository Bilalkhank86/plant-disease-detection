"""Step 4: Streamlit prototype.   Run:  streamlit run app.py"""
import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from gradcam import make_gradcam, overlay
from treatments import get_tip

IMG_SIZE = (224, 224)
THRESHOLD = 0.60  # below this confidence we answer "uncertain"

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿")


@st.cache_resource
def load():
    model = tf.keras.models.load_model("models/mobilenetv2.keras")
    names = json.load(open("models/class_names.json"))
    return model, names


model, class_names = load()


def pretty(n):
    return n.replace("___", " - ").replace("_", " ").strip()


st.title("🌿 Plant Disease Detector")
st.write("Upload a clear photo of a single leaf to detect the disease and get treatment advice.")

file = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png"])
if file:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Uploaded image", use_container_width=True)

    arr = np.array(img.resize(IMG_SIZE), dtype="float32")[None]
    batch = tf.keras.applications.mobilenet_v2.preprocess_input(arr.copy())
    probs = model.predict(batch, verbose=0)[0]
    top = np.argsort(probs)[::-1][:3]
    conf = float(probs[top[0]])

    if conf < THRESHOLD:
        st.warning(f"Low confidence ({conf:.0%}). This may not be a supported crop leaf, "
                   "or the photo is unclear. Please retake it.")
    else:
        st.success(f"Prediction: **{pretty(class_names[top[0]])}**  ({conf:.1%})")
        st.info("Treatment tip: " + get_tip(class_names[top[0]]))

    st.subheader("Top 3 predictions")
    for i in top:
        st.write(f"{pretty(class_names[i])}: {probs[i]:.1%}")
        st.progress(float(probs[i]))

    if st.checkbox("Show Grad-CAM (where the model looked)"):
        heat = make_gradcam(batch, model, pred_index=int(top[0]))
        st.image(overlay(img, heat), caption="Grad-CAM heatmap", use_container_width=True)

st.caption("Prototype for educational use. Confirm serious cases with an agricultural expert.")
