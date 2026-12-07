"""
Vegetable Classification System  |  HOG + SVM  vs  CNN
-----------------------------------------------------
Upload a photo (or take one with your camera) and both models predict
instantly - no button needed. Every step below is explained with
WHAT it does, WHY it is needed and the EXPECTED output.
"""

import json
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from skimage.feature import hog

# ----------------------------------------------------------------------
# STEP 1 - Settings
# WHAT : paths, image size and class names used everywhere in the app.
# WHY  : they MUST be identical to the notebook (128x128 images, same class
#        order) or the models will predict wrong labels.
# EXPECTED: nothing visible; just constants.
# ----------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
SVM_PATH = MODEL_DIR / "hog_svm_model.pkl"
CNN_PATH = MODEL_DIR / "cnn_model.keras"
METRICS_PATH = MODEL_DIR / "metrics.json"

IMG_SIZE = 128
CLASS_NAMES = ["Cabbage", "Cauliflower", "Potato", "Tomato"]  # label 0..3
LOW_CONFIDENCE = 0.60

st.set_page_config(page_title="Vegetable Classification System",
                   page_icon="🥦", layout="wide")


# ----------------------------------------------------------------------
# STEP 2 - Load the trained models (once)
# WHAT : reads the saved SVM (.pkl) and CNN (.keras) from the models/ folder
#        and runs one dummy prediction to "warm up" the CNN.
# WHY  : @st.cache_resource keeps them in memory, so only the first visitor
#        waits; every later prediction is fast (this is what makes it
#        feel real-time).
# EXPECTED: a short "Loading models..." spinner on first start only.
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models...")
def load_models():
    svm = joblib.load(SVM_PATH) if SVM_PATH.exists() else None
    cnn = None
    if CNN_PATH.exists():
        import tensorflow as tf  # imported here so the page starts faster

        cnn = tf.keras.models.load_model(CNN_PATH, compile=False)
        cnn(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype="float32"), training=False)
    return svm, cnn


def load_metrics():
    """Test accuracies saved by the notebook (falls back to your final results)."""
    default = {"svm_test_accuracy": 86.625, "cnn_test_accuracy": 98.125}
    try:
        return {**default, **json.loads(METRICS_PATH.read_text())}
    except Exception:
        return default


# ----------------------------------------------------------------------
# STEP 3 - Preprocess the image
# WHAT : fix phone rotation, convert to RGB, resize to 128x128, scale pixels
#        from 0-255 to 0-1.
# WHY  : the models were trained on exactly this format (notebook cells 9-10).
# EXPECTED: array of shape (128, 128, 3), values between 0.0 and 1.0.
# ----------------------------------------------------------------------
def preprocess(pil_img):
    img = ImageOps.exif_transpose(pil_img).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    return np.asarray(img, dtype="float32") / 255.0


# ----------------------------------------------------------------------
# STEP 4 - HOG + SVM prediction
# WHAT : grayscale -> HOG features (edges/shape) -> StandardScaler + linear
#        SVM (both are inside the saved pipeline).
# WHY  : this is your classic "handcrafted features" model.
# EXPECTED: one class name + a feature vector of 8100 numbers.
# ----------------------------------------------------------------------
def predict_svm(svm, arr):
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    features = hog(gray, orientations=9, pixels_per_cell=(8, 8),
                   cells_per_block=(2, 2), block_norm="L2-Hys")
    idx = int(svm.predict(features.reshape(1, -1))[0])
    return CLASS_NAMES[idx], len(features)


# ----------------------------------------------------------------------
# STEP 5 - CNN prediction
# WHAT : feeds the RGB image into the CNN; softmax gives 4 probabilities.
# WHY  : the CNN learns its own features, which is why it is more accurate
#        than HOG + SVM. Calling the model directly is faster than
#        model.predict() for a single image.
# EXPECTED: 4 probabilities that add up to 1; the biggest is the answer.
# ----------------------------------------------------------------------
def predict_cnn(cnn, arr):
    probs = cnn(arr[None, ...], training=False).numpy()[0]
    return CLASS_NAMES[int(np.argmax(probs))], probs


# ----------------------------------------------------------------------
# STEP 6 - Page layout: sidebar + input source
# ----------------------------------------------------------------------
svm_model, cnn_model = load_models()
metrics = load_metrics()

st.title("🥦 Vegetable Classification System")
st.write("Compare a classic **HOG + SVM** model with a **CNN**. "
         "Choose an image and the prediction appears instantly.")

with st.sidebar:
    st.header("About")
    st.write("Classes the models know:")
    for i, name in enumerate(CLASS_NAMES):
        st.write(f"{i} - {name}")
    st.caption("Any other object will still be forced into one of these "
               "four classes, so use clear photos of these vegetables.")
    st.divider()
    st.write("SVM model:", "✅ loaded" if svm_model else "❌ missing")
    st.write("CNN model:", "✅ loaded" if cnn_model else "❌ missing")

if svm_model is None and cnn_model is None:
    st.error("No model files found. Put `hog_svm_model.pkl` and "
             "`cnn_model.keras` inside the `models/` folder.")
    st.stop()

source = st.radio("Input source", ["📁 Upload image", "📷 Use camera"],
                  horizontal=True)

if source.startswith("📁"):
    file = st.file_uploader("Choose a vegetable image", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("Take a photo of a vegetable")

if file is None:
    st.info("Waiting for an image...")
    st.stop()

# ----------------------------------------------------------------------
# STEP 7 - Predict automatically (this is the "real-time" part)
# WHAT : Streamlit re-runs this script the moment a new image arrives, so
#        predictions are shown without pressing any button.
# WHY  : faster, simpler experience; timings prove how quick it is.
# EXPECTED: both predictions + milliseconds taken, usually well under 1 s.
# ----------------------------------------------------------------------
image = Image.open(file)
arr = preprocess(image)

svm_result, n_features, svm_ms = None, None, None
cnn_result, probs, cnn_ms = None, None, None

if svm_model is not None:
    t0 = time.perf_counter()
    svm_result, n_features = predict_svm(svm_model, arr)
    svm_ms = (time.perf_counter() - t0) * 1000

if cnn_model is not None:
    t0 = time.perf_counter()
    cnn_result, probs = predict_cnn(cnn_model, arr)
    cnn_ms = (time.perf_counter() - t0) * 1000

# ----------------------------------------------------------------------
# STEP 8 - Show the results
# ----------------------------------------------------------------------
st.divider()
left, right = st.columns([1, 2])

with left:
    st.image(image, caption="Your image", width=320)

with right:
    st.subheader("Prediction Results")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**HOG + SVM**")
        if svm_result:
            st.success(svm_result)
            st.caption(f"⏱ {svm_ms:.0f} ms")
        else:
            st.warning("SVM model not available")
    with c2:
        st.markdown("**CNN**")
        if cnn_result:
            st.success(cnn_result)
            st.caption(f"⏱ {cnn_ms:.0f} ms  |  confidence {probs.max() * 100:.1f}%")
        else:
            st.warning("CNN model not available")

    if svm_result and cnn_result:
        if svm_result == cnn_result:
            st.success("Both models predicted the same vegetable!")
        else:
            st.warning("The models disagree. The CNN is usually more reliable "
                       f"({metrics['cnn_test_accuracy']:.1f}% vs "
                       f"{metrics['svm_test_accuracy']:.1f}% test accuracy).")
    if probs is not None and probs.max() < LOW_CONFIDENCE:
        st.info("The CNN is not very confident. Try a clearer, closer photo "
                "of a single vegetable.")

if probs is not None:
    st.subheader("CNN Prediction Probabilities")
    st.bar_chart(pd.Series(probs, index=CLASS_NAMES, name="Probability"))

st.subheader("Model Performance Comparison (test set, 800 images)")
m1, m2 = st.columns(2)
m1.metric("HOG + SVM Test Accuracy", f"{metrics['svm_test_accuracy']:.3f}%")
m2.metric("CNN Test Accuracy", f"{metrics['cnn_test_accuracy']:.3f}%")

# ----------------------------------------------------------------------
# STEP 9 - Explain what just happened (WHAT / WHY / EXPECTED, with live values)
# ----------------------------------------------------------------------
with st.expander("🔍 How this prediction was made (step by step)"):
    st.markdown(f"""
**1. Preprocess**
- *What:* resized to {IMG_SIZE}x{IMG_SIZE}, RGB, pixels scaled to 0-1.
- *Why:* the models were trained on this exact format.
- *Output now:* array shape `{arr.shape}`, min `{arr.min():.2f}`, max `{arr.max():.2f}`.

**2. HOG + SVM**
- *What:* grayscale -> HOG edge/shape features -> scaler -> linear SVM.
- *Why:* HOG captures shapes and edges, not colour.
- *Output now:* {f"{n_features} features -> **{svm_result}**" if svm_result else "model not loaded"}.

**3. CNN**
- *What:* 3 convolution blocks learn visual patterns, then dense layers + softmax.
- *Why:* learns its own features from colour and texture, so it is more accurate.
- *Output now:* {f"probabilities {np.round(probs, 3).tolist()} -> **{cnn_result}**" if cnn_result else "model not loaded"}.

**4. Compare**
- *What:* checks whether both models agree.
- *Why:* agreement is a quick sanity check on the answer.
""")

st.divider()
st.caption("Machine Learning Assignment | HOG + SVM vs CNN")
