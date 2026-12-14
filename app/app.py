import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import streamlit as st

from app.lab_b_ui import render_image_damage_lab
from app.model_service import (
    CNN_PATH,
    CNN_WEIGHT,
    MODEL_DIR,
    RESNET_PATH,
    RESNET_WEIGHT,
    VGG_PATH,
    VGG_WEIGHT,
    load_keras_models,
    predict_raw,
    preprocess_image,
    result_from_probability,
    validate_and_open_image,
)


# ============================================================
# Configuration
# ============================================================

st.set_page_config(
    page_title="AI Image Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ============================================================
# Styling
# ============================================================

st.markdown(
    """
    <style>
        .main {
            padding-top: 1.2rem;
        }

        /* Hero */
        .hero {
            padding: 1.7rem 2rem;
            border-radius: 20px;
            background: linear-gradient(135deg, #111827 0%, #172554 55%, #312e81 100%);
            border: 1px solid #26345f;
            margin-bottom: 1.25rem;
            box-shadow: 0 12px 35px rgba(15, 23, 42, 0.25);
        }

        .hero h1 {
            margin: 0;
            font-size: 2.35rem;
            color: #f8fafc;
            letter-spacing: -0.02em;
        }

        .hero p {
            margin: 0.55rem 0 0;
            color: #cbd5e1;
            font-size: 1.02rem;
        }

        /* Primary button */
        div[data-testid="stButton"] > button[kind="primary"] {
            background: linear-gradient(135deg, #2563eb, #7c3aed);
            border: 0;
            color: white;
            border-radius: 12px;
            min-height: 3rem;
            font-weight: 700;
            box-shadow: 0 8px 22px rgba(37, 99, 235, 0.25);
        }

        div[data-testid="stButton"] > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #1d4ed8, #6d28d9);
            color: white;
            border: 0;
        }

        /* Upload box */
        [data-testid="stFileUploader"] {
            border-radius: 14px;
        }

        [data-testid="stFileUploaderDropzone"] {
            border: 1px dashed #64748b;
            border-radius: 14px;
            background: rgba(30, 41, 59, 0.35);
        }

        /* Result cards */
        .result-box {
            padding: 1.45rem;
            border-radius: 18px;
            text-align: center;
            margin: 0.85rem 0 1rem;
            box-shadow: 0 8px 25px rgba(0, 0, 0, 0.10);
        }

        .real-box {
            background: linear-gradient(135deg, #052e2b, #064e3b);
            border: 1px solid #10b981;
            color: #ecfdf5;
        }

        .fake-box {
            background: linear-gradient(135deg, #450a0a, #7f1d1d);
            border: 1px solid #f87171;
            color: #fff1f2;
        }

        .result-label {
            font-size: 2.05rem;
            font-weight: 800;
            margin: 0;
            color: inherit !important;
        }

        .confidence {
            font-size: 1.1rem;
            margin-top: 0.45rem;
            color: inherit !important;
        }

        .confidence strong {
            color: inherit !important;
        }

        /* Metric cards */
        [data-testid="stMetric"] {
            background: rgba(30, 41, 59, 0.55);
            border: 1px solid #334155;
            border-radius: 14px;
            padding: 0.85rem;
        }

        /* Section headings */
        h2, h3 {
            letter-spacing: -0.01em;
        }

        .small-note {
            color: #94a3b8;
            font-size: 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# Model Loading & Inference Wrappers (Preserved)
# ============================================================

@st.cache_resource(show_spinner="Loading AI models...")
def load_models():
    return load_keras_models(CNN_PATH, VGG_PATH, RESNET_PATH)


def predict(image, cnn, vgg, resnet):
    return predict_raw(image, cnn, vgg, resnet)


# ============================================================
# Original AI Detector Page (Preserved)
# ============================================================

def render_ai_detector(cnn_model, vgg_model, resnet_model) -> None:
    uploaded_file = st.file_uploader(
        "Upload an image to analyze",
        type=["jpg", "jpeg", "png", "webp"],
        help="Supported formats: JPG, JPEG, PNG and WEBP",
    )

    if uploaded_file is None:
        st.info("👆 Upload an image above to start the analysis.")
        return

    try:
        image = validate_and_open_image(uploaded_file)
    except ValueError as error:
        st.error(str(error))
        return

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)
        st.caption(
            f"{image.width} × {image.height} pixels • {uploaded_file.name}"
        )

    with right:
        st.subheader("Detection")

        analyze = st.button(
            "🔍 Analyze Image",
            type="primary",
            use_container_width=True,
        )

        if not analyze:
            st.info("Click **Analyze Image** to run all three models.")
            return

        with st.spinner("Analyzing image..."):
            try:
                (
                    cnn_prob,
                    vgg_prob,
                    resnet_prob,
                    ensemble_prob,
                ) = predict(
                    image,
                    cnn_model,
                    vgg_model,
                    resnet_model,
                )
            except Exception as error:
                st.error("Prediction failed.")
                st.code(str(error))
                return

        cnn_label, cnn_conf = result_from_probability(cnn_prob)
        vgg_label, vgg_conf = result_from_probability(vgg_prob)
        resnet_label, resnet_conf = result_from_probability(resnet_prob)
        ensemble_label, ensemble_conf = result_from_probability(ensemble_prob)

        st.subheader("🏆 Final Result")

        if ensemble_label == "REAL":
            st.markdown(
                f"""
                <div class="result-box real-box">
                    <p class="result-label">✅ REAL</p>
                    <p class="confidence">
                        Confidence: <strong>{ensemble_conf:.2f}%</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-box fake-box">
                    <p class="result-label">⚠️ FAKE / AI-GENERATED</p>
                    <p class="confidence">
                        Confidence: <strong>{ensemble_conf:.2f}%</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()
    st.subheader("Individual Model Predictions")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Custom CNN",
            cnn_label,
            f"{cnn_conf:.2f}% confidence",
        )

    with col2:
        st.metric(
            "VGG16",
            vgg_label,
            f"{vgg_conf:.2f}% confidence",
        )

    with col3:
        st.metric(
            "ResNet50",
            resnet_label,
            f"{resnet_conf:.2f}% confidence",
        )

    st.divider()
    st.subheader("Ensemble Decision")

    ensemble_col1, ensemble_col2 = st.columns([1, 1])

    with ensemble_col1:
        st.write("**Model contribution**")
        st.write(f"Custom CNN — {CNN_WEIGHT:.0%}")
        st.progress(CNN_WEIGHT)

        st.write(f"VGG16 — {VGG_WEIGHT:.0%}")
        st.progress(VGG_WEIGHT)

        st.write(f"ResNet50 — {RESNET_WEIGHT:.0%}")
        st.progress(RESNET_WEIGHT)

    with ensemble_col2:
        st.write("**Final ensemble confidence**")
        st.progress(min(int(round(ensemble_conf)), 100))

        st.write(f"Prediction: **{ensemble_label}**")
        st.write(f"Confidence: **{ensemble_conf:.2f}%**")

        st.caption(
            "The final decision is calculated from the weighted "
            "FAKE probabilities of the three models."
        )


# ============================================================
# Header
# ============================================================

st.markdown(
    """
    <div class="hero">
        <h1>🔍 AI Image Detector</h1>
        <p>
            Detect whether an image is real or AI-generated using
            three deep learning models and a weighted ensemble, or test
            single-image distortion sensitivity in the Image Damage Lab.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# Load Models
# ============================================================

try:
    cnn_model, vgg_model, resnet_model = load_models()
except Exception as error:
    st.error("Could not load the AI models.")
    st.code(str(error))
    st.info(
        "Make sure the three .keras files are inside the project's "
        "'models' folder."
    )
    st.stop()


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:
    st.header("Model Setup")

    st.write("**Ensemble weights**")

    st.write(f"Custom CNN: **{CNN_WEIGHT:.0%}**")
    st.write(f"VGG16: **{VGG_WEIGHT:.0%}**")
    st.write(f"ResNet50: **{RESNET_WEIGHT:.0%}**")

    st.divider()

    st.caption("Input size: 224 × 224")
    st.caption("Three-model weighted ensemble")
    st.caption("Inference only — no training")


# ============================================================
# Navigation Tabs
# ============================================================

detector_tab, damage_lab_tab = st.tabs(
    ["🔍 AI Image Detector", "🧪 Image Damage Lab"]
)

with detector_tab:
    render_ai_detector(cnn_model, vgg_model, resnet_model)

with damage_lab_tab:
    render_image_damage_lab(cnn_model, vgg_model, resnet_model)


# ============================================================
# Footer
# ============================================================

st.divider()

st.caption(
    "AI Image Detector • Custom CNN + VGG16 + ResNet50 • "
    "Weighted Ensemble • Single-Image Damage Lab"
)
