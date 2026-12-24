
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import cv2
import textwrap

from PIL import Image
from pathlib import Path


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Flora AI | Plant Health Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# HTML AND MARKDOWN RENDERING FIX
# ============================================================

_original_markdown = st.markdown

def render_markdown(content, *args, **kwargs):

    if isinstance(content, str):

        content = textwrap.dedent(content).strip()

        # Send standalone HTML directly to Streamlit's HTML renderer
        if content.startswith(("<div", "<style", "<h1", "<h2", "<br")):

            kwargs.pop("unsafe_allow_html", None)

            return st.html(content)

    return _original_markdown(content, *args, **kwargs)


st.markdown = render_markdown


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown(
    """
    <h2 style="color:#2E6B45;">🌿 Flora AI</h2>
    <p style="color:#8A9A8B;">Plant Health Intelligence</p>
    """,
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Home",
        "Disease Detection",
        "About Model",
        "About Project"
    ],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.caption("Powered by Deep Learning")


# ============================================================
# HOME PAGE
# ============================================================

if page == "Home":

    st.markdown(
        """
        <div style="text-align:center; padding:35px 10px;">
            <h1 style="color:#2E6B45;">🌿 Flora AI</h1>
            <h3>Intelligent Plant Disease Detection System</h3>
            <p style="color:#829184; font-size:17px;">
                Detect plant diseases using Deep Learning and
                help promote healthier crops.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.image(
        "https://images.unsplash.com/photo-1497250681960-ef046c08a56e",
        use_container_width=True
    )

    st.subheader("Welcome to Flora AI")

    st.write(
        """
        Flora AI is a deep learning-based application that identifies
        plant diseases from leaf images.

        Upload a leaf image to receive:

        - Predicted plant disease or healthy status.
        - Prediction confidence and top-3 predictions.
        - Disease information and recommendations.
        - Grad-CAM visualization to understand model attention.
        """
    )

    st.info(
        "Navigate to Disease Detection from the sidebar to analyze a leaf image."
    )

    st.stop()


# ============================================================
# ABOUT MODEL PAGE
# ============================================================

if page == "About Model":

    st.title("🧠 About the Deep Learning Model")

    st.markdown(
        """
        Flora AI uses a fine-tuned **EfficientNetB0** convolutional
        neural network to classify plant leaf images into 15 categories.
        """
    )

    st.subheader("Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("Test Accuracy", "95.57%")
    col2.metric("Macro F1-Score", "94.76%")
    col3.metric("Weighted F1-Score", "95.60%")

    st.markdown("---")

    st.subheader("Model Architecture")

    st.write("""
    **Selected Model:** Fine-Tuned EfficientNetB0

    - Architecture: EfficientNetB0
    - Learning approach: Transfer Learning and Fine-Tuning
    - Input image size: 224 × 224 pixels
    - Output classes: 15
    - Framework: TensorFlow / Keras
    """)

    st.subheader("Evaluation Metrics")

    st.write("""
    - **Accuracy:** Overall proportion of correctly classified images.
    - **Macro F1-Score:** Average F1-score across all classes, treating each class equally.
    - **Weighted F1-Score:** Average F1-score weighted by the number of samples in each class.
    """)

    st.success(
        "The fine-tuned EfficientNetB0 model achieved 95.57% test accuracy."
    )

    st.caption(
        "Performance values are from the project's final test evaluation."
    )

    st.stop()


# ============================================================
# ABOUT PROJECT PAGE
# ============================================================

if page == "About Project":

    st.title("🌱 About Flora AI")

    st.markdown("""
    ### Automated Plant Disease Detection Using Deep Learning

    This project develops an intelligent system to identify plant
    diseases from leaf images using deep learning.

    ### Project Objectives

    - Automate plant disease identification.
    - Classify healthy and diseased plant leaves.
    - Provide disease information and recommendations.
    - Explain predictions using Grad-CAM.
    - Deploy the trained model through a Streamlit application.

    ### Technology Stack

    | Component | Technology |
    |---|---|
    | Programming Language | Python |
    | Deep Learning | TensorFlow / Keras |
    | Model Architecture | EfficientNetB0 |
    | Image Processing | OpenCV, Pillow |
    | Data Processing | NumPy, Pandas |
    | Visualization | Matplotlib, Seaborn, Plotly |
    | Web Application | Streamlit |
    | Explainable AI | Grad-CAM |

    ### Dataset

    The project uses the PlantVillage dataset containing
    images of healthy and diseased plant leaves across 15 categories.

    ### Key Features

    - Image-based disease classification.
    - Prediction confidence scores.
    - Top-3 predicted classes.
    - Disease descriptions and recommendations.
    - Grad-CAM heatmap visualization.
    - Interactive Streamlit interface.

    ### Disclaimer

    Predictions are AI-generated and should not replace
    professional agricultural diagnosis.
    """)

    st.stop()


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --forest: #153D2B;
    --green: #287A50;
    --mint: #E8F3EB;
    --sage: #F3F7F1;
    --cream: #FAFCF8;
    --text: #1C3025;
    --muted: #718077;
    --border: #E3EBE3;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: var(--cream);
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1180px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

#MainMenu, footer {
    visibility: hidden;
}


/* Header */

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 28px;
}

.brand-icon {
    background: var(--forest);
    color: white;
    width: 46px;
    height: 46px;
    border-radius: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 25px;
}

.brand-name {
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
    color: var(--forest);
    font-size: 22px;
    letter-spacing: -0.7px;
}

.brand-tag {
    color: var(--muted);
    font-size: 11px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}


/* Hero */

.hero {
    background: linear-gradient(120deg, #153D2B 0%, #246444 65%, #347D55 100%);
    border-radius: 24px;
    padding: 42px 44px;
    color: white;
    margin-bottom: 30px;
    position: relative;
    overflow: hidden;
}

.hero:after {
    content: "🌿";
    position: absolute;
    right: 55px;
    top: 20px;
    font-size: 110px;
    opacity: 0.12;
}

.hero-eyebrow {
    color: #C8E7D0;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero h1 {
    color: white;
    font-family: 'Manrope', sans-serif;
    font-size: clamp(28px, 4vw, 42px);
    font-weight: 800;
    letter-spacing: -1.5px;
    margin: 12px 0;
}

.hero p {
    color: #E0EFE4;
    font-size: 15px;
    max-width: 650px;
    line-height: 1.7;
    margin-bottom: 22px;
}

.hero-pill {
    display: inline-block;
    background: rgba(255,255,255,0.14);
    border: 1px solid rgba(255,255,255,0.2);
    color: white;
    border-radius: 30px;
    padding: 7px 14px;
    font-size: 12px;
    margin-right: 8px;
}


/* Section headings */

.section-heading {
    font-family: 'Manrope', sans-serif;
    color: var(--forest);
    font-size: 23px;
    font-weight: 800;
    letter-spacing: -0.5px;
    margin: 28px 0 5px 0;
}

.section-subtitle {
    color: var(--muted);
    font-size: 13px;
    margin-bottom: 18px;
}


/* Cards */

.panel {
    background: white;
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 23px;
    box-shadow: 0 5px 20px rgba(24, 58, 39, 0.035);
    height: 100%;
}

.panel-label {
    color: var(--muted);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.3px;
    text-transform: uppercase;
    margin-bottom: 10px;
}

.panel-title {
    color: var(--forest);
    font-family: 'Manrope', sans-serif;
    font-size: 19px;
    font-weight: 800;
    margin-bottom: 9px;
}

.panel-text {
    color: #65756A;
    font-size: 13px;
    line-height: 1.75;
}


/* Default prediction card */

.prediction-card {
    background: linear-gradient(135deg, #EAF5ED, #F5FAF5);
    border: 1px solid #D8EBDD;
    border-radius: 18px;
    padding: 24px;
    height: 100%;
}

.prediction-name {
    font-family: 'Manrope', sans-serif;
    font-size: 23px;
    line-height: 1.35;
    font-weight: 800;
    color: var(--forest);
    margin: 8px 0 18px 0;
}

.confidence-number {
    font-family: 'Manrope', sans-serif;
    font-size: 34px;
    font-weight: 800;
    color: var(--green);
}

.confidence-track {
    height: 9px;
    background: #D9E8DC;
    border-radius: 20px;
    overflow: hidden;
    margin-top: 9px;
}

.confidence-fill {
    height: 100%;
    background: linear-gradient(90deg, #287A50, #68B77E);
    border-radius: 20px;
}


/* Healthy prediction */

.prediction-card.healthy {
    background: linear-gradient(135deg, #E2F5E8, #F0FAF2);
    border: 2px solid #77BD8B;
}

.prediction-card.healthy .prediction-name {
    color: #176B35;
}

.prediction-card.healthy .confidence-number {
    color: #218747;
}


/* Diseased prediction */

.prediction-card.diseased {
    background: linear-gradient(135deg, #FFF0E9, #FFF8F3);
    border: 2px solid #E9A184;
}

.prediction-card.diseased .prediction-name {
    color: #A33F27;
}

.prediction-card.diseased .confidence-number {
    color: #C75B37;
}


/* Prediction bars */

.prediction-row {
    margin: 17px 0;
}

.prediction-row-top {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    color: var(--text);
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 8px;
}

.prediction-track {
    height: 9px;
    background: #EDF2ED;
    border-radius: 20px;
    overflow: hidden;
}

.prediction-fill {
    height: 100%;
    background: linear-gradient(90deg, #287A50, #79B78A);
    border-radius: 20px;
}


/* Upload */

div[data-testid="stFileUploader"] {
    background: #F7FAF6;
    border: 1.5px dashed #A9C7B0;
    border-radius: 16px;
    padding: 12px;
}

div[data-testid="stFileUploader"] section {
    border: none;
}


/* Buttons */

.stButton > button {
    background: var(--forest);
    color: white;
    border: none;
    border-radius: 12px;
    min-height: 48px;
    font-weight: 700;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: #287A50;
    color: white;
    border: none;
    transform: translateY(-1px);
}


/* Images */

div[data-testid="stImage"] img {
    border-radius: 14px;
}


/* Footer */

.footer {
    border-top: 1px solid var(--border);
    margin-top: 45px;
    padding-top: 22px;
    text-align: center;
    color: var(--muted);
    font-size: 12px;
    line-height: 1.8;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}


/* Responsive */

@media (max-width: 700px) {

    .hero {
        padding: 28px 22px;
    }

    .hero:after {
        right: 10px;
        font-size: 70px;
    }

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

}

</style>
""", unsafe_allow_html=True)


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR.parent / "Models" / "final_plant_disease_model.keras"
INFO_PATH = BASE_DIR / "disease_info.json"
MAPPING_PATH = BASE_DIR.parent / "Models" / "class_mapping.json"


# ============================================================
# LOAD MODEL AND INFORMATION
# ============================================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


@st.cache_data
def load_information():

    with open(INFO_PATH, "r", encoding="utf-8") as file:
        information = json.load(file)

    with open(MAPPING_PATH, "r", encoding="utf-8") as file:
        mapping = json.load(file)

    index_to_class = {
        int(index): class_name
        for index, class_name in mapping["index_to_class"].items()
    }

    return information, index_to_class


try:

    model = load_model()
    disease_info, index_to_class = load_information()

except Exception as error:

    st.error(f"Unable to load model or information files: {error}")
    st.stop()


# ============================================================
# GRAD-CAM MODEL
# ============================================================

@st.cache_resource
def build_gradcam_model():

    backbone = model.get_layer("efficientnetb0")

    feature_extractor = tf.keras.Model(
        inputs=backbone.input,
        outputs=backbone.get_layer("top_conv").output
    )

    gradcam_input = tf.keras.Input(
        shape=(224, 224, 3)
    )

    x = model.get_layer("pixel_rescaling")(gradcam_input)

    conv_outputs = feature_extractor(
        x,
        training=False
    )

    x = backbone.get_layer("top_bn")(conv_outputs)
    x = backbone.get_layer("top_activation")(x)

    x = model.get_layer("global_average_pooling2d_1")(x)
    x = model.get_layer("dropout_2")(x, training=False)
    x = model.get_layer("dense_2")(x)
    x = model.get_layer("dropout_3")(x, training=False)

    predictions = model.get_layer("disease_predictions")(x)

    return tf.keras.Model(
        gradcam_input,
        [conv_outputs, predictions]
    )


gradcam_model = build_gradcam_model()


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image):

    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    return image_array


# ============================================================
# GRAD-CAM FUNCTION
# ============================================================

def generate_gradcam(image_array, class_index):

    image_tensor = tf.convert_to_tensor(
        np.expand_dims(image_array, axis=0),
        dtype=tf.float32
    )

    with tf.GradientTape() as tape:

        conv_outputs, predictions = gradcam_model(
            image_tensor,
            training=False
        )

        class_score = predictions[:, class_index]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:
        raise ValueError(
            "Grad-CAM gradients could not be calculated."
        )

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    max_value = tf.reduce_max(heatmap)

    heatmap = tf.where(
        max_value > 0,
        heatmap / (
            max_value + tf.keras.backend.epsilon()
        ),
        tf.zeros_like(heatmap)
    )

    return heatmap.numpy()


# ============================================================
# REUSABLE UI HELPERS
# ============================================================

def render_prediction_bar(label, value, rank):

    percentage = float(value) * 100

    st.markdown(f"""
    <div class="prediction-row">
        <div class="prediction-row-top">
            <span>{rank}. {label}</span>
            <span>{percentage:.2f}%</span>
        </div>
        <div class="prediction-track">
            <div class="prediction-fill"
                 style="width:{percentage:.2f}%">
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# DISEASE DETECTION PAGE
# ============================================================

if page == "Disease Detection":

# ========================================================
# BRAND HEADER
# ========================================================

    st.markdown("""
    <div class="brand">
        <div class="brand-icon">🌿</div>
        <div>
            <div class="brand-name">Flora AI</div>
            <div class="brand-tag">Plant Health Intelligence</div>
        </div>
    </div>

    <div class="hero">
        <div class="hero-eyebrow">AI-powered agriculture technology</div>
        <h1>Understand your plant's health.</h1>
        <p>
            Upload a leaf image and let our deep learning model
            identify visual patterns associated with plant diseases.
            Get predictions, confidence scores and visual explanations.
        </p>
        <span class="hero-pill">✦ EfficientNetB0</span>
        <span class="hero-pill">15 Categories</span>
        <span class="hero-pill">Grad-CAM Explainability</span>
    </div>
    """, unsafe_allow_html=True)


    # ========================================================
    # UPLOAD SECTION
    # ========================================================

    st.markdown("""
    <div class="section-heading">Analyze a plant leaf</div>
    <div class="section-subtitle">
        Upload a clear JPG, JPEG or PNG image to begin.
    </div>
    """, unsafe_allow_html=True)

    upload_col, preview_col = st.columns(
        [1, 1],
        gap="large"
    )

    with upload_col:

        st.markdown("""
        <div class="panel">
            <div class="panel-label">Step 01 · Upload image</div>
            <div class="panel-title">Choose your leaf image</div>
            <div class="panel-text">
                For best results, use a clear image with the leaf
                visible and good lighting.
            </div>
        </div>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed"
        )

    with preview_col:

        st.markdown("""
        <div class="panel">
            <div class="panel-label">Step 02 · Preview</div>
            <div class="panel-title">Image preview</div>
            <div class="panel-text">
                Check that the leaf is clearly visible before analysis.
            </div>
        </div>
        """, unsafe_allow_html=True)

        if uploaded_file is not None:

            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded plant leaf",
                width="stretch"
            )

        else:

            st.markdown("""
            <div style="
                background:#F3F7F1;
                border:1px dashed #B9CEBD;
                border-radius:15px;
                min-height:180px;
                display:flex;
                align-items:center;
                justify-content:center;
                flex-direction:column;
                color:#718077;
                text-align:center;
                padding:20px;">

                <div style="font-size:38px;">🍃</div>

                <div style="font-weight:700;margin-top:8px;">
                    Your image will appear here
                </div>

                <div style="font-size:12px;margin-top:5px;">
                    JPG · JPEG · PNG
                </div>

            </div>
            """, unsafe_allow_html=True)


    # ========================================================
    # ANALYSIS
    # ========================================================

    if uploaded_file is not None:

        st.markdown("<br>", unsafe_allow_html=True)

        if st.button(
            "🌿  Analyze Plant Health",
            type="primary",
            use_container_width=True
        ):

            with st.spinner(
                "Analyzing leaf image with Flora AI..."
            ):

                try:

                    image_array = preprocess_image(image)

                    predictions = model.predict(
                        np.expand_dims(image_array, axis=0),
                        verbose=0
                    )[0]

                    predicted_index = int(
                        np.argmax(predictions)
                    )

                    confidence = float(
                        predictions[predicted_index]
                    )

                    predicted_class = index_to_class[
                        predicted_index
                    ]

                    top_indices = np.argsort(
                        predictions
                    )[::-1][:3]

                    info = disease_info[predicted_class]

                    display_name = info["display_name"]


                    # ====================================================
                    # DETERMINE HEALTH STATUS
                    # ====================================================

                    is_healthy = (
                        "healthy" in predicted_class.lower()
                        or "healthy" in display_name.lower()
                    )

                    if is_healthy:

                        result_class = "healthy"
                        result_icon = "🌿"
                        result_status = "Healthy Leaf Detected"

                    else:

                        result_class = "diseased"
                        result_icon = "⚠️"
                        result_status = "Potential Disease Detected"


                    st.markdown("---")


                    # ====================================================
                    # MAIN PREDICTION
                    # ====================================================

                    st.markdown("""
                    <div class="section-heading">Analysis results</div>
                    <div class="section-subtitle">
                        Your plant image has been processed successfully.
                    </div>
                    """, unsafe_allow_html=True)

                    result_col, confidence_col = st.columns(
                        [1.25, 1]
                    )

                    with result_col:

                        st.markdown(f"""
                        <div class="prediction-card {result_class}">

                            <div class="panel-label">
                                {result_status}
                            </div>

                            <div style="font-size:32px;">
                                {result_icon}
                            </div>

                            <div class="prediction-name">
                                {display_name}
                            </div>

                            <div style="color:#718077;font-size:12px;">
                                Predicted category
                            </div>

                        </div>
                        """, unsafe_allow_html=True)


                    with confidence_col:

                        st.markdown(f"""
                        <div class="panel">

                            <div class="panel-label">
                                Model confidence
                            </div>

                            <div class="confidence-number">
                                {confidence * 100:.2f}%
                            </div>

                            <div class="confidence-track">
                                <div class="confidence-fill"
                                    style="width:{confidence * 100:.2f}%">
                                </div>
                            </div>

                            <div class="panel-text" style="margin-top:18px;">
                                Confidence represents the model's output score,
                                not a guarantee of diagnostic correctness.
                            </div>

                        </div>
                        """, unsafe_allow_html=True)


                    if confidence < 0.60:

                        st.warning(
                            "Low model confidence. Please seek an expert assessment."
                        )

                    elif confidence < 0.80:

                        st.info(
                            "Moderate model confidence. Verify the result before taking action."
                        )

                    else:

                        st.success(
                            "The model has high confidence in this prediction. "
                            "This is not a confirmed diagnosis."
                        )


                    # ====================================================
                    # TOP 3 PREDICTIONS
                    # ====================================================

                    st.markdown("""
                    <div class="section-heading">Prediction breakdown</div>
                    <div class="section-subtitle">
                        The three categories receiving the highest model scores.
                    </div>
                    """, unsafe_allow_html=True)

                    top_col, details_col = st.columns(
                        [1, 1],
                        gap="large"
                    )

                    with top_col:

                        st.markdown("""
                        <div class="panel">
                            <div class="panel-label">
                                Top 3 model predictions
                            </div>
                            <div class="panel-title">
                                Prediction scores
                            </div>
                        """, unsafe_allow_html=True)

                        for rank, index in enumerate(
                            top_indices,
                            start=1
                        ):

                            label = disease_info[
                                index_to_class[int(index)]
                            ]["display_name"]

                            render_prediction_bar(
                                label,
                                predictions[index],
                                rank
                            )

                        st.markdown(
                            "</div>",
                            unsafe_allow_html=True
                        )


                    # ====================================================
                    # DISEASE INFORMATION
                    # ====================================================

                    with details_col:

                        st.markdown(f"""
                        <div class="panel">

                            <div class="panel-label">
                                About this prediction
                            </div>

                            <div class="panel-title">
                                🌿 {display_name}
                            </div>

                            <div class="panel-text">
                                {info["description"]}
                            </div>

                        </div>
                        """, unsafe_allow_html=True)

                        st.markdown(f"""
                        <div style="
                            background:#EDF5EE;
                            border:1px solid #DCEADD;
                            border-radius:18px;
                            padding:23px;
                            margin-top:14px;">

                            <div style="
                                color:#287A50;
                                font-size:11px;
                                font-weight:700;
                                letter-spacing:1.3px;
                                margin-bottom:10px;">

                                GENERAL RECOMMENDATION

                            </div>

                            <div style="
                                color:#294C36;
                                font-size:13px;
                                line-height:1.75;">

                                {info["recommendation"]}

                            </div>

                        </div>
                        """, unsafe_allow_html=True)


                    # ====================================================
                    # GRAD-CAM
                    # ====================================================

                    st.markdown("---")

                    st.markdown("""
                    <div class="section-heading">
                        Visual AI explanation
                    </div>

                    <div class="section-subtitle">
                        Grad-CAM highlights image regions that influence
                        the model's prediction.
                    </div>
                    """, unsafe_allow_html=True)

                    heatmap = generate_gradcam(
                        image_array,
                        predicted_index
                    )

                    heatmap_resized = cv2.resize(
                        heatmap,
                        (224, 224)
                    )

                    heatmap_uint8 = np.uint8(
                        255 * heatmap_resized
                    )

                    heatmap_colored = cv2.applyColorMap(
                        heatmap_uint8,
                        cv2.COLORMAP_JET
                    )

                    heatmap_colored = cv2.cvtColor(
                        heatmap_colored,
                        cv2.COLOR_BGR2RGB
                    )

                    original_image = np.uint8(
                        np.clip(image_array, 0, 1) * 255
                    )

                    overlay = cv2.addWeighted(
                        original_image,
                        0.6,
                        heatmap_colored,
                        0.4,
                        0
                    )

                    grad_col1, grad_col2 = st.columns(
                        2,
                        gap="large"
                    )

                    with grad_col1:

                        st.markdown("""
                        <div class="panel">
                            <div class="panel-label">
                                Visualization 01
                            </div>
                            <div class="panel-title">
                                Grad-CAM heatmap
                            </div>
                        """, unsafe_allow_html=True)

                        st.image(
                            heatmap_resized,
                            width="stretch",
                            clamp=True
                        )

                        st.markdown(
                            "</div>",
                            unsafe_allow_html=True
                        )


                    with grad_col2:

                        st.markdown("""
                        <div class="panel">
                            <div class="panel-label">
                                Visualization 02
                            </div>
                            <div class="panel-title">
                                Image overlay
                            </div>
                        """, unsafe_allow_html=True)

                        st.image(
                            overlay,
                            width="stretch"
                        )

                        st.markdown(
                            "</div>",
                            unsafe_allow_html=True
                        )

                    st.caption(
                        "Grad-CAM is an explainability visualization. "
                        "Highlighted regions indicate areas influencing the prediction; "
                        "they do not confirm disease presence or location."
                    )


                except Exception as error:

                    st.error(
                        f"Analysis failed: {error}"
                    )


    # ========================================================
    # FOOTER
    # ========================================================

    st.markdown("""
    <div class="footer">

        <div style="
            font-family:'Manrope',sans-serif;
            color:#153D2B;
            font-size:16px;
            font-weight:800;
            margin-bottom:6px;">

            🌿 Flora AI

        </div>

        Plant Health Intelligence · Fine-Tuned EfficientNetB0

        <br>

        15 Categories · Test Accuracy 95.57%

        <br><br>

        AI-generated predictions are for educational purposes and
        should not replace professional agricultural diagnosis.

    </div>
    """, unsafe_allow_html=True)
