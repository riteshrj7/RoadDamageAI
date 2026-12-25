
import io
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageEnhance
from ultralytics import YOLO


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"
VALIDATION_IMAGES = ROOT / "data" / "yolo" / "images" / "val"

CLASS_NAMES = {
    0: "Longitudinal Crack",
    1: "Transverse Crack",
    2: "Alligator Crack",
    3: "Pothole",
}

CLASS_COLORS = {
    0: (0, 220, 255),
    1: (255, 170, 0),
    2: (100, 255, 100),
    3: (255, 80, 130),
}


# ============================================================
# 2. PAGE SETTINGS
# ============================================================

st.set_page_config(
    page_title="RoadDamageAI",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================

# ============================================================
# 3. CUSTOM CSS - ROAD DAMAGE AI PROFESSIONAL DARK THEME
# ============================================================

st.markdown(
    """
    <style>

    /* =================================
       MAIN APPLICATION
    ================================= */

    .stApp {
        background: #080E1C !important;
        color: #F8FAFC !important;
    }

    [data-testid="stAppViewContainer"] {
        background: #080E1C !important;
    }

    [data-testid="stMain"] {
        background: #080E1C !important;
    }

    /* =================================
       GLOBAL TEXT
    ================================= */

    .stApp p,
    .stApp span,
    .stApp label,
    .stApp li {
        color: #E2E8F0;
    }

    h1, h2, h3, h4, h5, h6 {
        color: #FFFFFF !important;
        font-weight: 750 !important;
    }

    [data-testid="stMarkdownContainer"] p {
        color: #E2E8F0 !important;
    }

    [data-testid="stCaptionContainer"] p {
        color: #B8C7DA !important;
    }

    /* =================================
       SIDEBAR
    ================================= */

    [data-testid="stSidebar"] {
        background: #111B30 !important;
        border-right: 1px solid #334155 !important;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #FFFFFF !important;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label {
        color: #F1F5F9 !important;
    }

    [data-testid="stSidebar"] code {
        background: #334B6B !important;
        color: #FFFFFF !important;
        border-radius: 5px;
        padding: 4px 8px;
    }

    /* =================================
       HERO SECTION
    ================================= */

    .hero {
        padding: 32px;
        border-radius: 18px;
        background: linear-gradient(
            120deg,
            #173B70,
            #142B49,
            #12434B
        ) !important;
        border: 1px solid #3B82F6;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: #FFFFFF !important;
        font-size: 40px !important;
        font-weight: 800 !important;
    }

    .hero p {
        color: #E2EEFF !important;
        font-size: 17px !important;
        line-height: 1.7;
    }

    /* =================================
       SECTION TITLES
    ================================= */

    .section-title {
        color: #FFFFFF !important;
        font-size: 23px;
        font-weight: 800;
        margin-top: 22px;
        margin-bottom: 14px;
    }

    /* =================================
       CUSTOM INFORMATION BOXES
    ================================= */

    .info-box {
        background: #172943 !important;
        color: #FFFFFF !important;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #60A5FA !important;
        line-height: 1.8;
    }

    .info-box *,
    .info-box p,
    .info-box b,
    .info-box span {
        color: #FFFFFF !important;
    }

    /* =================================
       STREAMLIT INFO / WARNING / SUCCESS
    ================================= */

    [data-testid="stAlert"] {
        background: #172943 !important;
        background-color: #172943 !important;
        border: 1px solid #60A5FA !important;
        border-radius: 12px !important;
    }

    [data-testid="stAlert"] > div {
        background: transparent !important;
    }

    [data-testid="stAlert"] [data-testid="stMarkdownContainer"],
    [data-testid="stAlert"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span,
    [data-testid="stAlert"] strong {
        color: #FFFFFF !important;
        opacity: 1 !important;
    }

    /* Sidebar information boxes */
    [data-testid="stSidebar"] [data-testid="stAlert"] {
        background: #1E3554 !important;
        border: 1px solid #60A5FA !important;
    }

    [data-testid="stSidebar"] [data-testid="stAlert"] * {
        color: #FFFFFF !important;
        opacity: 1 !important;
    }

    /* =================================
       IMAGE UPLOADER
    ================================= */

    [data-testid="stFileUploader"] {
        background: transparent !important;
    }

    [data-testid="stFileUploaderDropzone"] {
        background: #172943 !important;
        background-color: #172943 !important;
        border: 2px dashed #60A5FA !important;
        border-radius: 12px !important;
    }

    [data-testid="stFileUploaderDropzone"] * {
        color: #FFFFFF !important;
    }

    [data-testid="stFileUploaderDropzone"] button {
        background: #2563EB !important;
        color: #FFFFFF !important;
        border: 1px solid #60A5FA !important;
        border-radius: 8px !important;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] {
        color: #FFFFFF !important;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] span,
    [data-testid="stFileUploaderDropzoneInstructions"] small {
        color: #E2E8F0 !important;
    }

    /* =================================
       METRIC CARDS
    ================================= */

    div[data-testid="stMetric"] {
        background: #172943 !important;
        padding: 18px;
        border-radius: 13px;
        border: 1px solid #385577 !important;
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] * {
        color: #CBD5E1 !important;
    }

    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] * {
        color: #FFFFFF !important;
        font-weight: 800 !important;
    }

    /* =================================
       INPUTS AND SELECT BOXES
    ================================= */

    [data-testid="stWidgetLabel"] p {
        color: #F1F5F9 !important;
        font-weight: 650 !important;
    }

    .stApp input,
    .stApp textarea {
        background: #FFFFFF !important;
        color: #111827 !important;
        border-radius: 7px !important;
    }

    [data-baseweb="select"] > div {
        background: #FFFFFF !important;
        color: #111827 !important;
    }

    [data-baseweb="select"] * {
        color: #111827 !important;
    }

    /* =================================
       SLIDERS
    ================================= */

    [data-testid="stSlider"] {
        color: #FFFFFF !important;
    }

    [data-testid="stSlider"] label {
        color: #F1F5F9 !important;
    }

    /* =================================
       RADIO BUTTONS AND CHECKBOXES
    ================================= */

    [data-testid="stRadio"] label,
    [data-testid="stCheckbox"] label {
        color: #F1F5F9 !important;
    }

    /* =================================
       BUTTONS
    ================================= */

    .stButton > button {
        background: #2563EB !important;
        color: #FFFFFF !important;
        border: 1px solid #60A5FA !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        padding: 10px 16px !important;
    }

    .stButton > button:hover {
        background: #1D4ED8 !important;
        border-color: #93C5FD !important;
        color: #FFFFFF !important;
    }

    .stDownloadButton > button {
        background: #0F766E !important;
        color: #FFFFFF !important;
        border: 1px solid #2DD4BF !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
    }

    /* =================================
       DATAFRAME AND TABLES
    ================================= */

    [data-testid="stDataFrame"] {
        border: 1px solid #475569 !important;
        border-radius: 10px !important;
    }

    /* =================================
       DIVIDERS AND FOOTER
    ================================= */

    hr {
        border-color: #475569 !important;
    }

    .stApp footer {
        color: #CBD5E1 !important;
    }

    /* =================================
       LINKS
    ================================= */

    .stApp a {
        color: #60A5FA !important;
    }

    .stApp a:hover {
        color: #93C5FD !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)



# ============================================================
# 4. FIND AVAILABLE TRAINED MODELS
# ============================================================

def available_models():
    models = {}

    # New YOLO11s International model
    new_model = ROOT / "models" / "best.pt"

    if new_model.exists():
        models["YOLO11s International (80 Epochs)"] = new_model

    # Existing models
    if RUNS_DIR.exists():
        for weight_path in RUNS_DIR.rglob("weights/best.pt"):
            relative_name = str(
                weight_path.parent.parent.relative_to(RUNS_DIR)
            )
            models[relative_name] = weight_path

    return models


@st.cache_resource(show_spinner="Loading YOLO model...")
def load_model(weight_path):
    """Load and cache a trained YOLO model."""
    return YOLO(str(weight_path))


# ============================================================
# 5. IMAGE PROCESSING
# ============================================================

def enhance_road_image(image, contrast=1.35, sharpness=1.5):
    """
    Enhance image contrast and sharpness.

    This can make faint cracks more visible, but it may also
    increase noise or create false detections.
    """
    enhanced = ImageEnhance.Contrast(image).enhance(contrast)
    enhanced = ImageEnhance.Sharpness(enhanced).enhance(sharpness)

    return enhanced


def draw_detections(image, detections):
    """
    Draw bounding boxes and labels using OpenCV.
    """
    result = np.array(image.convert("RGB")).copy()

    for detection in detections:
        class_id = detection["class_id"]
        confidence = detection["confidence"]

        x1 = detection["x1"]
        y1 = detection["y1"]
        x2 = detection["x2"]
        y2 = detection["y2"]

        color = CLASS_COLORS.get(class_id, (255, 255, 255))

        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            color,
            3,
        )

        label = (
            f"{CLASS_NAMES.get(class_id, 'Unknown')} "
            f"{confidence:.2f}"
        )

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness = 2

        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            thickness,
        )

        label_top = max(0, y1 - text_height - baseline - 10)

        cv2.rectangle(
            result,
            (x1, label_top),
            (x1 + text_width + 12, label_top + text_height + baseline + 10),
            color,
            -1,
        )

        cv2.putText(
            result,
            label,
            (x1 + 6, label_top + text_height + 4),
            font,
            font_scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )

    return Image.fromarray(result)


def extract_detections(result):
    """
    Convert YOLO results into a list of dictionaries.
    """
    detections = []

    if result.boxes is None:
        return detections

    for box in result.boxes:
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())

        x1, y1, x2, y2 = [
            int(round(value))
            for value in box.xyxy[0].tolist()
        ]

        detections.append(
            {
                "class_id": class_id,
                "damage_type": CLASS_NAMES.get(
                    class_id,
                    f"Class {class_id}",
                ),
                "confidence": confidence,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            }
        )

    return detections


def run_detection(
    model,
    image,
    confidence,
    image_size,
    use_tta,
):
    """
    Run YOLO inference.

    TTA = Test-Time Augmentation.
    It may improve recall but will be slower.
    """
    device = 0 if torch.cuda.is_available() else "cpu"

    start_time = time.perf_counter()

    results = model.predict(
    source=np.asarray(image),
    conf=confidence,
    imgsz=image_size,
    iou=0.45,
    augment=use_tta,
    verbose=False,
    device=0 if model.device.type == "cuda" else "cpu",
    )
    elapsed = time.perf_counter() - start_time

    detections = extract_detections(results[0])

    return detections, elapsed


def image_to_png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


# ============================================================
# 6. SIDEBAR
# ============================================================

st.sidebar.title("⚙️ Detection Settings")

models = available_models()

if not models:
    st.error(
        "No trained model found. Expected a file such as "
        "`runs/yolo11n_exp2/weights/best.pt`."
    )
    st.stop()

model_names = list(models.keys())

preferred_model = (
    "YOLO11s International (80 Epochs)"
    if "YOLO11s International (80 Epochs)" in model_names
    else model_names[0]
)

selected_model_name = st.sidebar.selectbox(
    "Choose Trained Model",
    options=model_names,
    index=model_names.index(preferred_model),
)

selected_model_path = models[selected_model_name]

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.01,
    max_value=0.90,
    value=0.10,
    step=0.01,
    help=(
        "Lower values may detect more cracks, "
        "but can also create more false positives."
    ),
)

image_size = st.sidebar.select_slider(
    "Detection Image Resolution",
    options=[416, 512, 640, 768, 960],
    value=960,
    help=(
        "Higher resolution can help detect thin cracks, "
        "but uses more GPU memory and takes longer."
    ),
)

use_tta = st.sidebar.checkbox(
    "Enable Test-Time Augmentation",
    value=True,
    help=(
        "Runs additional augmented inference to potentially "
        "improve detection. Slower than normal inference."
    ),
)

use_enhancement = st.sidebar.checkbox(
    "Enhance Image Before Detection",
    value=False,
    help=(
        "Boosts contrast and sharpness. Try enabling this "
        "when cracks are faint."
    ),
)

st.sidebar.divider()

st.sidebar.markdown("### Model Information")
st.sidebar.write(f"**Selected:** `{selected_model_name}`")
st.sidebar.write(
    f"**Device:** {'NVIDIA GPU (CUDA)' if torch.cuda.is_available() else 'CPU'}"
)

st.sidebar.info(
    "For missed cracks, start with confidence 0.10, "
    "resolution 960 and TTA enabled. "
    "If needed, try confidence 0.05."
)


# ============================================================
# 7. HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <h1>🛣️ RoadDamageAI</h1>
        <p>
            AI-powered road damage detection using YOLO11.
            Identify longitudinal cracks, transverse cracks,
            alligator cracks, and potholes from road images.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 8. IMAGE INPUT
# ============================================================

st.markdown(
    '<div class="section-title">📷 Select Road Image</div>',
    unsafe_allow_html=True,
)

input_method = st.radio(
    "Image Source",
    ["Upload Your Image", "Use Validation Sample"],
    horizontal=True,
)

image = None
image_name = "road_image"

if input_method == "Upload Your Image":
    uploaded_file = st.file_uploader(
        "Upload a road image",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            image_name = Path(uploaded_file.name).stem
        except Exception as error:
            st.error(f"Could not open image: {error}")

else:
    if VALIDATION_IMAGES.exists():
        sample_images = sorted(
            [
                path
                for path in VALIDATION_IMAGES.iterdir()
                if path.suffix.lower()
                in {".jpg", ".jpeg", ".png", ".webp"}
            ]
        )

        if sample_images:
            selected_sample = st.selectbox(
                "Choose Validation Image",
                options=sample_images,
                format_func=lambda path: path.name,
            )

            image = Image.open(selected_sample).convert("RGB")
            image_name = selected_sample.stem

        else:
            st.warning("No validation images found.")
    else:
        st.warning("Validation image folder does not exist.")


# ============================================================
# 9. SHOW INPUT IMAGE
# ============================================================

if image is not None:

    st.markdown(
        '<div class="section-title">🖼️ Image Preview</div>',
        unsafe_allow_html=True,
    )

    preview_col1, preview_col2 = st.columns([2, 1])

    with preview_col1:
        st.image(
            image,
            caption="Original Road Image",
            use_container_width=True,
        )

    with preview_col2:
        st.markdown(
            '<div class="info-box">'
            f"<b>Image Name:</b> {image_name}<br>"
            f"<b>Width:</b> {image.width} pixels<br>"
            f"<b>Height:</b> {image.height} pixels<br>"
            f"<b>Confidence:</b> {confidence:.2f}<br>"
            f"<b>Resolution:</b> {image_size}<br>"
            f"<b>TTA:</b> {'Enabled' if use_tta else 'Disabled'}"
            "</div>",
            unsafe_allow_html=True,
        )

    analyze_clicked = st.button(
        "🔍 Analyze Road Image",
        type="primary",
        use_container_width=True,
    )

    # ========================================================
    # 10. RUN MODEL
    # ========================================================

    if analyze_clicked:

        try:
            model = load_model(str(selected_model_path))

            processed_image = image

            if use_enhancement:
                processed_image = enhance_road_image(image)

            with st.spinner(
                "Analyzing road image for cracks and potholes..."
            ):
                detections, inference_time = run_detection(
                    model=model,
                    image=processed_image,
                    confidence=confidence,
                    image_size=image_size,
                    use_tta=use_tta,
                )

            annotated_image = draw_detections(
                image,
                detections,
            )

            # ====================================================
            # 11. SUMMARY METRICS
            # ====================================================

            st.markdown(
                '<div class="section-title">📊 Detection Summary</div>',
                unsafe_allow_html=True,
            )

            total_detections = len(detections)

            unique_classes = len(
                set(d["class_id"] for d in detections)
            )

            average_confidence = (
                np.mean(
                    [d["confidence"] for d in detections]
                )
                if detections
                else 0.0
            )

            metric1, metric2, metric3, metric4 = st.columns(4)

            with metric1:
                st.metric(
                    "Damage Detections",
                    total_detections,
                )

            with metric2:
                st.metric(
                    "Damage Categories",
                    unique_classes,
                )

            with metric3:
                st.metric(
                    "Average Confidence",
                    f"{average_confidence * 100:.1f}%",
                )

            with metric4:
                st.metric(
                    "Processing Time",
                    f"{inference_time:.2f} sec",
                )

            # ====================================================
            # 12. IMAGE COMPARISON
            # ====================================================

            st.markdown(
                '<div class="section-title">🔎 Detection Results</div>',
                unsafe_allow_html=True,
            )

            result_col1, result_col2 = st.columns(2)

            with result_col1:
                st.image(
                    image,
                    caption="Original Image",
                    use_container_width=True,
                )

            with result_col2:
                st.image(
                    annotated_image,
                    caption="AI-Detected Road Damage",
                    use_container_width=True,
                )

            if use_enhancement:
                with st.expander("View Enhanced Image"):
                    st.image(
                        processed_image,
                        caption="Image Used for Detection",
                        use_container_width=True,
                    )

            # ====================================================
            # 13. DETECTION DETAILS
            # ====================================================

            if detections:

                st.success(
                    f"Detected {total_detections} possible "
                    "road damage region(s)."
                )

                dataframe = pd.DataFrame(detections)

                dataframe.insert(
                    0,
                    "Detection",
                    range(1, len(dataframe) + 1),
                )

                display_dataframe = dataframe[
                    [
                        "Detection",
                        "damage_type",
                        "confidence",
                        "x1",
                        "y1",
                        "x2",
                        "y2",
                    ]
                ].copy()

                display_dataframe["confidence"] = (
                    display_dataframe["confidence"] * 100
                ).round(2)

                display_dataframe = display_dataframe.rename(
                    columns={
                        "damage_type": "Damage Type",
                        "confidence": "Confidence (%)",
                        "x1": "X1",
                        "y1": "Y1",
                        "x2": "X2",
                        "y2": "Y2",
                    }
                )

                chart_col, table_col = st.columns([1, 2])

                with chart_col:
                    st.markdown("#### Damage Distribution")

                    counts = (
                        dataframe["damage_type"]
                        .value_counts()
                        .rename_axis("Damage Type")
                        .to_frame("Count")
                    )

                    st.bar_chart(counts)

                with table_col:
                    st.markdown("#### Detected Damage Records")

                    st.dataframe(
                        display_dataframe,
                        use_container_width=True,
                        hide_index=True,
                    )

            else:
                st.warning(
                    "No damage was detected with the current settings. "
                    "This does not prove that the road has no damage."
                )

                st.info(
                    "Try lowering confidence to 0.05, "
                    "keeping resolution at 960, and testing "
                    "Image Enhancement. If the crack is still "
                    "missed, the model likely needs improved training."
                )

            # ====================================================
            # 14. DOWNLOAD RESULTS
            # ====================================================

            st.markdown(
                '<div class="section-title">⬇️ Download Results</div>',
                unsafe_allow_html=True,
            )

            download_col1, download_col2 = st.columns(2)

            with download_col1:
                st.download_button(
                    label="Download Annotated Image",
                    data=image_to_png_bytes(annotated_image),
                    file_name=f"{image_name}_detections.png",
                    mime="image/png",
                    use_container_width=True,
                )

            with download_col2:
                csv_data = pd.DataFrame(
                    detections,
                    columns=[
                        "class_id",
                        "damage_type",
                        "confidence",
                        "x1",
                        "y1",
                        "x2",
                        "y2",
                    ],
                ).to_csv(index=False)

                st.download_button(
                    label="Download Detection CSV",
                    data=csv_data,
                    file_name=f"{image_name}_detections.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            st.caption(
                "These are model predictions, not verified ground truth. "
                "Low-confidence detections may be incorrect."
            )

        except torch.cuda.OutOfMemoryError:
            st.error(
                "GPU memory is insufficient for these settings. "
                "Reduce image resolution to 640 or 768, "
                "or disable Test-Time Augmentation."
            )

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as error:
            st.error(f"Detection failed: {error}")

else:
    st.info(
        "Upload a road image or choose a validation sample "
        "to begin detection."
    )


# ============================================================
# 15. FOOTER
# ============================================================

st.divider()

st.caption(
    "RoadDamageAI | B.Tech Final Year Project | "
    "YOLO11-Based Road Damage Detection"
)
