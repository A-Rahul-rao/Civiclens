
import streamlit as st
import cv2
import numpy as np
import pandas as pd

from PIL import Image
from datetime import datetime

from backend.detector import detect_road_damage, MODEL_PATH


# ============================================================
# CIVICLENS | ROAD INTELLIGENCE PLATFORM
# Prototype 0.4
# ============================================================

st.set_page_config(
    page_title="CivicLens | AI Command Centre",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# SESSION STATE
# ============================================================

if "analysis_count" not in st.session_state:
    st.session_state.analysis_count = 0

if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None


# ============================================================
# SYSTEM CONFIGURATION
# ============================================================

MODEL_AVAILABLE = MODEL_PATH.is_file()

CLASS_NAMES = {
    0: "Longitudinal Crack",
    1: "Transverse Crack",
    2: "Alligator Crack",
    3: "Pothole"
}


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Mono:wght@400;700&display=swap');

.stApp {
    background:
        radial-gradient(ellipse at 80% 0%, #102a43 0%, transparent 38%),
        #080e19;
    color: #e2eaf5;
    font-family: 'Inter', sans-serif;
}

[data-testid="stHeader"] {
    background: rgba(8, 14, 25, 0.95);
}

[data-testid="stSidebar"] {
    background: #0b1422;
    border-right: 1px solid #20354b;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1, h2, h3 {
    color: #f0f7ff !important;
    letter-spacing: -0.5px;
}

p, label, li {
    color: #b7c8dc;
}

.hero {
    background: linear-gradient(
        110deg,
        #10233c,
        #0c3945 70%,
        #104b4d
    );
    border: 1px solid #226078;
    border-radius: 18px;
    padding: 30px;
    margin-bottom: 25px;
}

.eyebrow {
    font-family: 'Space Mono', monospace;
    color: #67e8f9;
    font-size: 11px;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

.hero-title {
    font-size: 38px;
    font-weight: 800;
    color: #f0f7ff;
    margin-bottom: 12px;
}

.panel {
    background: #101d2e;
    border: 1px solid #263d57;
    border-radius: 14px;
    padding: 22px;
    margin-bottom: 12px;
}

.panel-label {
    color: #8eb4dc;
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    letter-spacing: 1.5px;
    margin-bottom: 12px;
}

.panel-value {
    color: #67e8f9;
    font-size: 25px;
    font-weight: 800;
}

.panel-note {
    color: #8ba5c2;
    font-size: 12px;
    margin-top: 8px;
}

.section-heading {
    font-family: 'Space Mono', monospace;
    color: #67e8f9;
    font-size: 11px;
    letter-spacing: 2px;
    margin-top: 25px;
    margin-bottom: 8px;
}

.status-pill {
    display: inline-block;
    padding: 8px 14px;
    border: 1px solid #087f75;
    border-radius: 30px;
    color: #5eead4;
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    margin-top: 15px;
}

div.stButton > button {
    background: linear-gradient(90deg, #087f8c, #0da99c);
    color: white;
    border: 1px solid #20c9c0;
    border-radius: 9px;
    font-weight: 700;
    min-height: 45px;
}

div.stButton > button:hover {
    border-color: #67e8f9;
    color: white;
}

div[data-testid="stMetric"] {
    background: #101d2e;
    border: 1px solid #263d57;
    border-radius: 12px;
    padding: 16px;
}

hr {
    border-color: #263d57;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# REUSABLE UI FUNCTIONS
# ============================================================

def hero(eyebrow, title, description, status):
    st.markdown(f"""
    <div class="hero">
        <div class="eyebrow">{eyebrow}</div>
        <div class="hero-title">{title}</div>
        <p>{description}</p>
        <span class="status-pill">● {status}</span>
    </div>
    """, unsafe_allow_html=True)


def section_heading(number, title):
    st.markdown(
        f'<div class="section-heading">{number}</div>',
        unsafe_allow_html=True
    )
    st.subheader(title)


def panel(label, value, note):
    st.markdown(f"""
    <div class="panel">
        <div class="panel-label">{label}</div>
        <div class="panel-value">{value}</div>
        <div class="panel-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("## 🛣️ CivicLens")

    st.markdown(
        '<div class="eyebrow">ROAD INTELLIGENCE SYSTEM</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### COMMAND NAVIGATION")

    page = st.radio(
        "Navigation",
        [
            "Mission Control",
            "Image Analysis",
            "System Information"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### SYSTEM TELEMETRY")

    st.success("APPLICATION ONLINE")

    if MODEL_AVAILABLE:
        st.success("YOLO MODEL AVAILABLE")
    else:
        st.warning("YOLO MODEL NOT CONNECTED")

    st.caption("Processing engine: OpenCV")
    st.caption("AI framework: Ultralytics YOLO")
    st.caption("Interface: Streamlit")
    st.caption("Runtime: Python 3.11")

    st.divider()

    st.markdown("### SESSION DATA")

    st.metric(
        "Images analysed",
        st.session_state.analysis_count
    )

    st.caption("CIVICLENS // PROTOTYPE 0.4")


# ============================================================
# MISSION CONTROL
# ============================================================

if page == "Mission Control":

    hero(
        "CIVIC INFRASTRUCTURE // COMMAND CENTRE",
        "Road Intelligence System",
        "A computer vision platform for analysing road surfaces "
        "and developing automated road damage detection.",
        "SYSTEM OPERATIONAL"
    )

    a, b, c, d = st.columns(4)

    with a:
        panel(
            "DETECTION CLASSES",
            "04",
            "Configured categories"
        )

    with b:
        panel(
            "IMAGES ANALYSED",
            str(st.session_state.analysis_count),
            "Current application session"
        )

    with c:
        panel(
            "VISION ENGINE",
            "OpenCV",
            "Image processing"
        )

    with d:
        panel(
            "AI INFERENCE",
            "ONLINE" if MODEL_AVAILABLE else "PENDING",
            "YOLO model status"
        )

    section_heading("01 // OPERATIONS", "Analysis Workspace")

    left, right = st.columns(2)

    with left:
        panel(
            "PRIMARY FUNCTION",
            "Road Image Analysis",
            "Upload road photographs and inspect their "
            "visual characteristics."
        )

    with right:
        panel(
            "DETECTION MODEL",
            "READY" if MODEL_AVAILABLE else "PENDING",
            str(MODEL_PATH)
        )

    section_heading("02 // DETECTION CLASSES", "Supported Road Damage")

    class_columns = st.columns(4)

    for column, name in zip(
        class_columns,
        [
            "Longitudinal Crack",
            "Transverse Crack",
            "Alligator Crack",
            "Pothole"
        ]
    ):
        with column:
            panel("DAMAGE CATEGORY", name, "YOLO detection class")


# ============================================================
# IMAGE ANALYSIS
# ============================================================

elif page == "Image Analysis":

    hero(
        "COMPUTER VISION // IMAGE PROCESSING",
        "Image Analysis Lab",
        "Upload a road photograph to perform image analysis "
        "and AI-based road damage detection.",
        "PROCESSING ENGINE READY"
    )

    section_heading("01 // INPUT", "Upload Road Photograph")

    uploaded_file = st.file_uploader(
        "Select a road photograph",
        type=["jpg", "jpeg", "jfif", "png"]
    )

    if uploaded_file is not None:

        try:
            image = Image.open(uploaded_file).convert("RGB")
            image_array = np.array(image)

        except Exception as error:
            st.error(f"Unable to read image: {error}")
            st.stop()

        st.success("Image received successfully.")

        original_col, info_col = st.columns([1.4, 1])

        with original_col:
            st.markdown("#### SOURCE IMAGE")
            st.image(image, use_container_width=True)

        with info_col:

            st.markdown("#### IMAGE TELEMETRY")

            st.metric("Image width", f"{image.width} px")
            st.metric("Image height", f"{image.height} px")

            st.metric(
                "Image resolution",
                f"{image.width * image.height:,} px"
            )

            st.metric(
                "File size",
                f"{uploaded_file.size / (1024 * 1024):.2f} MB"
            )

        st.divider()

        if st.button(
            "▶ EXECUTE CIVICLENS ANALYSIS",
            use_container_width=True
        ):

            with st.spinner("Processing road photograph..."):

                # --------------------------------------------
                # OPENCV IMAGE PROCESSING
                # --------------------------------------------

                gray = cv2.cvtColor(
                    image_array,
                    cv2.COLOR_RGB2GRAY
                )

                edges = cv2.Canny(
                    gray,
                    100,
                    200
                )

                edge_pixels = int(np.count_nonzero(edges))
                total_pixels = edges.size

                edge_ratio = (
                    edge_pixels / total_pixels
                ) * 100

                mean_brightness = float(np.mean(gray))
                contrast = float(np.std(gray))

                histogram, bins = np.histogram(
                    gray,
                    bins=32,
                    range=(0, 256)
                )

                histogram_df = pd.DataFrame({
                    "Intensity": bins[:-1],
                    "Pixel count": histogram
                })

                # --------------------------------------------
                # YOLO AI INFERENCE
                # --------------------------------------------

                annotated_image = None
                detections = []
                ai_status = "MODEL_NOT_AVAILABLE"
                ai_error = None

                if MODEL_AVAILABLE:

                    try:
                        annotated_image, detections = (
                            detect_road_damage(
                                image,
                                confidence=0.25,
                                image_size=640
                            )
                        )

                        ai_status = "SUCCESS"

                    except Exception as error:
                        ai_status = "ERROR"
                        ai_error = str(error)

                # --------------------------------------------
                # SAVE SESSION RESULTS
                # --------------------------------------------

                st.session_state.analysis_count += 1

                st.session_state.last_analysis = {
                    "edge_ratio": edge_ratio,
                    "brightness": mean_brightness,
                    "contrast": contrast,
                    "ai_status": ai_status,
                    "detections": detections
                }

            # =================================================
            # OPENCV RESULTS
            # =================================================

            st.success("Image processing completed.")

            section_heading(
                "02 // COMPUTER VISION",
                "Image Processing Results"
            )

            r1, r2, r3 = st.columns(3)

            r1.metric(
                "Edge pixel ratio",
                f"{edge_ratio:.2f}%"
            )

            r2.metric(
                "Mean brightness",
                f"{mean_brightness:.1f}/255"
            )

            r3.metric(
                "Grayscale contrast",
                f"{contrast:.1f}"
            )

            st.caption(
                "These are image-level measurements, not "
                "road damage severity measurements."
            )

            visual_col, edge_col = st.columns(2)

            with visual_col:
                st.markdown("#### ORIGINAL IMAGE")
                st.image(image, use_container_width=True)

            with edge_col:
                st.markdown("#### CANNY EDGE MAP")
                st.image(
                    edges,
                    use_container_width=True,
                    clamp=True
                )

            section_heading(
                "03 // SIGNAL ANALYSIS",
                "Image Intensity Distribution"
            )

            st.line_chart(
                histogram_df,
                x="Intensity",
                y="Pixel count",
                height=260
            )

            # =================================================
            # YOLO RESULTS
            # =================================================

            section_heading(
                "04 // AI INFERENCE",
                "Road Damage Detection"
            )

            if ai_status == "SUCCESS":

                st.success("YOLO inference completed successfully.")

                st.metric(
                    "Total detections",
                    len(detections)
                )

                if detections:

                    detection_df = pd.DataFrame([
                        {
                            "Damage class": item["class_name"],
                            "Confidence": (
                                f'{item["confidence"]:.1%}'
                            ),
                            "Bounding box": (
                                f'{item["bounding_box"]["x1"]}, '
                                f'{item["bounding_box"]["y1"]}, '
                                f'{item["bounding_box"]["x2"]}, '
                                f'{item["bounding_box"]["y2"]}'
                            )
                        }
                        for item in detections
                    ])

                    st.markdown("#### DETECTION REPORT")

                    st.dataframe(
                        detection_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.markdown("#### YOLO DETECTION OUTPUT")

                    st.image(
                        annotated_image,
                        use_container_width=True
                    )

                    class_counts = (
                        pd.Series(
                            [
                                item["class_name"]
                                for item in detections
                            ]
                        )
                        .value_counts()
                        .rename_axis("Damage class")
                        .reset_index(name="Detections")
                    )

                    st.markdown("#### DAMAGE CLASS DISTRIBUTION")

                    st.bar_chart(
                        class_counts,
                        x="Damage class",
                        y="Detections"
                    )

                else:
                    st.info("No road damage objects detected.")

            elif ai_status == "MODEL_NOT_AVAILABLE":

                st.warning(
                    "YOLO model weights are not available on this "
                    "computer. OpenCV analysis completed successfully. "
                    "AI inference is awaiting model transfer."
                )

            else:

                st.error("YOLO inference failed.")
                st.code(ai_error)

    else:

        st.info(
            "Waiting for input image. Upload a road photograph "
            "to begin analysis."
        )

        panel(
            "SUPPORTED INPUT FORMATS",
            "JPG / JPEG / PNG",
            "Image processing begins after user confirmation."
        )


# ============================================================
# SYSTEM INFORMATION
# ============================================================

elif page == "System Information":

    hero(
        "SYSTEM ARCHITECTURE // PROJECT DOCUMENTATION",
        "CivicLens Technical Centre",
        "Project architecture, development status and technical stack.",
        "DOCUMENTATION"
    )

    section_heading("01 // ARCHITECTURE", "Technology Stack")

    stack = pd.DataFrame([
        ["Programming language", "Python 3.11", "Active"],
        ["Web framework", "Streamlit", "Active"],
        ["Computer vision", "OpenCV", "Active"],
        ["Numerical processing", "NumPy", "Active"],
        ["Image handling", "Pillow", "Active"],
        ["Data analysis", "Pandas", "Active"],
        [
            "AI detection model",
            "Ultralytics YOLO",
            "Available" if MODEL_AVAILABLE else "Awaiting weights"
        ]
    ], columns=["Component", "Technology", "Status"])

    st.dataframe(
        stack,
        use_container_width=True,
        hide_index=True
    )

    section_heading("02 // DEVELOPMENT", "Project Roadmap")

    roadmap = [
        ("01", "Dataset preparation", "Home PC development"),
        ("02", "YOLO model training", "Home PC development"),
        ("03", "Streamlit interface", "Operational"),
        ("04", "Image processing", "Operational"),
        (
            "05",
            "YOLO model integration",
            "Available" if MODEL_AVAILABLE else "Pending model transfer"
        ),
        ("06", "Bounding-box visualisation", "Pending testing"),
        ("07", "Detection report generation", "Pending testing")
    ]

    for number, task, status in roadmap:

        st.markdown(f"""
        <div class="panel">
            <b style="color:#67e8f9;">{number}</b>
            &nbsp;&nbsp; <b>{task}</b>
            <span style="float:right;color:#8eb4dc;">
                {status}
            </span>
        </div>
        """, unsafe_allow_html=True)

    section_heading("03 // RESEARCH", "Detection Class Definitions")

    definitions = [
        (
            "Longitudinal Crack",
            "Cracking that generally follows the direction of the road."
        ),
        (
            "Transverse Crack",
            "Cracking that generally runs across the road."
        ),
        (
            "Alligator Crack",
            "Interconnected cracks forming a fatigue-like pattern."
        ),
        (
            "Pothole",
            "A localized depression or cavity in the road surface."
        )
    ]

    for name, description in definitions:

        st.markdown(f"**{name}:** {description}")

    st.divider()

    st.caption(
        "CIVICLENS // ROAD INTELLIGENCE PLATFORM // "
        f"Prototype 0.4 // {datetime.now().strftime('%d %B %Y')}"
    )


# ============================================================
# END OF APPLICATION
# ============================================================
