
import streamlit as st
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from datetime import datetime

# =========================================================
# CIVICLENS | FUTURISTIC ROAD INTELLIGENCE DASHBOARD
# =========================================================

st.set_page_config(
    page_title="CivicLens | AI Command Centre",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# SESSION STATE
# =========================================================

if "analysis_count" not in st.session_state:
    st.session_state.analysis_count = 0

if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None

# =========================================================
# CUSTOM DESIGN SYSTEM
# =========================================================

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
    padding-bottom: 2rem;
    max-width: 1500px;
}

h1, h2, h3 {
    color: #f0f7ff !important;
    letter-spacing: -0.5px;
}

p, label, li {
    color: #b7c8dc;
}

code {
    color: #67e8f9 !important;
}

.hero {
    background: linear-gradient(110deg, #10233c, #0c3945 70%, #104b4d);
    border: 1px solid #226078;
    border-radius: 18px;
    padding: 30px;
    position: relative;
    overflow: hidden;
    margin-bottom: 22px;
}

.hero:after {
    content: "C/L";
    position: absolute;
    right: 35px;
    top: 0px;
    font-size: 100px;
    font-weight: 800;
    color: rgba(103, 232, 249, 0.07);
}

.eyebrow {
    font-family: 'Space Mono', monospace;
    color: #67e8f9;
    font-size: 11px;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

.hero h1 {
    font-size: 38px;
    font-weight: 800;
    margin: 0;
}

.hero p {
    color: #c5d9e9;
    font-size: 14px;
    margin-top: 12px;
    max-width: 700px;
}

.status-pill {
    display: inline-block;
    border: 1px solid #168b82;
    color: #5eead4;
    background: rgba(20, 184, 166, 0.10);
    padding: 6px 12px;
    border-radius: 30px;
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    margin-top: 12px;
}

.panel {
    background: linear-gradient(145deg, #121f32, #0d1929);
    border: 1px solid #253b53;
    border-radius: 13px;
    padding: 19px;
    min-height: 115px;
}

.panel-label {
    font-size: 11px;
    color: #8da7c0;
    letter-spacing: 1.2px;
    text-transform: uppercase;
}

.panel-value {
    color: #67e8f9;
    font-size: 25px;
    font-weight: 800;
    margin-top: 12px;
}

.panel-note {
    font-size: 11px;
    color: #8298af;
    margin-top: 5px;
}

.section-tag {
    color: #67e8f9;
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    letter-spacing: 1.4px;
    margin-bottom: 8px;
}

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #edf6ff;
    margin-bottom: 15px;
}

.small-muted {
    color: #8298af;
    font-size: 12px;
}

hr {
    border-color: #20364d !important;
}

div.stButton > button {
    background: linear-gradient(100deg, #087e8b, #0eaaa1);
    color: white;
    border: 1px solid #35c6ce;
    border-radius: 8px;
    font-weight: 700;
    min-height: 44px;
    transition: 0.2s;
}

div.stButton > button:hover {
    border-color: #67e8f9;
    color: white;
    box-shadow: 0 0 18px rgba(34, 211, 238, 0.25);
}

[data-testid="stFileUploader"] {
    background: #101d2e;
    border: 1px dashed #32718a;
    border-radius: 12px;
    padding: 14px;
}

[data-testid="stMetric"] {
    background: #111f31;
    border: 1px solid #263c55;
    padding: 14px;
    border-radius: 10px;
}

[data-testid="stMetricValue"] {
    color: #67e8f9;
}

div[data-testid="stAlert"] {
    border-radius: 9px;
}

.footer {
    border-top: 1px solid #20364d;
    padding-top: 18px;
    margin-top: 40px;
    color: #68829d;
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 🛰️ CivicLens")
    st.markdown(
        '<div class="eyebrow">ROAD INTELLIGENCE SYSTEM</div>',
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "COMMAND NAVIGATION",
        ["Mission Control", "Image Analysis", "System Information"],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### SYSTEM TELEMETRY")

    st.markdown(
        "<span style='color:#5eead4'>● APPLICATION ONLINE</span>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<span style='color:#fbbf24'>● AI MODEL NOT CONNECTED</span>",
        unsafe_allow_html=True
    )

    st.caption("Processing engine: OpenCV")
    st.caption("Interface: Streamlit")
    st.caption("Runtime: Python 3.11")

    st.divider()

    st.markdown("### SESSION DATA")
    st.metric("Images analysed", st.session_state.analysis_count)

    st.divider()

    st.caption("CIVICLENS // PROTOTYPE 0.3")
    st.caption("Educational research project")

# =========================================================
# REUSABLE COMPONENTS
# =========================================================

def metric_panel(label, value, note):
    st.markdown(f"""
    <div class="panel">
        <div class="panel-label">{label}</div>
        <div class="panel-value">{value}</div>
        <div class="panel-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def section_heading(tag, title):
    st.markdown(
        f'<div class="section-tag">{tag}</div>'
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )


def page_footer():
    st.markdown("""
    <div class="footer">
        CIVICLENS // AI-POWERED ROAD INTELLIGENCE<br>
        COMPUTER VISION RESEARCH PROTOTYPE // VERSION 0.3
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# MISSION CONTROL
# =========================================================

if page == "Mission Control":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">CIVIC INFRASTRUCTURE // COMMAND CENTRE</div>
        <h1>Road Intelligence System</h1>
        <p>
            A computer vision platform for analysing road surfaces
            and developing automated road damage detection.
        </p>
        <span class="status-pill">● SYSTEM OPERATIONAL</span>
    </div>
    """, unsafe_allow_html=True)

    # Top-level metrics

    a, b, c, d = st.columns(4)

    with a:
        metric_panel("Detection classes", "04", "Configured categories")

    with b:
        metric_panel(
            "Images analysed",
            str(st.session_state.analysis_count),
            "Current application session"
        )

    with c:
        metric_panel("Vision engine", "OpenCV", "Image processing")

    with d:
        metric_panel("AI inference", "OFFLINE", "YOLO integration pending")

    st.write("")

    left, right = st.columns([1.5, 1])

    with left:

        section_heading("01 // OPERATIONS", "Analysis Workspace")

        st.markdown("""
        <div class="panel">
            <div class="panel-label">PRIMARY FUNCTION</div>
            <div class="panel-value">Road Image Analysis</div>
            <div class="panel-note">
                Upload road photographs and inspect their visual characteristics.
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("OPEN IMAGE ANALYSIS →", use_container_width=True):
            st.session_state.navigate_analysis = True
            st.rerun()

    with right:

        section_heading("02 // MODEL STATUS", "AI Readiness")

        st.markdown("""
        <div class="panel">
            <div class="panel-label">DETECTION MODEL</div>
            <div class="panel-value" style="color:#fbbf24">PENDING</div>
            <div class="panel-note">
                Trained YOLO weights are not loaded on this machine.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    section_heading("03 // CLASS CONFIGURATION", "Target Detection Categories")

    classes = [
        ("00", "Longitudinal Crack", "Road cracks running along the direction of travel"),
        ("01", "Transverse Crack", "Road cracks running across the direction of travel"),
        ("02", "Alligator Crack", "Interconnected cracking patterns"),
        ("03", "Pothole", "Localised cavities and missing road material")
    ]

    cols = st.columns(4)

    for col, (number, name, description) in zip(cols, classes):
        with col:
            st.markdown(f"""
            <div class="panel">
                <div class="eyebrow">CLASS {number}</div>
                <div style="color:#67e8f9;font-weight:700;font-size:16px">
                    {name}
                </div>
                <div class="panel-note">{description}</div>
            </div>
            """, unsafe_allow_html=True)

    st.write("")

    section_heading("04 // SYSTEM INFORMATION", "Current Capabilities")

    x, y, z = st.columns(3)

    with x:
        st.markdown("**Image ingestion**")
        st.caption("JPG, JPEG, JFIF and PNG uploads")

    with y:
        st.markdown("**Visual processing**")
        st.caption("Grayscale conversion and Canny edge detection")

    with z:
        st.markdown("**AI classification**")
        st.caption("Awaiting trained YOLO model integration")

    page_footer()


# =========================================================
# IMAGE ANALYSIS
# =========================================================

elif page == "Image Analysis":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">COMPUTER VISION // IMAGE PROCESSING</div>
        <h1>Image Analysis Lab</h1>
        <p>
            Inspect road photographs using computer vision
            and examine image-level characteristics.
        </p>
        <span class="status-pill">● PROCESSING ENGINE READY</span>
    </div>
    """, unsafe_allow_html=True)

    section_heading("01 // INPUT", "Upload Road Photograph")

    uploaded_file = st.file_uploader(
        "Select an image for analysis",
        type=["jpg", "jpeg", "jfif", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")
        image_array = np.array(image)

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

        if st.button("▶ EXECUTE IMAGE ANALYSIS", use_container_width=True):

            with st.spinner("Running computer vision operations..."):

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

                edge_ratio = (edge_pixels / total_pixels) * 100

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

                st.session_state.analysis_count += 1

                st.session_state.last_analysis = {
                    "edge_ratio": edge_ratio,
                    "brightness": mean_brightness,
                    "contrast": contrast
                }

            st.success("Image processing completed.")

            section_heading("02 // OUTPUT", "Computer Vision Results")

            r1, r2, r3 = st.columns(3)

            with r1:
                st.metric("Edge pixel ratio", f"{edge_ratio:.2f}%")

            with r2:
                st.metric("Mean brightness", f"{mean_brightness:.1f}/255")

            with r3:
                st.metric("Grayscale contrast", f"{contrast:.1f}")

            st.caption(
                "These are image-level measurements, not damage severity "
                "or AI confidence scores."
            )

            st.divider()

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

            st.divider()

            section_heading("03 // SIGNAL ANALYSIS", "Image Intensity Distribution")

            st.line_chart(
                histogram_df,
                x="Intensity",
                y="Pixel count",
                height=260
            )

            st.divider()

            section_heading("04 // AI INFERENCE", "Detection Status")

            st.warning(
                "YOLO model not connected. No road damage classes, "
                "bounding boxes or confidence scores have been generated."
            )

    else:

        st.info(
            "Waiting for input image. Upload a road photograph to start."
        )

        st.markdown("""
        <div class="panel">
            <div class="eyebrow">SUPPORTED INPUT FORMATS</div>
            <div class="panel-value">JPG / JPEG / JFIF / PNG</div>
            <div class="panel-note">
                Image processing will begin after upload and user confirmation.
            </div>
        </div>
        """, unsafe_allow_html=True)

    page_footer()


# =========================================================
# SYSTEM INFORMATION
# =========================================================

elif page == "System Information":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">SYSTEM ARCHITECTURE // PROJECT DOCUMENTATION</div>
        <h1>CivicLens Technical Centre</h1>
        <p>Project architecture, development status and technical stack.</p>
        <span class="status-pill">● DOCUMENTATION</span>
    </div>
    """, unsafe_allow_html=True)

    section_heading("01 // ARCHITECTURE", "Technology Stack")

    stack = pd.DataFrame({
        "Component": [
            "Programming language",
            "Web framework",
            "Computer vision",
            "Numerical processing",
            "Image handling",
            "AI detection model"
        ],
        "Technology": [
            "Python 3.11",
            "Streamlit",
            "OpenCV",
            "NumPy",
            "Pillow",
            "Ultralytics YOLO (planned)"
        ],
        "Status": [
            "Active",
            "Active",
            "Active",
            "Active",
            "Active",
            "Pending integration"
        ]
    })

    st.dataframe(stack, use_container_width=True, hide_index=True)

    section_heading("02 // DEVELOPMENT", "Project Roadmap")

    roadmap = [
        ("01", "Dataset preparation", "Home PC development"),
        ("02", "YOLO model training", "Home PC development"),
        ("03", "Streamlit interface", "Operational"),
        ("04", "Image processing", "Operational"),
        ("05", "YOLO model integration", "Pending"),
        ("06", "Bounding-box visualisation", "Pending"),
        ("07", "Detection report generation", "Pending")
    ]

    for number, title, status in roadmap:
        st.markdown(f"""
        <div class="panel" style="margin-bottom:9px;min-height:65px">
            <span style="color:#67e8f9;font-family:'Space Mono'">{number}</span>
            &nbsp;&nbsp; <b>{title}</b>
            <span style="float:right;color:#94a3b8;font-size:12px">
                {status}
            </span>
        </div>
        """, unsafe_allow_html=True)

    section_heading("03 // RESEARCH", "Detection Class Definitions")

    st.write("""
    **Longitudinal crack:** Cracking that generally follows the direction
    of the road.

    **Transverse crack:** Cracking that generally crosses the road direction.

    **Alligator crack:** Interconnected cracks forming a network-like pattern.

    **Pothole:** A localised depression or cavity caused by material loss.
    """)

    page_footer()
