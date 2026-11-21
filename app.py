
import streamlit as st
import cv2
import numpy as np
import pandas as pd

from PIL import Image
from pathlib import Path
from datetime import datetime
from io import BytesIO

from backend.detector import detect_road_damage, MODEL_PATH


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CivicLens | Infrastructure Intelligence",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. SESSION STATE
# ============================================================

if "analysis_count" not in st.session_state:
    st.session_state.analysis_count = 0

if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None

if "Navigation" not in st.session_state:
    st.session_state.Navigation = "Mission Control"


# ============================================================
# 3. CONFIGURATION
# ============================================================

MODEL_AVAILABLE = Path(MODEL_PATH).is_file()

CLASS_NAMES = {
    0: "Longitudinal Crack",
    1: "Transverse Crack",
    2: "Alligator Crack",
    3: "Pothole"
}


# ============================================================
# 4. HTML RENDERING
# ============================================================

def html(content):
    """
    Use Streamlit's dedicated HTML renderer.

    Unlike st.markdown(), this does not interpret indented
    HTML lines as Markdown code blocks.
    """
    st.html(content)


# ============================================================
# 5. GLOBAL CSS
# ============================================================

html("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

:root {
    --background: #101414;
    --sidebar: #151b1b;
    --surface: #1a2121;
    --surface-light: #202929;
    --border: #303c3b;
    --text: #edf3f0;
    --muted: #929f9b;
    --accent: #8fc7a5;
    --accent-dark: #263d34;
    --danger: #d98282;
    --warning: #d7b477;
}

/* GLOBAL */

.stApp {
    background: var(--background);
    color: var(--text);
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stToolbar"] {
    display: none;
}


/* ============================================================
   SIDEBAR
============================================================ */

section[data-testid="stSidebar"] {
    background: var(--sidebar);
    border-right: 1px solid var(--border);
}

section[data-testid="stSidebar"] > div {
    padding-top: 1.2rem;
}

/* BRAND CONTAINER */

.brand-lockup {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 0 0 22px 0;
}

/* CIVICLENS LOGO */

.brand-icon {
    width: 100px;
    height: 88px;
    margin-bottom: 5px;
    display: block;
}

/* BRAND NAME */

.brand {
    font-family: 'DM Sans', sans-serif;
    font-size: 27px;
    font-weight: 800;
    letter-spacing: -1.2px;
    line-height: 1.2;
    color: var(--text);
}

.brand span {
    color: var(--accent);
}

/* BRAND TAGLINE */

.brand-caption {
    font-family: 'IBM Plex Mono', monospace;
    color: var(--muted);
    font-size: 9px;
    letter-spacing: 1.5px;
    margin-top: 10px;
    white-space: nowrap;
}

/* SECTION LABELS */

.sidebar-section {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    letter-spacing: 1.5px;
    color: var(--muted);
    margin: 27px 0 12px 0;
}

/* DIVIDERS */

.sidebar-divider {
    border-top: 1px solid var(--border);
    margin: 22px 0;
}

/* NAVIGATION */

section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 7px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 9px 10px;
    transition: background 0.2s ease;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: var(--surface);
    border-color: var(--border);
}

/* SYSTEM STATUS CARD */

.sidebar-status {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 15px;
    margin-top: 5px;
}

.sidebar-status-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 9px;
    letter-spacing: 1px;
    color: var(--muted);
}

.sidebar-status-value {
    font-family: 'DM Sans', sans-serif;
    font-size: 13px;
    font-weight: 600;
    margin-top: 7px;
}

/* BUILD INFORMATION */

.sidebar-footer {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 9px;
    letter-spacing: 1px;
    color: #65716d;
    margin-top: 25px;
}

/* NAVIGATION */

section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 7px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 9px 10px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: var(--surface);
    border-color: var(--border);
}

/* PAGE HEADER */

.kicker {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    letter-spacing: 1.8px;
    color: var(--accent);
    margin-bottom: 14px;
}

.page-title {
    font-size: 38px;
    font-weight: 700;
    letter-spacing: -1.8px;
    line-height: 1.2;
    color: var(--text);
}

.page-description {
    font-size: 14px;
    line-height: 1.7;
    color: var(--muted);
    margin-top: 12px;
    max-width: 720px;
}

.live-indicator {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    background: var(--accent-dark);
    color: var(--accent);
    border: 1px solid #395b49;
    border-radius: 30px;
    padding: 8px 13px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 9px;
    letter-spacing: 1px;
    white-space: nowrap;
}

.live-dot {
    height: 7px;
    width: 7px;
    background: var(--accent);
    border-radius: 50%;
}

/* SECTION HEADINGS */

.section-index {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    letter-spacing: 1.6px;
    color: var(--accent);
    margin-bottom: 9px;
}

.section-title {
    font-size: 19px;
    font-weight: 700;
    letter-spacing: -0.4px;
    color: var(--text);
    margin-bottom: 10px;
}

.section-description {
    font-size: 13px;
    line-height: 1.6;
    color: var(--muted);
}

/* STAT CARDS */

.stat-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 19px;
    min-height: 130px;
}

.stat-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 9px;
    letter-spacing: 1.1px;
    color: var(--muted);
    margin-bottom: 16px;
}

.stat-value {
    font-size: 26px;
    font-weight: 700;
    letter-spacing: -1px;
    color: var(--text);
}

.stat-note {
    color: var(--muted);
    font-size: 11px;
    margin-top: 7px;
}

/* PANELS */

.panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 20px;
    height: 100%;
}

.panel-tag {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 9px;
    letter-spacing: 1.3px;
    color: var(--accent);
    margin-bottom: 13px;
}

.panel-title {
    color: var(--text);
    font-size: 14px;
    font-weight: 700;
    margin-bottom: 8px;
}

.panel-description {
    color: var(--muted);
    font-size: 12px;
    line-height: 1.7;
}

/* DATA ROWS */

.data-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding: 13px 0;
    border-bottom: 1px solid var(--border);
    font-size: 12px;
    color: var(--text);
}

.data-row:last-child {
    border-bottom: none;
}

.data-row-label {
    color: var(--muted);
}

.data-row-value {
    color: var(--accent);
    text-align: right;
}

/* CLASS NUMBER */

.class-number {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    color: var(--accent);
    margin-right: 9px;
}

/* FOOTER */

.app-footer {
    border-top: 1px solid var(--border);
    padding-top: 16px;
    margin-top: 38px;
    color: var(--muted);
    font-family: 'IBM Plex Mono', monospace;
    font-size: 9px;
    letter-spacing: 1px;
}

.footer-right {
    float: right;
}

/* STREAMLIT BUTTONS */

.stButton > button {
    background: var(--accent);
    color: #102018;
    border: none;
    border-radius: 7px;
    font-weight: 700;
    padding: 10px 18px;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: #a8d8ba;
    color: #102018;
    border: none;
}

.stDownloadButton > button {
    background: var(--surface-light);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
}

.stDownloadButton > button:hover {
    border-color: var(--accent);
    color: var(--accent);
}

/* FILE UPLOADER */

div[data-testid="stFileUploader"] {
    background: var(--surface);
    border: 1px dashed var(--border);
    border-radius: 10px;
    padding: 10px;
}

/* DATAFRAME */

div[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 8px;
}

/* WIDGET LABELS */

.stSlider label,
.stSelectbox label {
    color: var(--text) !important;
}

/* DIVIDERS */

hr {
    border-color: var(--border);
}

/* RESPONSIVE */

@media (max-width: 768px) {
    .page-title {
        font-size: 29px;
    }

    .stat-card {
        min-height: 110px;
    }
}

</style>
""")


# ============================================================
# 6. REUSABLE COMPONENTS
# ============================================================

def section_heading(number, title, description=None):

    description_html = ""

    if description:
        description_html = (
            f'<div class="section-description">{description}</div>'
        )

    html(f"""
    <div class="section-index">{number}</div>
    <div class="section-title">{title}</div>
    {description_html}
    """)


def stat_card(label, value, note=""):

    html(f"""
    <div class="stat-card">
        <div class="stat-label">{label}</div>
        <div class="stat-value">{value}</div>
        <div class="stat-note">{note}</div>
    </div>
    """)


def panel_row(label, value):

    html(f"""
    <div class="data-row">
        <span>{label}</span>
        <span class="data-row-value">{value}</span>
    </div>
    """)


def footer(page):

    html(f"""
    <div class="app-footer">
        CIVICLENS / INFRASTRUCTURE INTELLIGENCE
        <span class="footer-right">{page}</span>
    </div>
    """)


def get_class_name(class_id):

    try:
        return CLASS_NAMES.get(
            int(class_id),
            f"Unknown class {class_id}"
        )
    except (TypeError, ValueError):
        return f"Unknown class {class_id}"


def make_png_bytes(image):

    buffer = BytesIO()
    image.save(buffer, format="PNG")

    return buffer.getvalue()


def navigate_to_analysis():

    st.session_state.Navigation = "Image Analysis"



# ============================================================
# 7. SIDEBAR
# ============================================================

with st.sidebar:

    # --------------------------------------------------------
    # CIVICLENS BRAND IDENTITY
    # --------------------------------------------------------

    html("""
    <div class="brand-lockup">

        <svg class="brand-icon"
             viewBox="0 0 120 100"
             xmlns="http://www.w3.org/2000/svg">

            <!-- Inspection frame -->
            <g fill="none"
               stroke="#8fc7a5"
               stroke-width="7"
               stroke-linecap="round">

                <path d="M20 30 V18 Q20 12 27 12 H43"/>
                <path d="M77 12 H93 Q100 12 100 19 V30"/>

            </g>

            <!-- Road symbol -->
            <path d="M12 88 L48 45 H72 L108 88 H94 L67 57 H53 L26 88 Z"
                  fill="#8fc7a5"/>

            <!-- Road markings -->
            <g fill="#151b1b">
                <path d="M57 48 H63 V57 H57 Z"/>
                <path d="M56 63 H64 V72 H56 Z"/>
                <path d="M55 78 H65 V87 H55 Z"/>
            </g>

        </svg>

        <div class="brand">
            CivicLens<span>.</span>
        </div>

        <div class="brand-caption">
            INFRASTRUCTURE INTELLIGENCE
        </div>

    </div>

    <div class="sidebar-divider"></div>

    <div class="sidebar-section">
        WORKSPACE
    </div>
    """)

    # --------------------------------------------------------
    # WORKSPACE NAVIGATION
    # --------------------------------------------------------

    st.radio(
        "Navigation",
        [
            "Mission Control",
            "Image Analysis",
            "System Information"
        ],
        key="Navigation",
        label_visibility="collapsed"
    )

    # --------------------------------------------------------
    # SYSTEM STATUS
    # --------------------------------------------------------

    if MODEL_AVAILABLE:
        model_status = "MODEL AVAILABLE"
        model_colour = "#8fc7a5"
    else:
        model_status = "MODEL NOT FOUND"
        model_colour = "#d98282"

    html(f"""
    <div class="sidebar-divider"></div>

    <div class="sidebar-section">
        SYSTEM STATUS
    </div>

    <div class="sidebar-status">

        <div class="sidebar-status-label">
            APPLICATION
        </div>

        <div class="sidebar-status-value"
             style="color:#8fc7a5">
            OPERATIONAL
        </div>

        <div style="height:15px"></div>

        <div class="sidebar-status-label">
            DETECTION MODEL
        </div>

        <div class="sidebar-status-value"
             style="color:{model_colour}">
            {model_status}
        </div>

    </div>

    <div class="sidebar-footer">
        CIVICLENS / BUILD 0.8
    </div>
    """)

# ============================================================
# 8. MISSION CONTROL
# ============================================================

if st.session_state.Navigation == "Mission Control":

    header_left, header_right = st.columns([4, 1])

    with header_left:

        html("""
        <div class="kicker">
            CIVICLENS / OPERATIONS OVERVIEW
        </div>

        <div class="page-title">
            Infrastructure overview.
        </div>

        <div class="page-description">
            Monitor your road analysis workspace, review system
            availability and access your inspection tools.
        </div>
        """)

    with header_right:

        html("""
        <div style="padding-top:10px;text-align:right">
            <div class="live-indicator">
                <span class="live-dot"></span>
                SYSTEM OPERATIONAL
            </div>
        </div>
        """)

    st.write("")
    st.write("")

    section_heading(
        "01 / OVERVIEW",
        "Workspace at a glance"
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        stat_card(
            "DAMAGE CLASSES",
            "04",
            "Supported categories"
        )

    with c2:
        stat_card(
            "IMAGES ANALYSED",
            str(st.session_state.analysis_count),
            "This session"
        )

    with c3:
        stat_card(
            "IMAGE ENGINE",
            "OpenCV",
            "Image processing"
        )

    with c4:
        stat_card(
            "MODEL STATUS",
            "Ready" if MODEL_AVAILABLE else "Unavailable",
            "YOLO detection engine"
        )

    st.write("")
    st.write("")

    section_heading(
        "02 / WORKSPACE",
        "Inspection environment",
        "Select an operational area to continue."
    )

    left, right = st.columns([1.3, 1])

    with left:

        html("""
        <div class="panel">
            <div class="panel-tag">
                01 / IMAGE PROCESSING
            </div>

            <div class="panel-title">
                Image Analysis Lab
            </div>

            <div class="panel-description">
                Upload road images, inspect image properties,
                perform edge analysis and run AI-assisted
                road damage detection.
            </div>
        </div>
        """)

        st.write("")

        st.button(
            "Open Image Analysis  →",
            use_container_width=True,
            on_click=navigate_to_analysis
        )

    with right:

        html("""
        <div class="panel">

            <div class="panel-tag">
                02 / CLASSIFICATION
            </div>

            <div class="panel-title">
                Supported damage classes
            </div>

            <div class="data-row">
                <span><span class="class-number">01</span>Longitudinal crack</span>
                <span class="data-row-value">01</span>
            </div>

            <div class="data-row">
                <span><span class="class-number">02</span>Transverse crack</span>
                <span class="data-row-value">02</span>
            </div>

            <div class="data-row">
                <span><span class="class-number">03</span>Alligator crack</span>
                <span class="data-row-value">03</span>
            </div>

            <div class="data-row">
                <span><span class="class-number">04</span>Pothole</span>
                <span class="data-row-value">04</span>
            </div>

        </div>
        """)

    footer("MISSION CONTROL")


# ============================================================
# 9. IMAGE ANALYSIS LAB
# ============================================================

elif st.session_state.Navigation == "Image Analysis":

    html("""
    <div class="kicker">
        CIVICLENS / INSPECTION WORKSPACE
    </div>

    <div class="page-title">
        Image Analysis Lab.
    </div>

    <div class="page-description">
        Inspect road imagery, examine visual features and run
        AI-assisted road damage detection.
    </div>
    """)

    st.write("")
    st.write("")

    section_heading(
        "01 / INPUT",
        "Upload inspection image",
        "Supported formats: JPG, JPEG, JFIF and PNG."
    )

    uploaded_file = st.file_uploader(
        "Choose a road image",
        type=["jpg", "jpeg", "jfif", "png"],
        label_visibility="collapsed"
    )

    if uploaded_file is None:

        html("""
        <div class="panel" style="margin-top:18px">

            <div class="panel-tag">
                AWAITING INPUT
            </div>

            <div class="panel-title">
                No inspection image selected
            </div>

            <div class="panel-description">
                Upload a road image to begin visual inspection,
                image processing and AI-assisted damage detection.
            </div>

        </div>
        """)

        footer("IMAGE ANALYSIS LAB")

    else:

        try:

            image = Image.open(uploaded_file).convert("RGB")
            image_array = np.array(image)

            height, width = image_array.shape[:2]
            file_size = uploaded_file.size / 1024

            st.write("")
            st.write("")

            section_heading(
                "02 / TELEMETRY",
                "Image properties"
            )

            t1, t2, t3, t4 = st.columns(4)

            with t1:
                stat_card("IMAGE WIDTH", f"{width}px")

            with t2:
                stat_card("IMAGE HEIGHT", f"{height}px")

            with t3:
                stat_card("RESOLUTION", f"{width} × {height}")

            with t4:
                stat_card("FILE SIZE", f"{file_size:.1f} KB")

            st.write("")
            st.write("")

            section_heading(
                "03 / CONFIGURATION",
                "Analysis parameters",
                "Adjust the detection settings before running an inspection."
            )

            p1, p2, p3 = st.columns(3)

            with p1:
                confidence = st.slider(
                    "Detection confidence",
                    0.01,
                    0.50,
                    0.01,
                    0.01
                )

            with p2:
                iou_threshold = st.slider(
                    "IoU threshold",
                    0.10,
                    0.90,
                    0.20,
                    0.05
                )

            with p3:
                image_size = st.selectbox(
                    "Inference image size",
                    [640, 768, 960]
                )

            st.write("")

            if st.button(
                "Run image analysis  →",
                use_container_width=True
            ):

                with st.spinner(
                    "Processing image and running detection..."
                ):

                    try:

                        # OPENCV PROCESSING

                        gray_image = cv2.cvtColor(
                            image_array,
                            cv2.COLOR_RGB2GRAY
                        )

                        edges = cv2.Canny(
                            gray_image,
                            100,
                            200
                        )

                        edge_ratio = (
                            np.count_nonzero(edges) / edges.size
                        ) * 100

                        mean_brightness = float(
                            np.mean(gray_image)
                        )

                        contrast = float(
                            np.std(gray_image)
                        )

                        histogram = cv2.calcHist(
                            [gray_image],
                            [0],
                            None,
                            [256],
                            [0, 256]
                        ).flatten()

                        # YOLO DETECTION

                        if not MODEL_AVAILABLE:
                            raise FileNotFoundError(
                                f"Model weights not found: {MODEL_PATH}"
                            )

                        annotated_image, detections = detect_road_damage(
                            image,
                            confidence=confidence,
                            image_size=image_size,
                            iou=iou_threshold
                        )

                        # SAVE ANALYSIS

                        st.session_state.analysis_count += 1

                        st.session_state.last_analysis = {
                            "original": image.copy(),
                            "annotated": annotated_image,
                            "edges": edges,
                            "histogram": histogram,
                            "detections": detections,
                            "edge_ratio": edge_ratio,
                            "brightness": mean_brightness,
                            "contrast": contrast,
                            "confidence": confidence,
                            "iou": iou_threshold,
                            "image_size": image_size,
                            "timestamp": datetime.now()
                        }

                    except Exception as error:
                        st.error("Analysis could not be completed.")
                        st.exception(error)

            # RESULTS

            result = st.session_state.last_analysis

            if result is not None:

                st.write("")
                st.write("")

                section_heading(
                    "04 / PROCESSING",
                    "Computer vision analysis"
                )

                m1, m2, m3 = st.columns(3)

                with m1:
                    stat_card(
                        "EDGE PIXEL RATIO",
                        f"{result['edge_ratio']:.2f}%",
                        "Canny edge detection"
                    )

                with m2:
                    stat_card(
                        "MEAN BRIGHTNESS",
                        f"{result['brightness']:.1f}",
                        "Grayscale intensity"
                    )

                with m3:
                    stat_card(
                        "IMAGE CONTRAST",
                        f"{result['contrast']:.1f}",
                        "Standard deviation"
                    )

                st.write("")
                st.write("")

                image1, image2 = st.columns(2)

                with image1:
                    st.markdown("**Original image**")
                    st.image(
                        result["original"],
                        use_container_width=True
                    )

                with image2:
                    st.markdown("**Canny edge map**")
                    st.image(
                        result["edges"],
                        clamp=True,
                        channels="GRAY",
                        use_container_width=True
                    )

                st.write("")
                st.write("")

                section_heading(
                    "05 / AI DETECTION",
                    "Road damage detection"
                )

                detections = result["detections"] or []

                class_counts = {
                    name: 0 for name in CLASS_NAMES.values()
                }

                report_rows = []

                for detection in detections:

                    class_name = get_class_name(
                        detection.get("class_id", -1)
                    )

                    confidence_value = float(
                        detection.get("confidence", 0)
                    )

                    bbox = detection.get("bbox", [])

                    class_counts[class_name] = (
                        class_counts.get(class_name, 0) + 1
                    )

                    report_rows.append({
                        "Damage class": class_name,
                        "Confidence (%)": round(
                            confidence_value * 100,
                            2
                        ),
                        "Bounding box": str(bbox)
                    })

                r1, r2 = st.columns(2)

                with r1:
                    stat_card(
                        "DETECTIONS",
                        str(len(detections)),
                        "Model-generated candidates"
                    )

                with r2:

                    distinct_classes = sum(
                        count > 0
                        for count in class_counts.values()
                    )

                    stat_card(
                        "CLASSES IDENTIFIED",
                        str(distinct_classes),
                        "Distinct predicted categories"
                    )

                st.write("")
                st.write("")

                if detections:

                    st.markdown("**Detection report**")

                    report_df = pd.DataFrame(report_rows)

                    st.dataframe(
                        report_df,
                        use_container_width=True,
                        hide_index=True
                    )

                else:

                    report_df = pd.DataFrame(
                        columns=[
                            "Damage class",
                            "Confidence (%)",
                            "Bounding box"
                        ]
                    )

                    st.info(
                        "No detections were returned at this confidence "
                        "threshold. This does not prove the image is free "
                        "of road damage."
                    )

                st.markdown("**Annotated inspection image**")

                st.image(
                    result["annotated"],
                    use_container_width=True
                )

                download1, download2 = st.columns(2)

                with download1:

                    try:

                        annotated_png = make_png_bytes(
                            Image.fromarray(
                                np.asarray(
                                    result["annotated"]
                                ).astype(np.uint8)
                            )
                        )

                        st.download_button(
                            "Download annotated image",
                            annotated_png,
                            "civiclens_annotated.png",
                            "image/png",
                            use_container_width=True
                        )

                    except Exception as error:
                        st.warning(
                            f"Image download unavailable: {error}"
                        )

                with download2:

                    csv_data = report_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "Download detection report",
                        csv_data,
                        "civiclens_detection_report.csv",
                        "text/csv",
                        use_container_width=True
                    )

                st.write("")
                st.write("")

                section_heading(
                    "06 / DISTRIBUTION",
                    "Predicted damage categories"
                )

                chart_col, summary_col = st.columns([1.2, 1])

                distribution_df = pd.DataFrame({
                    "Damage category": list(class_counts.keys()),
                    "Predictions": list(class_counts.values())
                })

                with chart_col:

                    st.bar_chart(
                        distribution_df.set_index(
                            "Damage category"
                        ),
                        use_container_width=True
                    )

                with summary_col:

                    st.markdown("**Category summary**")

                    for name, count in class_counts.items():
                        panel_row(name, str(count))

                st.write("")
                st.write("")

                if detections:

                    max_confidence = max(
                        float(d.get("confidence", 0))
                        for d in detections
                    )

                st.info(
                    "CivicLens provides AI-generated inspection candidates, "
                    "not confirmed engineering assessments. Predictions "
                    "must be reviewed by a human inspector."
                )

                st.caption(
                    "Last analysis: "
                    + result["timestamp"].strftime(
                        "%d %b %Y, %H:%M:%S"
                    )
                )

            footer("IMAGE ANALYSIS LAB")

        except Exception as error:

            st.error("Unable to open the uploaded image.")
            st.exception(error)


# ============================================================
# 10. SYSTEM INFORMATION
# ============================================================

elif st.session_state.Navigation == "System Information":

    html("""
    <div class="kicker">
        CIVICLENS / TECHNICAL DOCUMENTATION
    </div>

    <div class="page-title">
        System information.
    </div>

    <div class="page-description">
        Explore the architecture, technologies, processing
        workflow and development status of CivicLens.
    </div>
    """)

    st.write("")
    st.write("")

    # TECHNOLOGY STACK

    section_heading(
        "01 / TECHNOLOGY",
        "Technology stack",
        "The software components powering the CivicLens application."
    )

    tech_left, tech_right = st.columns(2)

    with tech_left:

        html("""
        <div class="panel">

            <div class="panel-tag">
                APPLICATION LAYER
            </div>

            <div class="panel-title">
                Application & data
            </div>

            <div class="data-row">
                <span>Python</span>
                <span class="data-row-value">Core language</span>
            </div>

            <div class="data-row">
                <span>Streamlit</span>
                <span class="data-row-value">Web interface</span>
            </div>

            <div class="data-row">
                <span>NumPy</span>
                <span class="data-row-value">Numerical computing</span>
            </div>

            <div class="data-row">
                <span>Pandas</span>
                <span class="data-row-value">Data reporting</span>
            </div>

            <div class="data-row">
                <span>Pillow</span>
                <span class="data-row-value">Image handling</span>
            </div>

        </div>
        """)

    with tech_right:

        html("""
        <div class="panel">

            <div class="panel-tag">
                VISION & AI LAYER
            </div>

            <div class="panel-title">
                Computer vision & AI
            </div>

            <div class="data-row">
                <span>OpenCV</span>
                <span class="data-row-value">Image processing</span>
            </div>

            <div class="data-row">
                <span>Ultralytics</span>
                <span class="data-row-value">Detection framework</span>
            </div>

            <div class="data-row">
                <span>YOLO</span>
                <span class="data-row-value">Object detection</span>
            </div>

            <div class="data-row">
                <span>PyTorch</span>
                <span class="data-row-value">Deep learning</span>
            </div>

        </div>
        """)

    st.write("")
    st.write("")

    # PROCESSING PIPELINE

    section_heading(
        "02 / PIPELINE",
        "Inspection workflow",
        "Two complementary processes support image inspection."
    )

    pipeline_left, pipeline_right = st.columns(2)

    with pipeline_left:

        html("""
        <div class="panel">

            <div class="panel-tag">
                PROCESS 01
            </div>

            <div class="panel-title">
                Image processing
            </div>

            <div class="data-row">
                <span>01. Image upload</span>
                <span class="data-row-value">INPUT</span>
            </div>

            <div class="data-row">
                <span>02. Image conversion</span>
                <span class="data-row-value">OPENCV</span>
            </div>

            <div class="data-row">
                <span>03. Grayscale conversion</span>
                <span class="data-row-value">PROCESSING</span>
            </div>

            <div class="data-row">
                <span>04. Canny edge detection</span>
                <span class="data-row-value">ANALYSIS</span>
            </div>

            <div class="data-row">
                <span>05. Image metrics</span>
                <span class="data-row-value">OUTPUT</span>
            </div>

        </div>
        """)

    with pipeline_right:

        html("""
        <div class="panel">

            <div class="panel-tag">
                PROCESS 02
            </div>

            <div class="panel-title">
                AI detection
            </div>

            <div class="data-row">
                <span>01. Image input</span>
                <span class="data-row-value">INPUT</span>
            </div>

            <div class="data-row">
                <span>02. YOLO inference</span>
                <span class="data-row-value">MODEL</span>
            </div>

            <div class="data-row">
                <span>03. Bounding box generation</span>
                <span class="data-row-value">DETECTION</span>
            </div>

            <div class="data-row">
                <span>04. Class identification</span>
                <span class="data-row-value">CLASSIFICATION</span>
            </div>

            <div class="data-row">
                <span>05. Report generation</span>
                <span class="data-row-value">OUTPUT</span>
            </div>

        </div>
        """)

    st.write("")
    st.write("")

    # DAMAGE CLASS DEFINITIONS

    section_heading(
        "03 / CLASSIFICATION",
        "Road damage categories",
        "The four categories supported by the current detection model."
    )

    definitions = [
        (
            "01",
            "Longitudinal crack",
            "A crack running approximately parallel to the direction of the road."
        ),
        (
            "02",
            "Transverse crack",
            "A crack running approximately across the direction of the road."
        ),
        (
            "03",
            "Alligator crack",
            "A network of interconnected cracks forming a pattern resembling reptile skin."
        ),
        (
            "04",
            "Pothole",
            "A localised depression or cavity in the road surface."
        )
    ]

    for number, name, description in definitions:

        html(f"""
        <div class="panel" style="margin-bottom:10px">

            <div style="
                display:flex;
                align-items:flex-start;
                gap:18px">

                <div style="
                    font-family:'IBM Plex Mono',monospace;
                    color:var(--accent);
                    font-size:12px;
                    padding-top:2px">
                    {number}
                </div>

                <div>
                    <div class="panel-title">
                        {name}
                    </div>

                    <div class="panel-description">
                        {description}
                    </div>
                </div>

            </div>

        </div>
        """)

    st.write("")
    st.write("")

    # DEVELOPMENT STATUS

    section_heading(
        "04 / DEVELOPMENT",
        "Project development status",
        "Current application components and implementation milestones."
    )

    status_left, status_right = st.columns([1.2, 1])

    with status_left:

        html("""
        <div class="panel">

            <div class="panel-tag">
                IMPLEMENTATION TRACKER
            </div>

            <div class="panel-title">
                Development milestones
            </div>

            <div class="data-row">
                <span>Dataset preparation</span>
                <span class="data-row-value">COMPLETED</span>
            </div>

            <div class="data-row">
                <span>Baseline model training</span>
                <span class="data-row-value">COMPLETED</span>
            </div>

            <div class="data-row">
                <span>Application interface</span>
                <span class="data-row-value">OPERATIONAL</span>
            </div>

            <div class="data-row">
                <span>OpenCV integration</span>
                <span class="data-row-value">OPERATIONAL</span>
            </div>

            <div class="data-row">
                <span>YOLO integration</span>
                <span class="data-row-value">OPERATIONAL</span>
            </div>

            <div class="data-row">
                <span>Detection visualisation</span>
                <span class="data-row-value">INTEGRATED</span>
            </div>

            <div class="data-row">
                <span>Report generation</span>
                <span class="data-row-value">INTEGRATED</span>
            </div>

        </div>
        """)

    with status_right:

        html("""
        <div class="panel">

            <div class="panel-tag">
                APPLICATION DETAILS
            </div>

            <div class="panel-title">
                System overview
            </div>

            <div class="data-row">
                <span>Application</span>
                <span class="data-row-value">CivicLens</span>
            </div>

            <div class="data-row">
                <span>Interface</span>
                <span class="data-row-value">Streamlit</span>
            </div>

            <div class="data-row">
                <span>Vision engine</span>
                <span class="data-row-value">OpenCV</span>
            </div>

            <div class="data-row">
                <span>AI framework</span>
                <span class="data-row-value">Ultralytics</span>
            </div>

            <div class="data-row">
                <span>Model availability</span>
                <span class="data-row-value">
                    {"READY" if MODEL_AVAILABLE else "UNAVAILABLE"}
                </span>
            </div>

        </div>
        """)

    st.write("")
    st.write("")

    # DISCLAIMER

    html("""
    <div class="panel">

        <div class="panel-tag">
            IMPORTANT INFORMATION
        </div>

        <div class="panel-title">
            AI-assisted inspection
        </div>

        <div class="panel-description">
            CivicLens is a prototype designed to assist with
            road-surface inspection. Its predictions are not
            substitutes for professional engineering assessments.
            All model-generated detections should be independently
            reviewed and verified.
        </div>

    </div>
    """)

    footer("SYSTEM INFORMATION")
