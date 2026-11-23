# CivicLens
### AI-Powered Road Damage Detection

**Infrastructure Intelligence · Computer Vision · Deep Learning**

CivicLens is an AI-powered road damage detection application that uses computer vision and deep learning to identify visible road damage from images.

Built with Python, OpenCV and YOLO, CivicLens explores how artificial intelligence can support road inspection through automated image analysis, detection visualisation and structured reporting.

<p align="center">
  <a href="https://civiclens-roadwatch.streamlit.app/">
    <strong>Explore the Live Application →</strong>
  </a>
</p>

---

## Overview

Road damage, including cracks and potholes, can affect transportation safety, road quality and infrastructure maintenance.

Traditional road inspection can require considerable time and manual effort. CivicLens explores an AI-assisted approach in which uploaded road images are analysed by an object detection model to identify and visualise potential damage.

The project combines deep learning, image processing and an interactive web interface into a single application.

## Key Features

- **AI-Based Detection** — Identifies potential road damage using a YOLO-based object detection model.
- **Image Analysis Lab** — Upload road images and configure analysis parameters.
- **Detection Visualisation** — View predicted bounding boxes, damage categories and confidence scores.
- **Image Processing** — Uses OpenCV, including Canny edge detection, for additional image analysis.
- **Image Telemetry** — Displays image dimensions, resolution and file information.
- **Interactive Dashboard** — Explore analysis results and system information.
- **Exportable Results** — Download annotated images and supported analysis outputs.

## Detection Categories

CivicLens currently supports four road damage categories:

| Class ID | Detection Category |
|:---:|---|
| 0 | Longitudinal Crack |
| 1 | Transverse Crack |
| 2 | Alligator Crack |
| 3 | Pothole |

## Technology Stack

| Technology | Role |
|---|---|
| Python | Core application development |
| YOLO | Object detection |
| PyTorch | Deep learning framework |
| Ultralytics | Model implementation and inference |
| OpenCV | Image processing |
| Streamlit | Interactive web application |
| NumPy | Numerical operations |
| Pandas | Data handling |
| Matplotlib | Data visualisation |
| Pillow | Image handling |

## Application

CivicLens provides an interactive interface for exploring road damage detection.

**Live Application:**  
https://civiclens-roadwatch.streamlit.app/

## Project Documentation

The introductory README provides an overview of CivicLens. A separate technical document will contain the complete project documentation, including:

- System architecture and workflow diagrams
- Application screenshots and interface explanations
- Codebase and module explanations
- Dataset and annotation methodology
- Model training configuration
- Evaluation metrics and performance analysis
- Image-processing and inference pipeline
- Installation and deployment instructions
- Technical limitations and future improvements

**Technical Documentation:** *Coming soon.*

## Model Evaluation

The initial model evaluation produced the following validation results:

| Evaluation Metric | Result |
|---|---:|
| Precision | 55.44% |
| Recall | 26.43% |
| mAP@50 | 24.55% |
| mAP@50–95 | 10.00% |

These results represent an early model baseline. Model performance remains a work in progress, and predictions should be reviewed by a human rather than treated as confirmed road damage.

## Future Direction

CivicLens is an evolving project. Planned areas of improvement include:

- Improving dataset quality and annotation consistency.
- Increasing detection accuracy and recall.
- Improving performance across different road and lighting conditions.
- Enhancing visualisation and reporting capabilities.
- Exploring further AI-assisted infrastructure inspection features.

## Disclaimer

CivicLens is an experimental project developed for educational and demonstration purposes. Its predictions are not a substitute for professional road inspections or engineering assessments.

## Author

**Rahul**  
Student Developer | Python | Artificial Intelligence | Computer Vision

---

<p align="center">
  <sub>Building technology to make infrastructure inspection smarter.</sub>
</p>
