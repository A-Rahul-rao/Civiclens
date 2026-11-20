
"""
CivicLens - Road Damage Detection Engine
Version: 2.0

Features:
- Cached YOLO model loading
- Correct RGB/BGR image handling
- Configurable confidence threshold
- Configurable NMS IoU threshold
- Structured detection output
- Annotated RGB image output
"""

from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from ultralytics import YOLO


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "best.pt"

DEFAULT_CONFIDENCE = 0.10
DEFAULT_IMAGE_SIZE = 640
DEFAULT_IOU = 0.40
DEFAULT_MAX_DETECTIONS = 100

CLASS_NAMES = {
    0: "longitudinal_crack",
    1: "transverse_crack",
    2: "alligator_crack",
    3: "pothole",
}


# ==================================================
# MODEL LOADING
# ==================================================

@lru_cache(maxsize=1)
def load_model(model_path):
    """Load and cache the YOLO model."""

    path = Path(model_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"CivicLens model not found: {path}"
        )

    return YOLO(str(path))


# ==================================================
# IMAGE CONVERSION
# ==================================================

def convert_to_rgb(image):
    """Convert supported image input into RGB NumPy format."""

    if isinstance(image, Image.Image):
        image_rgb = np.asarray(image.convert("RGB"))

    elif isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                "Expected an image with three colour channels."
            )

        image_rgb = image.copy()

    else:
        raise TypeError(
            "Image must be a PIL Image or NumPy array."
        )

    if image_rgb.size == 0:
        raise ValueError("The supplied image is empty.")

    return np.ascontiguousarray(image_rgb)


# ==================================================
# ROAD DAMAGE DETECTION
# ==================================================

def detect_road_damage(
    image,
    confidence=DEFAULT_CONFIDENCE,
    image_size=DEFAULT_IMAGE_SIZE,
    iou=DEFAULT_IOU,
    max_detections=DEFAULT_MAX_DETECTIONS,
):
    """
    Detect road damage.

    Returns:
        annotated_image: RGB NumPy array
        detections: List of structured detection dictionaries
    """

    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Confidence must be between 0 and 1.")

    if not 0.0 < iou <= 1.0:
        raise ValueError("IoU must be greater than 0 and at most 1.")

    if image_size <= 0:
        raise ValueError("Image size must be positive.")

    if max_detections <= 0:
        raise ValueError("Maximum detections must be positive.")

    # Convert input into RGB.
    image_rgb = convert_to_rgb(image)

    # Ultralytics expects NumPy images in BGR order.
    image_bgr = np.ascontiguousarray(image_rgb[:, :, ::-1])

    # Load cached model.
    model = load_model(str(MODEL_PATH))

    # Run inference.
    start_time = perf_counter()

    results = model.predict(
        source=image_bgr,
        conf=confidence,
        iou=iou,
        imgsz=image_size,
        max_det=max_detections,
        device="cpu",
        verbose=False,
    )

    inference_time_ms = (
        perf_counter() - start_time
    ) * 1000

    result = results[0]

    # YOLO plot output is BGR; return RGB.
    annotated_bgr = result.plot()
    annotated_image = np.ascontiguousarray(
        annotated_bgr[:, :, ::-1]
    )

    detections = []

    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(box.cls.item())
            score = float(box.conf.item())

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            class_name = result.names[class_id]

            detections.append({
                "class_id": class_id,
                "class_name": class_name,
                "confidence": score,
                "confidence_percent": round(score * 100, 2),
                "bounding_box": {
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2),
                },
            })

    # Highest-confidence detections first.
    detections.sort(
        key=lambda item: item["confidence"],
        reverse=True,
    )

    print(
        f"[CivicLens] {len(detections)} detections | "
        f"{inference_time_ms:.1f} ms | "
        f"confidence={confidence} | IoU={iou}"
    )

    return annotated_image, detections
