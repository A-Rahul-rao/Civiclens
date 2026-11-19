
"""
CivicLens - Road Damage Detection Engine
Version: 1.0

Responsibilities:
1. Load the trained YOLO model.
2. Perform road damage detection.
3. Extract bounding boxes and confidence scores.
4. Return an annotated image and structured detection data.

The model is loaded lazily, so importing this module
does not require model weights to be present.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "best.pt"

DEFAULT_CONFIDENCE = 0.25
DEFAULT_IMAGE_SIZE = 640


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_model(model_path):
    """
    Load and cache the YOLO model.

    The model is loaded only once per application process.
    """

    path = Path(model_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Trained CivicLens model not found: {path}"
        )

    model = YOLO(str(path))

    return model


# --------------------------------------------------
# IMAGE DETECTION
# --------------------------------------------------

def detect_road_damage(
    image,
    confidence=DEFAULT_CONFIDENCE,
    image_size=DEFAULT_IMAGE_SIZE,
):
    """
    Detect road damage in an image.

    Parameters:
        image:
            PIL Image or NumPy image array.

        confidence:
            Minimum detection confidence.

        image_size:
            YOLO inference image size.

    Returns:
        annotated_image:
            RGB NumPy array with bounding boxes.

        detections:
            List of dictionaries containing detection details.
    """

    if not 0 <= confidence <= 1:
        raise ValueError("Confidence must be between 0 and 1.")

    # Convert input to RGB.
    if isinstance(image, Image.Image):
        image_rgb = np.array(image.convert("RGB"))

    elif isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                "Expected an RGB image with three channels."
            )

        image_rgb = image

    else:
        raise TypeError(
            "Image must be a PIL Image or NumPy array."
        )

    # Load trained model.
    model = load_model(str(MODEL_PATH))

    # Perform inference.
    results = model.predict(
        source=image_rgb,
        conf=confidence,
        imgsz=image_size,
        device="cpu",
        verbose=False,
    )

    result = results[0]

    # Convert annotated output from BGR to RGB.
    annotated_bgr = result.plot()
    annotated_image = annotated_bgr[:, :, ::-1].copy()

    detections = []

    # Extract detection information.
    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(box.cls.item())
            score = float(box.conf.item())

            x1, y1, x2, y2 = (
                box.xyxy[0].tolist()
            )

            class_name = result.names[class_id]

            detections.append({
                "class_id": class_id,
                "class_name": class_name,
                "confidence": score,
                "bounding_box": {
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2),
                },
            })

    return annotated_image, detections
