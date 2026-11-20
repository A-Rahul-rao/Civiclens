
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image
from ultralytics import YOLO

MODEL = Path("models/best.pt")
IMAGE = Path("datasets/road_damage/processed/images/val/India_000209.jpg")
LABELS = Path("annotation_audit/manual_labels/India_000209.txt")

IOU_THRESHOLD = 0.50
CONFIDENCE_LEVELS = [0.05, 0.10, 0.15, 0.20, 0.25]

# Load image dimensions
with Image.open(IMAGE) as img:
    image_width, image_height = img.size

# Load manually annotated YOLO boxes
ground_truth = []

with open(LABELS, "r") as file:
    for line in file:
        values = list(map(float, line.split()))
        cls = int(values[0])
        xc, yc, w, h = values[1:]

        ground_truth.append({
            "class": cls,
            "box": [
                (xc - w / 2) * image_width,
                (yc - h / 2) * image_height,
                (xc + w / 2) * image_width,
                (yc + h / 2) * image_height,
            ],
        })

# Run inference once at a low threshold
model = YOLO(str(MODEL))

result = model.predict(
    source=str(IMAGE),
    conf=0.001,
    imgsz=640,
    device="cpu",
    verbose=False,
)[0]

predictions = []

for box in result.boxes:
    predictions.append({
        "class": int(box.cls.item()),
        "confidence": float(box.conf.item()),
        "box": box.xyxy[0].tolist(),
    })


def calculate_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = max(0, box_a[2] - box_a[0]) * max(
        0, box_a[3] - box_a[1]
    )
    area_b = max(0, box_b[2] - box_b[0]) * max(
        0, box_b[3] - box_b[1]
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0


print("\nCIVICLENS - GROUND TRUTH EVALUATION")
print("=" * 55)
print("Manual boxes:", len(ground_truth))
print("Raw predictions:", len(predictions))
print("IoU matching threshold:", IOU_THRESHOLD)

for confidence in CONFIDENCE_LEVELS:

    selected = [
        p for p in predictions
        if p["confidence"] >= confidence
    ]

    # Highest-confidence predictions are matched first.
    selected.sort(
        key=lambda p: p["confidence"],
        reverse=True
    )

    matched_gt = set()
    true_positives = 0

    for prediction in selected:

        best_iou = 0
        best_index = None

        for index, target in enumerate(ground_truth):

            if index in matched_gt:
                continue

            if prediction["class"] != target["class"]:
                continue

            iou = calculate_iou(
                prediction["box"],
                target["box"]
            )

            if iou > best_iou:
                best_iou = iou
                best_index = index

        if best_index is not None and best_iou >= IOU_THRESHOLD:
            matched_gt.add(best_index)
            true_positives += 1

    false_positives = len(selected) - true_positives
    false_negatives = len(ground_truth) - true_positives

    precision = (
        true_positives / len(selected)
        if selected else 0
    )

    recall = (
        true_positives / len(ground_truth)
        if ground_truth else 0
    )

    print(f"\nCONFIDENCE: {confidence:.2f}")
    print("Predictions:", len(selected))
    print("True positives:", true_positives)
    print("False positives:", false_positives)
    print("False negatives:", false_negatives)
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")

print("\nEVALUATION COMPLETE")
