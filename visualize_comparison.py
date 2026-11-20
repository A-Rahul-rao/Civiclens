
from pathlib import Path

import cv2
from ultralytics import YOLO

IMAGE = Path(
    "datasets/road_damage/processed/images/val/India_000209.jpg"
)
LABELS = Path(
    "annotation_audit/manual_labels/India_000209.txt"
)
MODEL = Path("models/best.pt")

CONFIDENCE = 0.10

# Load image
image = cv2.imread(str(IMAGE))
height, width = image.shape[:2]

# Draw manual ground-truth boxes in GREEN
with open(LABELS, "r") as file:
    for line in file:
        values = list(map(float, line.split()))
        cls, xc, yc, w, h = values

        x1 = int((xc - w / 2) * width)
        y1 = int((yc - h / 2) * height)
        x2 = int((xc + w / 2) * width)
        y2 = int((yc + h / 2) * height)

        cv2.rectangle(
            image, (x1, y1), (x2, y2),
            (0, 255, 0), 2
        )

        cv2.putText(
            image, "MANUAL",
            (x1, max(20, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (0, 255, 0), 2
        )

# Run YOLO
model = YOLO(str(MODEL))

result = model.predict(
    source=str(IMAGE),
    conf=CONFIDENCE,
    imgsz=640,
    device="cpu",
    verbose=False,
)[0]

# Draw predictions in RED
for box in result.boxes:
    x1, y1, x2, y2 = map(
        int, box.xyxy[0].tolist()
    )

    cls = int(box.cls.item())
    confidence = float(box.conf.item())
    name = model.names[cls]

    cv2.rectangle(
        image, (x1, y1), (x2, y2),
        (0, 0, 255), 2
    )

    cv2.putText(
        image,
        f"{name} {confidence:.2f}",
        (x1, min(height - 5, y2 + 18)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45, (0, 0, 255), 2
    )

# Save comparison
output = Path(
    "runs/civiclens/prototype_test/India_000209_comparison.jpg"
)

output.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(output), image)

print("COMPARISON SAVED:", output)
print("Manual boxes: 6")
print("Model predictions:", len(result.boxes))
