
from ultralytics import YOLO
from pathlib import Path

print("=" * 45)
print("       CIVICLENS - AI INFERENCE TEST")
print("=" * 45)

# Load our trained model
MODEL_PATH = (
    "runs/detect/runs/civiclens/"
    "baseline_pilot/weights/best.pt"
)

IMAGE_PATH = "bus.jpg"

print("\n[1] Loading trained CivicLens model...")

model = YOLO(MODEL_PATH)

print("[SUCCESS] Model loaded!")

# Run object detection
print("\n[2] Analysing road image...")

results = model.predict(
    source=IMAGE_PATH,
    conf=0.25,
    imgsz=640,
    device="cpu",
    save=True,
    project="runs/civiclens",
    name="first_inference",
    exist_ok=True
)

# Display detection results
print("\n[3] DETECTION RESULTS")

for result in results:
    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        print("No road damage detected.")
        continue

    for box in boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        class_name = model.names[class_id]

        print(
            f"Object: {class_name} | "
            f"Confidence: {confidence:.2%}"
        )

    print(f"\nTotal detections: {len(boxes)}")

print("\nINFERENCE COMPLETED!")
print("=" * 45)
