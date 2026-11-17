
from ultralytics import YOLO
import torch
import time

print("=" * 45)
print("       CIVICLENS - AI ENGINE TEST")
print("=" * 45)

# 1. Check computing device
print("\n[1] Initialising AI engine...")
print("PyTorch version:", torch.__version__)
print("Computing device: CPU")

# 2. Load pretrained model
print("\n[2] Loading YOLO26n model...")
model = YOLO("yolo26n.pt")

print("Model loaded successfully!")

# 3. Run object detection
print("\n[3] Analysing sample image...")

start_time = time.perf_counter()

results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    imgsz=416,
    device="cpu",
    conf=0.50,
    save=True,
    project="runs/civiclens",
    name="first_test",
    exist_ok=True,
    verbose=False
)

elapsed = time.perf_counter() - start_time

# 4. Display detection results
print("\n[4] DETECTION RESULTS")
print("-" * 45)

for result in results:
    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            object_name = model.names[class_id]

            print(
                f"Object: {object_name:15} "
                f"Confidence: {confidence:.2%}"
            )

    print("\nTotal detected objects:", len(result.boxes))

# 5. Performance information
print("\n[5] PERFORMANCE")
print("-" * 45)
print(f"Total inference pipeline time: {elapsed:.2f} seconds")

print("\nAnnotated image saved in:")
print("runs/civiclens/first_test/")

print("\nCIVICLENS AI TEST COMPLETED!")
print("=" * 45)
