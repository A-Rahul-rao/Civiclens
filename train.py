
from ultralytics import YOLO
from pathlib import Path

# =====================================
# CIVICLENS - BASELINE TRAINING
# =====================================

print("=" * 45)
print("       CIVICLENS AI MODEL TRAINING")
print("=" * 45)

DATASET = "datasets/road_damage/processed/dataset.yaml"
MODEL = "yolo26n.pt"

# Load pretrained model
print("\n[1] Loading YOLO26n model...")

model = YOLO(MODEL)

print("[SUCCESS] Model loaded!")

# Start training
print("\n[2] Starting baseline pilot training...")

results = model.train(
    data=DATASET,
    epochs=5,
    imgsz=640,
    batch=4,
    device="cpu",
    workers=2,
    cache=False,
    project="runs/civiclens",
    name="baseline_pilot",
    exist_ok=True,
    plots=True,
    patience=5,
    verbose=True
)

print("\n[3] TRAINING COMPLETED!")
print("=" * 45)
print("Results saved in:")
print("runs/civiclens/baseline_pilot/")
print("=" * 45)
