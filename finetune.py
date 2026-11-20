
from pathlib import Path
from ultralytics import YOLO

# ============================================
# CIVICLENS - CONTROLLED FINE-TUNING EXPERIMENT
# ============================================

PROJECT = Path(__file__).resolve().parent

MODEL_PATH = PROJECT / "models" / "best.pt"

DATASET_PATH = (
    PROJECT
    / "datasets"
    / "road_damage"
    / "manual_finetune_v1"
    / "dataset.yaml"
)

OUTPUT_PROJECT = PROJECT / "runs" / "civiclens"

EXPERIMENT_NAME = "manual_finetune_v1"

EPOCHS = 10
IMAGE_SIZE = 640
BATCH_SIZE = 4

print("=" * 55)
print("       CIVICLENS MODEL FINE-TUNING")
print("=" * 55)

# Check required files
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not DATASET_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

print("\n[1] Loading existing baseline checkpoint...")
print(f"Checkpoint: {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))

print("[SUCCESS] Baseline checkpoint loaded!")

print("\n[2] Starting controlled fine-tuning...")
print(f"Dataset: {DATASET_PATH}")
print(f"Epochs: {EPOCHS}")
print(f"Image size: {IMAGE_SIZE}")
print(f"Batch size: {BATCH_SIZE}")
print("Device: CPU")

results = model.train(
    data=str(DATASET_PATH),

    epochs=EPOCHS,
    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,

    device="cpu",
    workers=2,
    cache=False,

    # Conservative fine-tuning settings
    optimizer="AdamW",
    lr0=0.0005,
    lrf=0.01,
    weight_decay=0.0005,
    warmup_epochs=1,
    cos_lr=True,

    # Reduce overfitting risk
    patience=4,
    close_mosaic=3,

    # Reproducibility
    seed=42,
    deterministic=True,

    # Experiment isolation
    project=str(OUTPUT_PROJECT),
    name=EXPERIMENT_NAME,
    exist_ok=False,

    plots=True,
    verbose=True,
)

print("\n[3] FINE-TUNING COMPLETED!")
print("=" * 55)
print("Experiment:", EXPERIMENT_NAME)
print("Results:", OUTPUT_PROJECT / EXPERIMENT_NAME)
print(
    "Best checkpoint:",
    OUTPUT_PROJECT / EXPERIMENT_NAME / "weights" / "best.pt"
)
print("=" * 55)
