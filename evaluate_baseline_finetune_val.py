
from pathlib import Path
from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parent

MODEL_PATH = PROJECT / "models" / "best.pt"
DATASET_PATH = (
    PROJECT / "datasets" / "road_damage"
    / "manual_finetune_v1" / "dataset.yaml"
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not DATASET_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

print("=" * 55)
print("CIVICLENS - BASELINE VALIDATION")
print("=" * 55)
print("Model:", MODEL_PATH)
print("Validation dataset:", DATASET_PATH)
print("Images: 616")
print("\nLoading existing baseline model...")

model = YOLO(str(MODEL_PATH))

print("\nRunning validation...")
results = model.val(
    data=str(DATASET_PATH),
    split="val",
    imgsz=640,
    batch=4,
    device="cpu",
    workers=2,
    plots=True,
    project=str(PROJECT / "runs" / "civiclens"),
    name="baseline_on_finetune_val",
    exist_ok=False,
    verbose=True,
)

print("\n" + "=" * 55)
print("BASELINE VALIDATION COMPLETED")
print("=" * 55)
print("Precision:", round(float(results.box.mp), 4))
print("Recall:", round(float(results.box.mr), 4))
print("mAP50:", round(float(results.box.map50), 4))
print("mAP50-95:", round(float(results.box.map), 4))
print("\nResults saved under:")
print("runs/civiclens/baseline_on_finetune_val")
print("=" * 55)
