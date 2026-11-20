"""
CivicLens: evaluate the 30 manually annotated validation images.

Run from the CivicLens project root:
    .\.venv\Scripts\python.exe .\evaluate_manual_set.py

This script does NOT modify model weights or dataset labels.
It compares predictions against the separate LabelImg audit labels.
"""

from collections import defaultdict
from pathlib import Path
import csv
import json

import numpy as np
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best.pt"
IMAGE_DIR = ROOT / "datasets" / "road_damage" / "processed" / "images" / "val"
LABEL_DIR = ROOT / "annotation_audit" / "manual_labels"
OUT_DIR = ROOT / "runs" / "civiclens" / "manual_set_evaluation"

CONFIDENCE_THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25]
NMS_IOU_THRESHOLDS = [0.30, 0.40, 0.50, 0.60, 0.70]
MATCH_IOU = 0.50
INFERENCE_CONFIDENCE_FLOOR = 0.001
IMAGE_SIZE = 640
MAX_DETECTIONS = 300

CLASS_NAMES = {
    0: "longitudinal_crack",
    1: "transverse_crack",
    2: "alligator_crack",
    3: "pothole",
}

def load_yolo_labels(label_path):
    """Read normalized YOLO labels: class x_center y_center width height."""
    boxes = []
    if not label_path.exists():
        return boxes

    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        parts = line.strip().split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(
                f"{label_path.name}, line {line_number}: expected 5 values"
            )

        class_id = int(float(parts[0]))
        values = [float(value) for value in parts[1:]]
        if class_id not in CLASS_NAMES:
            raise ValueError(
                f"{label_path.name}, line {line_number}: unknown class {class_id}"
            )

        xc, yc, width, height = values
        boxes.append({
            "class_id": class_id,
            "box": [xc - width / 2, yc - height / 2,
                    xc + width / 2, yc + height / 2],
        })
    return boxes


def box_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)

    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def match_predictions(gt_boxes, predictions, confidence_threshold):
    """Greedy, class-aware, one-to-one matching by descending confidence."""
    selected = [
        pred for pred in predictions
        if pred["confidence"] >= confidence_threshold
    ]
    selected.sort(key=lambda item: item["confidence"], reverse=True)

    matched_gt = set()
    true_positives = 0
    false_positives = 0

    for pred in selected:
        best_index = None
        best_iou = 0.0

        for gt_index, gt in enumerate(gt_boxes):
            if gt_index in matched_gt:
                continue
            if gt["class_id"] != pred["class_id"]:
                continue

            overlap = box_iou(gt["box"], pred["box"])
            if overlap > best_iou:
                best_iou = overlap
                best_index = gt_index

        if best_index is not None and best_iou >= MATCH_IOU:
            matched_gt.add(best_index)
            true_positives += 1
        else:
            false_positives += 1

    false_negatives = len(gt_boxes) - len(matched_gt)
    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives else 0.0
    )
    return {
        "ground_truth": len(gt_boxes),
        "predictions": len(selected),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
    }


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    if not LABEL_DIR.is_dir():
        raise FileNotFoundError(f"Manual labels folder not found: {LABEL_DIR}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    label_files = sorted(LABEL_DIR.glob("*.txt"))
    if not label_files:
        raise FileNotFoundError(f"No .txt manual labels found in {LABEL_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    label_files = sorted(LABEL_DIR.glob("*.txt"))
    if not label_files:
        raise FileNotFoundError(f"No .txt manual labels found in {LABEL_DIR}")

    samples = []
    missing_images = []
    for label_path in label_files:
        image_path = None
        for extension in (".jpg", ".jpeg", ".png", ".JPG", ".PNG"):
            candidate = IMAGE_DIR / (label_path.stem + extension)
            if candidate.is_file():
                image_path = candidate
                break

        if image_path is None:
            missing_images.append(label_path.name)
            continue

        with Image.open(image_path) as image:
            image_width, image_height = image.size

        gt = load_yolo_labels(label_path)
        samples.append({
            "image_path": image_path,
            "label_path": label_path,
            "width": image_width,
            "height": image_height,
            "gt": gt,
        })

    if not samples:
        raise RuntimeError("No matching image/label pairs were found.")

    print("\nCIVICLENS — MANUAL ANNOTATION EVALUATION")
    print("=" * 52)
    print(f"Manual label files found: {len(label_files)}")
    print(f"Image/label pairs evaluated: {len(samples)}")
    print(f"Missing matching images: {len(missing_images)}")
    print(f"Ground-truth boxes: {sum(len(s['gt']) for s in samples)}")
    print(f"Model: {MODEL_PATH}")
    print(f"Matching IoU threshold: {MATCH_IOU:.2f}")
    print("\nLoading model...")

    model = YOLO(str(MODEL_PATH))
    print("Model classes:", model.names)

    # Cache raw predictions separately for each NMS IoU setting.
    all_results = []
    per_image_results = []

    for nms_iou in NMS_IOU_THRESHOLDS:
        print(f"\nRunning inference with NMS IoU={nms_iou:.2f} ...")
        predictions_by_image = {}

        for index, sample in enumerate(samples, start=1):
            result = model.predict(
                source=str(sample["image_path"]),
                conf=INFERENCE_CONFIDENCE_FLOOR,
                iou=nms_iou,
                imgsz=IMAGE_SIZE,
                device="cpu",
                max_det=MAX_DETECTIONS,
                verbose=False,
            )[0]

            predictions = []
            if result.boxes is not None:
                for box in result.boxes:
                    class_id = int(box.cls.item())
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    predictions.append({
                        "class_id": class_id,
                        "confidence": float(box.conf.item()),
                        "box": [
                            x1 / sample["width"],
                            y1 / sample["height"],
                            x2 / sample["width"],
                            y2 / sample["height"],
                        ],
                    })

            predictions_by_image[sample["image_path"].name] = predictions

            if index % 5 == 0 or index == len(samples):
                print(f"  Processed {index}/{len(samples)} images")

        for conf_threshold in CONFIDENCE_THRESHOLDS:
            totals = defaultdict(int)

            for sample in samples:
                image_name = sample["image_path"].name
                metrics = match_predictions(
                    sample["gt"],
                    predictions_by_image[image_name],
                    conf_threshold,
                )

                for key in (
                    "ground_truth", "predictions", "true_positives",
                    "false_positives", "false_negatives"
                ):
                    totals[key] += metrics[key]

                    per_image_results.append({
                    "image": image_name,
                    "nms_iou": nms_iou,
                    "confidence_threshold": conf_threshold,
                    **metrics,
                })

            tp = totals["true_positives"]
            fp = totals["false_positives"]
            fn = totals["false_negatives"]
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall else 0.0
            )

            all_results.append({
                "nms_iou": nms_iou,
                "confidence_threshold": conf_threshold,
                **dict(totals),
                "precision": precision,
                "recall": recall,
                "f1": f1,
            })

    summary_path = OUT_DIR / "summary.csv"
    per_image_path = OUT_DIR / "per_image.csv"
    json_path = OUT_DIR / "summary.json"

    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_results[0].keys()))
        writer.writeheader()
        writer.writerows(all_results)

    with per_image_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(per_image_results[0].keys())
        )
        writer.writeheader()
        writer.writerows(per_image_results)

    # Rank by F1, then precision. This is a diagnostic ranking, not
    # an automatic deployment decision.
    ranked = sorted(
        all_results,
        key=lambda row: (row["f1"], row["precision"], row["recall"]),
        reverse=True,
    )
    json_path.write_text(
        json.dumps({
            "match_iou": MATCH_IOU,
            "images_evaluated": len(samples),
            "manual_label_files_found": len(label_files),
            "missing_images": missing_images,
            "ranked_configurations": ranked,
        }, indent=2),
        encoding="utf-8",
    )

    print("\nRESULTS — RANKED BY F1")
    print("=" * 72)
    print(
        f"{'NMS IoU':>8} {'Conf':>7} {'Pred':>7} {'TP':>6} "
        f"{'FP':>6} {'FN':>6} {'Prec':>8} {'Recall':>8} {'F1':>8}"
    )
    for row in ranked:
        print(
            f"{row['nms_iou']:>8.2f} "
            f"{row['confidence_threshold']:>7.2f} "
            f"{row['predictions']:>7} "
            f"{row['true_positives']:>6} "
            f"{row['false_positives']:>6} "
            f"{row['false_negatives']:>6} "
            f"{row['precision']:>8.3f} "
            f"{row['recall']:>8.3f} "
            f"{row['f1']:>8.3f}"
        )

    print("\nSaved:")
    print(summary_path)
    print(per_image_path)
    print(json_path)
    print("\nNo model weights or annotation files were modified.")


if __name__ == "__main__":
    main()


