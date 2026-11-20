
from pathlib import Path
import shutil

# --------------------------------------------------
# CivicLens - Manual Fine-Tuning Dataset Preparation
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

SOURCE = PROJECT_DIR / "datasets" / "road_damage" / "processed"
MANUAL = PROJECT_DIR / "annotation_audit" / "manual_labels"
DEST = PROJECT_DIR / "datasets" / "road_damage" / "manual_finetune_v1"

CLASS_NAMES = [
    "longitudinal_crack",
    "transverse_crack",
    "alligator_crack",
    "pothole",
]

# Original labels can have tiny floating-point rounding
# deviations. This tolerance validates them without
# modifying the original annotation files.
TOLERANCE = 0.00001


def get_files(folder, extensions):
    return {
        p.stem: p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    }


def validate_label(path):
    box_count = 0

    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(
                f"{path.name}:{line_number}: expected 5 values"
            )

        try:
            class_id = int(parts[0])
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            raise ValueError(
                f"{path.name}:{line_number}: invalid numeric value"
            )

        if class_id not in range(len(CLASS_NAMES)):
            raise ValueError(
                f"{path.name}:{line_number}: invalid class ID {class_id}"
            )

        if not all(0 <= value <= 1 for value in (x, y, w, h)):
            # Tiny boundary rounding is checked separately below.
            if not (
                -TOLERANCE <= x <= 1 + TOLERANCE
                and -TOLERANCE <= y <= 1 + TOLERANCE
                and 0 < w <= 1 + TOLERANCE
                and 0 < h <= 1 + TOLERANCE
            ):
                raise ValueError(
                    f"{path.name}:{line_number}: invalid normalized values"
                )

        if w <= 0 or h <= 0:
            raise ValueError(
                f"{path.name}:{line_number}: width/height must be positive"
            )

        if (
            x - w / 2 < -TOLERANCE
            or x + w / 2 > 1 + TOLERANCE
            or y - h / 2 < -TOLERANCE
            or y + h / 2 > 1 + TOLERANCE
        ):
            raise ValueError(
                f"{path.name}:{line_number}: box outside image"
            )

        box_count += 1

    return box_count


def copy_pair(image, label, image_dest, label_dest):
    shutil.copy2(image, image_dest / image.name)
    shutil.copy2(label, label_dest / label.name)


def main():
    train_images_dir = SOURCE / "images" / "train"
    train_labels_dir = SOURCE / "labels" / "train"
    val_images_dir = SOURCE / "images" / "val"
    val_labels_dir = SOURCE / "labels" / "val"

    manual_images = get_files(val_images_dir, {".jpg", ".jpeg", ".png"})
    manual_labels = {
    p.stem: p
    for p in MANUAL.glob("India_*.txt")
    if p.is_file()
}

    train_images = get_files(train_images_dir, {".jpg", ".jpeg", ".png"})
    train_labels = get_files(train_labels_dir, {".txt"})

    val_images = get_files(val_images_dir, {".jpg", ".jpeg", ".png"})
    val_labels = get_files(val_labels_dir, {".txt"})

    if not MANUAL.exists():
        raise FileNotFoundError(f"Manual labels folder not found: {MANUAL}")

    if not train_images or not val_images:
        raise RuntimeError("Original train/validation images were not found.")

    if set(train_images) != set(train_labels):
        raise RuntimeError("Training image/label filenames do not match.")

    if set(val_images) != set(val_labels):
        raise RuntimeError("Validation image/label filenames do not match.")

    if not manual_labels:
        raise RuntimeError("No manual annotation files were found.")

    manual_stems = set(manual_labels)

    missing_images = manual_stems - set(val_images)
    if missing_images:
        raise RuntimeError(
            f"Manual labels have no matching validation images: "
            f"{sorted(missing_images)}"
        )

    overlap = manual_stems & set(train_images)
    if overlap:
        raise RuntimeError(
            f"Manual images already exist in training data: {sorted(overlap)}"
        )

    if DEST.exists():
        raise FileExistsError(
            f"Destination already exists: {DEST}\n"
            "Rename or remove the experimental folder before rerunning."
        )

    print("Validating original training labels...")
    for label in train_labels.values():
        validate_label(label)

    print("Validating original validation labels...")
    for label in val_labels.values():
        validate_label(label)

    print("Validating manual annotations...")
    manual_box_count = 0
    for label in manual_labels.values():
        manual_box_count += validate_label(label)

    # All validation is complete. Now create the new dataset.
    for split in ("train", "val"):
        (DEST / "images" / split).mkdir(parents=True, exist_ok=True)
        (DEST / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Copy the original training data unchanged.
    for stem in sorted(train_images):
        copy_pair(
            train_images[stem],
            train_labels[stem],
            DEST / "images" / "train",
            DEST / "labels" / "train",
        )

    # Add the 29 manually annotated images to training.
    # Their manual labels replace their original validation labels.
    for stem in sorted(manual_stems):
        copy_pair(
            val_images[stem],
            manual_labels[stem],
            DEST / "images" / "train",
            DEST / "labels" / "train",
        )

    # Keep all other validation images and original labels.
    for stem in sorted(set(val_images) - manual_stems):
        copy_pair(
            val_images[stem],
            val_labels[stem],
            DEST / "images" / "val",
            DEST / "labels" / "val",
        )

    yaml_path = DEST / "dataset.yaml"
    yaml_content = (
        f"path: {DEST.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
    )

    for class_id, class_name in enumerate(CLASS_NAMES):
        yaml_content += f"  {class_id}: {class_name}\n"

    yaml_path.write_text(yaml_content, encoding="utf-8")

    print("\n" + "=" * 48)
    print("CIVICLENS EXPERIMENTAL DATASET CREATED")
    print("=" * 48)
    print(f"Original training images: {len(train_images)}")
    print(f"Manual images added:      {len(manual_stems)}")
    print(f"Manual annotation boxes:  {manual_box_count}")
    print(f"New training images:      {len(train_images) + len(manual_stems)}")
    print(f"New validation images:    {len(val_images) - len(manual_stems)}")
    print(f"\nDataset YAML: {yaml_path}")
    print("\nOriginal dataset files were not modified.")


if __name__ == "__main__":
    main()
