
"""
CivicLens Annotation Quality Auditor v2.0

Purpose:
    Validate manually created YOLO annotation files.

Safety:
    This program is READ-ONLY.
    It never modifies original annotation files.
"""

from pathlib import Path
from collections import Counter
import math


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

LABEL_DIR = (
    PROJECT_DIR
    / "annotation_audit"
    / "manual_labels"
)

CLASS_NAMES = {
    0: "longitudinal_crack",
    1: "transverse_crack",
    2: "alligator_crack",
    3: "pothole",
}

# Floating-point tolerance for bounding-box boundaries.
TOLERANCE = 1e-6


# ============================================================
# 2. ANNOTATION FILE VALIDATION
# ============================================================

def audit_file(file_path):
    """Validate one YOLO annotation file."""

    errors = []
    class_counts = Counter()
    seen_boxes = set()

    box_count = 0
    duplicate_count = 0
    empty_file = False

    try:
        with file_path.open("r", encoding="utf-8") as file:
            lines = file.readlines()

    except (OSError, UnicodeError) as error:
        return {
            "errors": [f"Unable to read file: {error}"],
            "classes": class_counts,
            "boxes": 0,
            "duplicates": 0,
            "empty": False,
        }

    # Empty annotation files are recorded separately.
    if not lines or not any(line.strip() for line in lines):
        empty_file = True

    for line_number, line in enumerate(lines, start=1):

        values = line.split()

        # Ignore blank lines.
        if not values:
            continue

        # YOLO format:
        # class_id x_center y_center width height

        if len(values) != 5:
            errors.append(
                f"Line {line_number}: expected 5 values, "
                f"found {len(values)}"
            )
            continue

        # Validate class ID.
        try:
            class_id = int(values[0])

        except ValueError:
            errors.append(
                f"Line {line_number}: invalid class ID"
            )
            continue

        if class_id not in CLASS_NAMES:
            errors.append(
                f"Line {line_number}: unknown class ID "
                f"{class_id}"
            )
            continue

        # Convert coordinates into floating-point numbers.
        try:
            x, y, width, height = map(float, values[1:])

        except ValueError:
            errors.append(
                f"Line {line_number}: non-numeric coordinates"
            )
            continue

        coordinates = [x, y, width, height]

        # Reject NaN and infinite values.
        if not all(math.isfinite(value) for value in coordinates):
            errors.append(
                f"Line {line_number}: non-finite coordinate"
            )
            continue

        # Normalized YOLO coordinates must be between 0 and 1.
        if not all(0 <= value <= 1 for value in coordinates):
            errors.append(
                f"Line {line_number}: coordinate outside [0, 1]"
            )
            continue

        # Bounding-box dimensions must be positive.
        if width <= 0 or height <= 0:
            errors.append(
                f"Line {line_number}: non-positive box dimensions"
            )
            continue

        # Calculate bounding-box boundaries.
        left = x - width / 2
        right = x + width / 2
        top = y - height / 2
        bottom = y + height / 2

        # Allow tiny floating-point rounding differences.
        if (
            left < -TOLERANCE
            or right > 1 + TOLERANCE
            or top < -TOLERANCE
            or bottom > 1 + TOLERANCE
        ):
            errors.append(
                f"Line {line_number}: box extends beyond image"
            )

        # Detect duplicate boxes using numeric values.
        box_key = (
            class_id,
            round(x, 8),
            round(y, 8),
            round(width, 8),
            round(height, 8),
        )

        if box_key in seen_boxes:
            duplicate_count += 1

        seen_boxes.add(box_key)

        # Count valid annotation rows.
        class_counts[class_id] += 1
        box_count += 1

    return {
        "errors": errors,
        "classes": class_counts,
        "boxes": box_count,
        "duplicates": duplicate_count,
        "empty": empty_file,
    }


# ============================================================
# 3. MAIN AUDIT FUNCTION
# ============================================================

def main():

    print("=" * 65)
    print("CIVICLENS ANNOTATION QUALITY AUDITOR v2.0")
    print("=" * 65)

    # Check annotation directory.
    if not LABEL_DIR.is_dir():
        print("\nERROR: Annotation directory not found.")
        print(f"Expected location: {LABEL_DIR}")
        return

    # Find annotation files, excluding classes.txt.
    files = sorted(
        file
        for file in LABEL_DIR.glob("*.txt")
        if file.name.lower() != "classes.txt"
    )

    if not files:
        print("\nNo annotation files found.")
        return

    # Overall statistics.
    total_boxes = 0
    total_errors = 0
    total_duplicates = 0
    empty_files = 0

    overall_classes = Counter()

    print(f"\nAnnotation directory: {LABEL_DIR}")
    print(f"Files discovered: {len(files)}")

    print("\n" + "-" * 65)
    print("INDIVIDUAL FILE RESULTS")
    print("-" * 65)

    # Inspect every annotation file.
    for file_path in files:

        result = audit_file(file_path)

        errors = result["errors"]
        boxes = result["boxes"]
        duplicates = result["duplicates"]

        total_boxes += boxes
        total_errors += len(errors)
        total_duplicates += duplicates
        overall_classes.update(result["classes"])

        if result["empty"]:
            empty_files += 1

        print(f"\nFILE: {file_path.name}")
        print(f"  Bounding boxes: {boxes}")
        print(f"  Validation errors: {len(errors)}")
        print(f"  Duplicate boxes: {duplicates}")

        if result["empty"]:
            print("  INFORMATION: Empty annotation file")

        for error in errors:
            print(f"  WARNING: {error}")

    # ========================================================
    # 4. FINAL AUDIT SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print("FINAL AUDIT SUMMARY")
    print("=" * 65)

    print(f"Files inspected: {len(files)}")
    print(f"Total bounding boxes: {total_boxes}")
    print(f"Total validation errors: {total_errors}")
    print(f"Potential duplicate boxes: {total_duplicates}")
    print(f"Empty annotation files: {empty_files}")

    # ========================================================
    # 5. CLASS DISTRIBUTION
    # ========================================================

    print("\n" + "-" * 65)
    print("CLASS DISTRIBUTION")
    print("-" * 65)

    for class_id, class_name in CLASS_NAMES.items():

        count = overall_classes[class_id]

        percentage = (
            (count / total_boxes) * 100
            if total_boxes > 0
            else 0
        )

        print(
            f"{class_id} | {class_name:<20} "
            f"| {count:>4} boxes "
            f"| {percentage:>6.2f}%"
        )

    # ========================================================
    # 6. AUDIT CONCLUSION
    # ========================================================

    print("\n" + "=" * 65)

    if total_errors == 0 and total_duplicates == 0:
        print("RESULT: No structural validation errors detected.")

    else:
        print("RESULT: Review the reported validation findings.")

    print("Original annotation files were NOT modified.")
    print("AUDIT COMPLETE.")
    print("=" * 65)


# ============================================================
# 7. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
