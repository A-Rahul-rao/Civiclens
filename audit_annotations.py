from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

images_dir = Path("datasets/road_damage/processed/images/val")
labels_dir = Path("datasets/road_damage/processed/labels/val")
output_dir = Path("runs/civiclens/annotation_audit")

output_dir.mkdir(parents=True, exist_ok=True)

names = [
    "India_000014", "India_000038", "India_000055",
    "India_000057", "India_000109", "India_000125",
    "India_000126", "India_000173", "India_000174",
    "India_000191", "India_000199", "India_000209",
    "India_000230", "India_000232", "India_000268"
]

classes = [
    "longitudinal_crack",
    "transverse_crack",
    "alligator_crack",
    "pothole"
]

colors = ["blue", "orange", "white", "cyan"]

font = ImageFont.truetype("arial.ttf", 13)

tile_w, tile_h = 480, 340
columns = 3
rows = (len(names) + columns - 1) // columns

canvas = Image.new(
    "RGB",
    (columns * tile_w, rows * tile_h),
    "#252525"
)

draw = ImageDraw.Draw(canvas)

for index, name in enumerate(names):

    image_path = images_dir / f"{name}.jpg"
    label_path = labels_dir / f"{name}.txt"

    if not image_path.exists():
        print("MISSING IMAGE:", name)
        continue

    image = Image.open(image_path).convert("RGB")
    original_w, original_h = image.size

    image.thumbnail((tile_w - 12, tile_h - 35))

    tile = Image.new("RGB", (tile_w, tile_h), "#333333")

    x_offset = (tile_w - image.width) // 2
    y_offset = 28

    tile.paste(image, (x_offset, y_offset))

    d = ImageDraw.Draw(tile)

    d.text((6, 5), name, fill="white", font=font)

    if label_path.exists():

        for line in label_path.read_text().splitlines():

            values = line.split()

            if len(values) != 5:
                print("INVALID LABEL:", name, line)
                continue

            cls, xc, yc, bw, bh = map(float, values)

            cls = int(cls)

            x1 = (xc - bw / 2) * original_w
            y1 = (yc - bh / 2) * original_h
            x2 = (xc + bw / 2) * original_w
            y2 = (yc + bh / 2) * original_h

            scale_x = image.width / original_w
            scale_y = image.height / original_h

            x1 = x_offset + x1 * scale_x
            x2 = x_offset + x2 * scale_x
            y1 = y_offset + y1 * scale_y
            y2 = y_offset + y2 * scale_y

            color = colors[cls]

            d.rectangle(
                (x1, y1, x2, y2),
                outline=color,
                width=3
            )

            d.text(
                (x1, max(28, y1 - 16)),
                classes[cls],
                fill=color,
                font=font
            )

    else:
        print("MISSING LABEL:", name)

    col = index % columns
    row = index // columns

    canvas.paste(tile, (col * tile_w, row * tile_h))

output_path = output_dir / "ground_truth_montage.jpg"

canvas.save(output_path, quality=95)

print("\nAUDIT MONTAGE CREATED!")
print(output_path.resolve())
