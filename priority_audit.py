from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

images = Path("datasets/road_damage/processed/images/val")
labels = Path("datasets/road_damage/processed/labels/val")

names = [
    "India_000014",
    "India_000173",
    "India_000209",
    "India_000230"
]

classes = [
    "longitudinal_crack",
    "transverse_crack",
    "alligator_crack",
    "pothole"
]

colors = ["blue", "orange", "white", "cyan"]

try:
    font = ImageFont.truetype("arial.ttf", 20)
except:
    font = ImageFont.load_default()

tiles = []

for name in names:
    path = images / f"{name}.jpg"
    label = labels / f"{name}.txt"

    im = Image.open(path).convert("RGB")
    w, h = im.size
    draw = ImageDraw.Draw(im)

    draw.rectangle((0, 0, 260, 30), fill="black")
    draw.text((5, 5), name, fill="white", font=font)

    if label.exists():
        for line in label.read_text().splitlines():
            c, xc, yc, bw, bh = map(float, line.split())
            c = int(c)

            x1 = (xc - bw/2) * w
            y1 = (yc - bh/2) * h
            x2 = (xc + bw/2) * w
            y2 = (yc + bh/2) * h

            color = colors[c]

            draw.rectangle(
                (x1, y1, x2, y2),
                outline=color,
                width=4
            )

            draw.text(
                (x1, max(30, y1-24)),
                classes[c],
                fill=color,
                font=font
            )

    im.thumbnail((900, 900))
    tiles.append(im.copy())

canvas = Image.new(
    "RGB",
    (900, len(tiles)*900),
    "#252525"
)

for i, tile in enumerate(tiles):
    canvas.paste(tile, (0, i*900))

out = Path("runs/civiclens/annotation_audit/priority_audit.jpg")
canvas.save(out, quality=95)

print("Created:", out.resolve())
