"""Run one detector preset on an image. All output boxes use original pixel coordinates."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from detect import Detector
from protocol import ROOT, POLICIES, SPEC

LABELS = ("Bottle", "Bottle cap", "Can")
COLORS = ("#00d79c", "#ffcf40", "#56baff")
BASE = {"A": "M0_42", "B": "M1_42", "C": "M0_42", "D": "M1_42"}


def detect(image, mode, device):
    if mode in BASE:
        model = Detector(ROOT / (BASE[mode] + ".pt"), device)
        rows = model.predict(image, tiled=mode in ("C", "D"))["after"]
        return [p for p in rows if p["score"] >= 0.26753222942352295]

    from pipeline import Pipeline
    from rank import split_by_size
    from verifier import BACKBONE as small
    from context import BACKBONE as large

    for path in (small, large):
        if not path.is_file():
            raise SystemExit(f"Missing {path.name}. See README for the D+ downloads.")
    rows = Pipeline(device, SPEC).predict(image)
    return split_by_size(rows, *image.size, POLICIES[mode])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--mode", choices=[*BASE, *POLICIES], default="D")
    parser.add_argument("--device", choices=["cpu", "0"], default="cpu")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    with Image.open(args.image) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    rows = detect(image, args.mode, args.device)
    draw = ImageDraw.Draw(image)
    size = max(13, round(max(image.size) / 65))
    font = ImageFont.load_default(size=size)
    objects = []
    for p in rows:
        i, score = int(p["cls"]), float(p["score"])
        box = [round(float(x), 2) for x in p["box"]]
        objects.append(dict(label=LABELS[i], class_id=i, score=score, xyxy=box))
        draw.rectangle(box, outline=COLORS[i], width=max(2, size // 7))
        draw.text((box[0], max(0, box[1] - size - 3)), f"{LABELS[i]} {score:.2f}",
                  font=font, fill=COLORS[i], stroke_width=2, stroke_fill="black")
    args.out.mkdir(parents=True, exist_ok=True)
    base = args.image.stem + "_" + args.mode
    photo = args.out / (base + ".jpg")
    data = args.out / (base + ".json")
    if photo.exists() or data.exists():
        raise SystemExit("Output already exists. Choose a different --out directory.")
    image.info.clear()
    image.save(photo, quality=95)
    result = dict(mode=args.mode, size=image.size, objects=objects)
    data.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{args.mode}: {len(objects)} detections. {photo} | {data}")


if __name__ == "__main__":
    main()
