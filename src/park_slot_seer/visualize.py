"""Draw slot boxes and numbers on images.

    pss visualize dpo/results/dpo/test_correct.json --indices 0 10 45 139 255 --output-dir outputs/figures
"""

from __future__ import annotations

import argparse
import os

from PIL import Image, ImageDraw

from .io import load_json

COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]


def draw(image: Image.Image, slots: list[dict], line_width: int = 3) -> Image.Image:
    """Draw 0-1000 normalised ``bbox_2d`` boxes and their ``text_content`` on a copy of ``image``."""
    img = image.convert("RGB").copy()
    w, h = img.size
    canvas = ImageDraw.Draw(img)
    for i, slot in enumerate(slots):
        x1, y1, x2, y2 = (int(v * s / 1000) for v, s in zip(slot["bbox_2d"], (w, h, w, h)))
        color = COLORS[i % len(COLORS)]
        canvas.rectangle([x1, y1, x2, y2], outline=color, width=line_width)
        text = str(slot.get("text_content", ""))
        ty = y1 - 25 if y1 >= 25 else y2 + 5
        tb = canvas.textbbox((x1, ty), text)
        canvas.rectangle([tb[0] - 2, tb[1] - 2, tb[2] + 2, tb[3] + 2], fill=color)
        canvas.text((x1, ty), text, fill=(255, 255, 255))
    return img


def render(predictions: str, indices: list[int], image_root: str, output_dir: str, use_gt: bool = False) -> list[str]:
    records = load_json(predictions)
    os.makedirs(output_dir, exist_ok=True)
    written = []
    for idx in indices:
        r = records[idx]
        img = draw(Image.open(os.path.join(image_root, r["image_path"])), r["gt"] if use_gt else r["pred"])
        out = os.path.join(output_dir, "annotated_" + os.path.basename(r["image_path"]))
        img.save(out)
        written.append(out)
    return written


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="pss visualize", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions")
    ap.add_argument("--indices", type=int, nargs="+", default=[0])
    ap.add_argument("--image-root", default="data/parking")
    ap.add_argument("--output-dir", default="outputs/figures")
    ap.add_argument("--gt", action="store_true", help="draw the ground truth instead of the prediction")
    args = ap.parse_args(argv)
    for path in render(args.predictions, args.indices, args.image_root, args.output_dir, args.gt):
        print(path)


if __name__ == "__main__":
    main()
