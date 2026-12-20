"""Random perspective-warp augmentation of the training set, with labels kept consistent.

    uv run python data/augment_perspective.py --source train_sft           # -> train_sft_perspective.json + train_images_perspective/
    uv run python data/augment_perspective.py --source train_sft_correct   # -> train_sft_perspective_correct.json + ..._correct/

A mild warp (scale 0.05-0.1) is applied. A single slot must stay fully visible.
With several slots, any slot less than 99 % visible is dropped from the label,
although it may still be readable in the image. The slots that are kept must not
touch the image border, where a number could be cut off. Otherwise the warp is
retried, up to ``--retries`` times, and finally the original image is kept.

Like the crops, these images are not used for SFT but probe the model, and the
mined cases can enter the DPO pairs (see augment_crop.py).
"""

from __future__ import annotations

import argparse
import json
import os
import random

import albumentations as A
import cv2
import numpy as np
from tqdm import tqdm

from park_slot_seer.io import dump_json, load_json, parse_slots


def to_pixels(b: list[float], w: int, h: int) -> list[float]:
    x1, y1, x2, y2 = b[0] * w / 1000, b[1] * h / 1000, b[2] * w / 1000, b[3] * h / 1000
    return [x1, y1, max(x2, x1 + 1.0), max(y2, y1 + 1.0)]


def to_norm(b: list[float], w: int, h: int) -> list[int]:
    x1, y1, x2, y2 = (int(np.clip(v * 1000 / s, 0, 1000)) for v, s in zip(b, (w, h, w, h)))
    return [x1, y1, x2 if x2 > x1 else min(1000, x1 + 1), y2 if y2 > y1 else min(1000, y1 + 1)]


def warp_sample(img: np.ndarray, slots: list[dict], retries: int = 30) -> tuple[np.ndarray, list[dict]]:
    h, w = img.shape[:2]
    boxes, labels = [], []
    for s in slots:
        b = to_pixels(s["bbox_2d"], w, h)
        if b[2] > b[0] and b[3] > b[1]:
            boxes.append(b)
            labels.append(s["text_content"])
    if not boxes:
        return img, slots

    transform = A.Compose(
        [A.Perspective(scale=(0.05, 0.1), keep_size=True, p=1.0)],
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"],
                                 min_visibility=1.0 if len(boxes) == 1 else 0.99,
                                 clip=True, min_width=1.0, min_height=1.0),
        seed=random.randint(0, 2**31 - 1),  # per-sample seed drawn from the seeded `random`
    )
    for _ in range(retries):
        try:
            t = transform(image=img, bboxes=boxes, labels=labels)
        except ValueError:
            continue
        tb = t["bboxes"]
        if len(tb) == 0 or any(b[0] <= 1 or b[1] <= 1 or b[2] >= w - 1 or b[3] >= h - 1 for b in tb):
            continue
        return t["image"], [{"text_content": lab, "bbox_2d": to_norm(b, w, h)} for b, lab in zip(tb, t["labels"])]
    return img, slots


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["train_sft", "train_sft_correct"], required=True)
    ap.add_argument("--data-dir", default="data/parking")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--retries", type=int, default=30)
    args = ap.parse_args(argv)

    suffix = "_correct" if args.source.endswith("_correct") else ""
    image_dir = f"train_images_perspective{suffix}"
    output_json = os.path.join(args.data_dir, f"train_sft_perspective{suffix}.json")
    os.makedirs(os.path.join(args.data_dir, image_dir), exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)

    out = []
    for item in tqdm(load_json(os.path.join(args.data_dir, f"{args.source}.json")), desc="perspective"):
        src = os.path.join(args.data_dir, item["images"][0])
        img = cv2.imread(src) if os.path.exists(src) else None
        if img is None:
            continue
        slots = parse_slots(item["conversations"][1]["value"])
        new_img, new_slots = warp_sample(img, slots, args.retries) if slots else (img, [])
        rel_path = f"{image_dir}/persp_{os.path.basename(src)}"
        cv2.imwrite(os.path.join(args.data_dir, rel_path), new_img)
        out.append({
            "conversations": [item["conversations"][0], {"from": "gpt", "value": json.dumps(new_slots, ensure_ascii=False)}],
            "images": [rel_path],
        })

    dump_json(out, output_json)
    print(f"{len(out)} samples -> {output_json}, images in {image_dir}/")


if __name__ == "__main__":
    main()
