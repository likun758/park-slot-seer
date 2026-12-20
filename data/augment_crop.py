"""Random-crop augmentation of the training set, with labels kept consistent.

    uv run python data/augment_crop.py --source train_sft           # -> train_sft_cut.json + train_images_cut/
    uv run python data/augment_crop.py --source train_sft_correct   # -> train_sft_cut_correct.json + train_images_cut_correct/

* Single-slot images: a crop window that always contains the slot, centred on it.
* Multi-slot images: a random crop of 60-90 % of the image. Slots that end up less
  than 95 % visible are dropped, so an image can lose some of its numbers.
* Up to ``--retries`` attempts are made to keep at least one slot; otherwise the
  original image is kept.

The augmented images are not used for SFT. The fine-tuned model has memorised the
training images, so it is run on these unseen variants instead, to expose wrong
labels (sft/mine_badcases.sh) and hard cases (dpo/mine_hardcases.sh); the mined
cases can then enter the DPO pairs (dpo/build_dpo_data.py).

A dropped slot may still be readable in the image, so the model can "find" a slot
that the label no longer has. Such cases are not model errors; see the
``--augment-filter`` option of dpo/build_dpo_data.py.
"""

from __future__ import annotations

import argparse
import json
import os
import random

import albumentations as A
import numpy as np
from PIL import Image

from park_slot_seer.io import dump_json, load_json, parse_slots


def safe_crop_window(bbox: list[float], w: int, h: int, min_ratio: float = 0.6) -> tuple[int, int, int, int]:
    """A crop window in pixels that contains ``bbox`` (0-1000 coordinates)."""
    x1, y1, x2, y2 = bbox[0] * w / 1000, bbox[1] * h / 1000, bbox[2] * w / 1000, bbox[3] * h / 1000
    bw, bh = x2 - x1, y2 - y1
    scale = random.uniform(min_ratio, 0.95)
    cw, ch = w * scale, h * scale
    if bw > cw or bh > ch:
        cw, ch = min(w, bw * 1.2), min(h, bh * 1.2)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x_min = int(max(0, min(w - cw, cx - cw / 2)))
    y_min = int(max(0, min(h - ch, cy - ch / 2)))
    return x_min, y_min, int(x_min + cw), int(y_min + ch)


def crop_sample(img: np.ndarray, slots: list[dict], retries: int = 15) -> tuple[np.ndarray, list[dict]]:
    h, w = img.shape[:2]
    bboxes = [[v / 1000 for v in s["bbox_2d"]] for s in slots]
    labels = [s["text_content"] for s in slots]
    params = A.BboxParams(format="albumentations", min_visibility=0.95, label_fields=["labels"])

    out_img, out_boxes, out_labels = img, bboxes, labels
    for _ in range(retries):
        if len(slots) == 1:
            ops = [A.Crop(*safe_crop_window(slots[0]["bbox_2d"], w, h))]
        else:
            scale = random.uniform(0.6, 0.9)
            ops = [A.RandomCrop(height=int(h * scale), width=int(w * scale))]
        # per-sample seed drawn from the seeded `random`, so runs are reproducible
        aug = A.Compose(ops, bbox_params=params, seed=random.randint(0, 2**31 - 1))
        t = aug(image=img, bboxes=bboxes, labels=labels)
        if len(t["bboxes"]) > 0 or not slots:
            out_img, out_boxes, out_labels = t["image"], t["bboxes"], t["labels"]
            break

    new_slots = [
        {"text_content": label, "bbox_2d": [max(0, min(1000, int(round(v * 1000)))) for v in b]}
        for b, label in zip(out_boxes, out_labels)
    ]
    return out_img, new_slots


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["train_sft", "train_sft_correct"], required=True)
    ap.add_argument("--data-dir", default="data/parking")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--retries", type=int, default=15)
    args = ap.parse_args(argv)

    suffix = "_correct" if args.source.endswith("_correct") else ""
    image_dir = f"train_images_cut{suffix}"
    output_json = os.path.join(args.data_dir, f"train_sft_cut{suffix}.json")
    os.makedirs(os.path.join(args.data_dir, image_dir), exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)

    dataset = load_json(os.path.join(args.data_dir, f"{args.source}.json"))
    out = []
    for idx, item in enumerate(dataset):
        src = os.path.join(args.data_dir, item["images"][0])
        if not os.path.exists(src):
            print(f"missing image: {src}")
            continue
        try:
            img = np.array(Image.open(src).convert("RGB"))
            new_img, slots = crop_sample(img, parse_slots(item["conversations"][1]["value"]), args.retries)
        except Exception as e:
            print(f"sample {idx} failed: {e}")
            continue
        name, ext = os.path.splitext(os.path.basename(src))
        rel_path = f"{image_dir}/{name}_cut_{idx}{ext}"
        Image.fromarray(new_img).save(os.path.join(args.data_dir, rel_path), quality=95)
        out.append({
            "conversations": [item["conversations"][0], {"from": "gpt", "value": json.dumps(slots, ensure_ascii=False)}],
            "images": [rel_path],
        })
        if (idx + 1) % 250 == 0:
            print(f"{idx + 1}/{len(dataset)}")

    dump_json(out, output_json)
    print(f"{len(out)} samples -> {output_json}, images in {image_dir}/")


if __name__ == "__main__":
    main()
