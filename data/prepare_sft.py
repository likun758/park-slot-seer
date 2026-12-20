"""Convert the raw labels to LLaMA-Factory ShareGPT format.

    uv run python data/prepare_sft.py
    # data/parking/train_labels_with_bbox.json -> data/parking/train_sft.json
    # data/parking/test_labels_with_bbox.json  -> data/parking/test.json

Raw boxes are already in 0-1000 coordinates and are rounded to integers. Slots
labelled ``无`` (no readable number) are dropped. Images without any slot keep an
empty ``[]`` answer, so the model also learns to answer with nothing.
"""

from __future__ import annotations

import argparse
import json
import os

from park_slot_seer.io import dump_json, load_json
from park_slot_seer.prompts import SFT_HUMAN_TURN

SPLITS = {"train": "train_sft.json", "test": "test.json"}


def convert(raw: list[dict]) -> list[dict]:
    out = []
    for item in raw:
        slots = []
        for ans in item.get("answer", []):
            label, bbox = ans.get("label", "无"), ans.get("bbox")
            if label == "无" or not bbox:
                continue
            slots.append({
                "text_content": label,
                "bbox_2d": [int(round(bbox[k])) for k in ("xmin", "ymin", "xmax", "ymax")],
            })
        out.append({
            "conversations": [
                {"from": "human", "value": SFT_HUMAN_TURN},
                {"from": "gpt", "value": json.dumps(slots, ensure_ascii=False)},
            ],
            "images": [item["new_img"]],
        })
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/parking")
    ap.add_argument("--splits", nargs="+", choices=sorted(SPLITS), default=sorted(SPLITS))
    args = ap.parse_args(argv)

    for split in args.splits:
        src = os.path.join(args.data_dir, f"{split}_labels_with_bbox.json")
        dst = os.path.join(args.data_dir, SPLITS[split])
        result = convert(load_json(src))
        dump_json(result, dst)
        print(f"{src} -> {dst} ({len(result)} samples)")


if __name__ == "__main__":
    main()
