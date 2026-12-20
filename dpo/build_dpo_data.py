"""Build the DPO / KTO preference pairs: hard cases plus a sample of easy cases.

    uv run python dpo/build_dpo_data.py                        # from bash dpo/mine_hardcases.sh
    uv run python dpo/build_dpo_data.py --mining-dir dpo/results/mining --original-images-only \\
        --output outputs/dpo/train_dpo_reference.json            # rebuild the released 427 pairs

Input: the stage-3 model's predictions in ``--mining-dir`` on the corrected training
set (``train_correct.json``) and its augmentations (``train_cut_correct.json``,
``train_perspective_correct.json``).

**Hard cases** (``chosen`` = label, ``rejected`` = the model's wrong answer) are
images whose largest predicted box is wrong, taken from the un-augmented and the
perspective predictions. Crop hard cases lowered the score in experiments and are
not used. Each training image is used at most once (keyed by its 4-digit id).

**Easy cases** (``rejected`` = the model's own answer, whose largest box is right)
are sampled from all three files with a fixed seed; pairs where both sides are
empty are dropped. In most of them ``chosen`` and ``rejected`` name the same slots
and differ only in box coordinates.

**Augmented images.** On augmented images a record is used only when the model
predicted more slots than the label has.

**Released data.** With ``dpo/results/mining`` this builds the 567 pairs that the
released DPO / KTO models were trained on (155 hard + 412 easy). 140 of them are
on augmented images that were not kept, so the published ``train_dpo.json`` holds
only the 427 pairs on the original training images: ``--original-images-only``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re

from park_slot_seer.analysis import is_badcase
from park_slot_seer.io import dump_json, load_json
from park_slot_seer.prompts import SFT_HUMAN_TURN

HARD_FILES = ["train_correct.json", "train_perspective_correct.json"]
EASY_FILES = ["train_correct.json", "train_cut_correct.json", "train_perspective_correct.json"]


def image_id(path: str) -> str:
    """'train_images_perspective_correct/persp_train_0042.jpg' -> '0042'."""
    match = re.search(r"(\d{4})(?:_cut_\d+)?\.\w+$", path)
    return match.group(1) if match else path


def dpo_item(record: dict) -> dict:
    return {
        "conversations": [{"from": "human", "value": SFT_HUMAN_TURN}],
        "chosen": {"from": "gpt", "value": json.dumps(record["gt"], ensure_ascii=False)},
        "rejected": {"from": "gpt", "value": json.dumps(record["pred"], ensure_ascii=False)},
        "images": [record["image_path"]],
    }


def _usable(record: dict, augmented: bool) -> bool:
    """On augmented images, only records with more predicted slots than labelled ones are used."""
    return not augmented or len(record["gt"]) < len(record["pred"])


def hard_cases(paths: list[str]) -> list[dict]:
    seen: set[str] = set()
    out = []
    for idx, path in enumerate(paths):
        found = [r for r in load_json(path) if is_badcase(r) and _usable(r, idx > 0)]
        new = [r for r in found if image_id(r["image_path"]) not in seen]
        for r in new:
            seen.add(image_id(r["image_path"]))
        out += new
        print(f"hard  {path}: {len(found)} candidates, {len(new)} new")
    return out


def easy_cases(paths: list[str], exclude: set[str], k: int, seed: int) -> list[dict]:
    seen: set[str] = set()
    candidates = []
    for idx, path in enumerate(paths):
        for r in load_json(path):
            p = r["image_path"]
            if p in exclude or p in seen or not _usable(r, idx > 0) or is_badcase(r):
                continue
            candidates.append(r)
            seen.add(p)
    random.seed(seed)
    picked = random.sample(candidates, min(k, len(candidates)))
    out = [r for r in picked if r["gt"] or r["pred"]]
    print(f"easy  {len(candidates)} candidates, sampled {len(picked)}, kept {len(out)} non-empty")
    return out


def is_original_image(path: str) -> bool:
    return path.startswith("train_images/")


def build(
    mining_dir: str, num_easy: int = 500, seed: int = 42, original_images_only: bool = False
) -> tuple[list[dict], int, int]:
    """Return (pairs, number of hard pairs, number of easy pairs)."""
    hard = hard_cases([os.path.join(mining_dir, f) for f in HARD_FILES])
    easy = easy_cases([os.path.join(mining_dir, f) for f in EASY_FILES], {r["image_path"] for r in hard}, num_easy, seed)
    hard_paths = {r["image_path"] for r in hard}
    items = [dpo_item(r) for r in hard + easy]
    random.seed(seed)
    random.shuffle(items)
    if original_images_only:
        items = [i for i in items if is_original_image(i["images"][0])]
    n_hard = sum(i["images"][0] in hard_paths for i in items)
    return items, n_hard, len(items) - n_hard


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mining-dir", default="outputs/dpo/mining")
    ap.add_argument("--output", default="data/parking/train_dpo.json")
    ap.add_argument("--num-easy", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--original-images-only", action="store_true",
                    help="keep only pairs on the original training images (how train_dpo.json is published)")
    args = ap.parse_args(argv)

    items, n_hard, n_easy = build(args.mining_dir, args.num_easy, args.seed, args.original_images_only)
    dump_json(items, args.output)
    print(f"{len(items)} pairs ({n_hard} hard + {n_easy} easy) -> {args.output}")


if __name__ == "__main__":
    main()
