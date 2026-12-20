"""Build the DPO / KTO preference pairs: hard cases plus a sample of easy cases.

    uv run python dpo/build_dpo_data.py                                   # from bash dpo/mine_hardcases.sh
    uv run python dpo/build_dpo_data.py --mining-dir dpo/results/mining \\
        --output outputs/dpo/train_dpo_reference.json                      # rebuild the released 567 pairs
    uv run python dpo/build_dpo_data.py --augment-filter intended         # the corrected rule (see below)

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

**Augmented images and ``--augment-filter``.** An augmentation drops a slot from
the label when the slot is cut by the image border, but the model may still read
the visible part. Such a record has *more* predicted slots than labelled ones, and
its label is missing a real slot, so it should not become a preference pair.

* ``released`` (default) reproduces the published ``train_dpo.json``. The rule that
  was actually run is the reverse of the intent: on augmented images it keeps
  *only* the records with more predicted than labelled slots. All 140 augmented
  pairs of the release (118 hard, 22 easy) are of this kind; in 109 of the 118 hard
  ones the model read every labelled slot correctly and the extra box touches the
  border in 106. These pairs prefer an answer that omits a visible slot.
* ``intended`` keeps augmented records only when the model predicted *at most* as
  many slots as the label. On the released mining predictions this gives 86 hard
  + 383 easy pairs (with ``--num-easy 500``). It has not been trained or evaluated.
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


AUGMENT_FILTERS = ("released", "intended")


def _plausible(record: dict, augmented: bool, augment_filter: str = "released") -> bool:
    """Whether an (augmented) record may become a preference pair; see the module docstring."""
    if not augmented:
        return True
    if augment_filter == "released":
        return len(record["gt"]) < len(record["pred"])
    return len(record["gt"]) >= len(record["pred"])


def hard_cases(paths: list[str], augment_filter: str = "released") -> list[dict]:
    seen: set[str] = set()
    out = []
    for idx, path in enumerate(paths):
        found = [r for r in load_json(path) if is_badcase(r) and _plausible(r, idx > 0, augment_filter)]
        new = [r for r in found if image_id(r["image_path"]) not in seen]
        for r in new:
            seen.add(image_id(r["image_path"]))
        out += new
        print(f"hard  {path}: {len(found)} candidates, {len(new)} new")
    return out


def easy_cases(paths: list[str], exclude: set[str], k: int, seed: int, augment_filter: str = "released") -> list[dict]:
    seen: set[str] = set()
    candidates = []
    for idx, path in enumerate(paths):
        for r in load_json(path):
            p = r["image_path"]
            if p in exclude or p in seen or not _plausible(r, idx > 0, augment_filter) or is_badcase(r):
                continue
            candidates.append(r)
            seen.add(p)
    random.seed(seed)
    picked = random.sample(candidates, min(k, len(candidates)))
    out = [r for r in picked if r["gt"] or r["pred"]]
    print(f"easy  {len(candidates)} candidates, sampled {len(picked)}, kept {len(out)} non-empty")
    return out


def build(
    mining_dir: str, num_easy: int = 500, seed: int = 42, augment_filter: str = "released"
) -> tuple[list[dict], int, int]:
    if augment_filter not in AUGMENT_FILTERS:
        raise ValueError(f"augment_filter must be one of {AUGMENT_FILTERS}")
    hard = hard_cases([os.path.join(mining_dir, f) for f in HARD_FILES], augment_filter)
    easy = easy_cases(
        [os.path.join(mining_dir, f) for f in EASY_FILES], {r["image_path"] for r in hard}, num_easy, seed, augment_filter
    )
    items = [dpo_item(r) for r in hard + easy]
    random.seed(seed)
    random.shuffle(items)
    return items, len(hard), len(easy)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mining-dir", default="outputs/dpo/mining")
    ap.add_argument("--output", default="data/parking/train_dpo.json")
    ap.add_argument("--num-easy", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--augment-filter", choices=AUGMENT_FILTERS, default="released",
        help="released: reproduce the published pairs; intended: drop augmented records whose label lost a visible slot",
    )
    args = ap.parse_args(argv)

    items, n_hard, n_easy = build(args.mining_dir, args.num_easy, args.seed, args.augment_filter)
    dump_json(items, args.output)
    print(f"{len(items)} pairs ({n_hard} hard + {n_easy} easy) -> {args.output}")


if __name__ == "__main__":
    main()
