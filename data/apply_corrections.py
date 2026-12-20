"""Apply the manual label corrections in data/corrections/ to produce the cleaned label files.

    uv run python data/apply_corrections.py
    # data/parking/train_sft.json + data/corrections/train.json -> data/parking/train_sft_correct.json
    # data/parking/test.json      + data/corrections/test.json  -> data/parking/test_correct.json

Each correction records the image, its labels before and after, and a type:
``add_missing`` (a slot the annotators missed) or ``fix_text`` (a misread number).
A correction is applied only if the current label equals its ``before``; anything
else is reported and the script fails, so the corrections never silently drift.

To record new corrections, add entries to the JSON files and run this again.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from park_slot_seer.io import dump_json, load_json, parse_slots

HERE = Path(__file__).resolve().parent
SPLITS = {"train": ("train_sft.json", "train_sft_correct.json"), "test": ("test.json", "test_correct.json")}


def apply(samples: list[dict], corrections: list[dict]) -> tuple[list[dict], list[str]]:
    by_image = {c["image"]: c for c in corrections}
    problems, used, out = [], set(), []
    for s in samples:
        image = s["images"][0]
        c = by_image.get(image)
        if c is None:
            out.append(s)
            continue
        current = parse_slots(s["conversations"][1]["value"])
        if current != c["before"]:
            problems.append(f"{image}: label is {current}, correction expects {c['before']}")
        used.add(image)
        out.append({**s, "conversations": [s["conversations"][0],
                                           {"from": "gpt", "value": json.dumps(c["after"], ensure_ascii=False)}]})
    problems += [f"{img}: not in the label file" for img in by_image.keys() - used]
    return out, problems


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/parking")
    ap.add_argument("--corrections-dir", default=str(HERE / "corrections"))
    ap.add_argument("--splits", nargs="+", choices=sorted(SPLITS), default=sorted(SPLITS))
    args = ap.parse_args(argv)

    for split in args.splits:
        src, dst = (os.path.join(args.data_dir, f) for f in SPLITS[split])
        corrections = load_json(os.path.join(args.corrections_dir, f"{split}.json"))
        result, problems = apply(load_json(src), corrections)
        if problems:
            raise SystemExit(f"{split}: {len(problems)} corrections do not apply:\n  " + "\n  ".join(problems))
        dump_json(result, dst)
        kinds = {k: sum(c["type"] == k for c in corrections) for k in sorted({c["type"] for c in corrections})}
        print(f"{src} -> {dst}: {len(corrections)} corrections {kinds}")


if __name__ == "__main__":
    main()
