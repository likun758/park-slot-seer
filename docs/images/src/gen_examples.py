"""Copy the figures in docs/images/ that come from the dataset or a training run.

    uv run python docs/images/src/gen_examples.py

* ``docs/images/examples/``: the DPO model's predictions drawn on five test images
  (needs the dataset in data/parking/);
* ``docs/images/loss/<stage>.png``: training-loss curves, copied from
  ``saves/<stage>/training_loss.png`` for every stage you have trained.

Missing inputs are skipped with a message.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from park_slot_seer.visualize import render

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_INDICES = [0, 10, 45, 139, 255]
STAGES = ["lm", "enable_vit", "enable_vit_correct", "dpo", "kto"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", default=str(ROOT / "dpo/results/dpo/test_correct.json"))
    ap.add_argument("--image-root", default=str(ROOT / "data/parking"))
    ap.add_argument("--saves", default=str(ROOT / "saves"))
    ap.add_argument("--output-dir", default=str(ROOT / "docs/images"))
    args = ap.parse_args(argv)
    out = Path(args.output_dir)

    if (Path(args.image_root) / "test_images").is_dir():
        for path in render(args.predictions, EXAMPLE_INDICES, args.image_root, str(out / "examples")):
            print(path)
    else:
        print(f"skip examples: no test images under {args.image_root} (run bash data/download.sh)")

    for stage in STAGES:
        src = Path(args.saves) / stage / "training_loss.png"
        if src.exists():
            (out / "loss").mkdir(parents=True, exist_ok=True)
            shutil.copy(src, out / "loss" / f"{stage}.png")
            print(out / "loss" / f"{stage}.png")
        else:
            print(f"skip loss curve: {src} not found")


if __name__ == "__main__":
    main()
