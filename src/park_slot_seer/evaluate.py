"""Re-compute the metrics of a saved prediction file (no GPU needed).

    pss evaluate dpo/results/dpo/test_correct.json
    pss evaluate sft/results/enable_vit/test.json --gt sft/results/enable_vit_correct/test_correct.json

``--gt`` re-scores the predictions against the labels of another file: either a
ShareGPT label file or a prediction file (its ``gt`` field is used). Images are
matched by file name.
"""

from __future__ import annotations

import argparse
import os

from .io import dump_json, load_json, sample_to_record
from .metrics import evaluate, format_summary


def label_map(path: str) -> dict[str, list]:
    """File name -> ground truth, from a ShareGPT label file or a prediction file."""
    items = load_json(path)
    if items and "gt" in items[0]:
        return {os.path.basename(r["image_path"]): r["gt"] for r in items}
    return {os.path.basename(p): gt for p, gt in map(sample_to_record, items)}


def relabel(records: list[dict], labels: dict[str, list]) -> list[dict]:
    missing = [r["image_path"] for r in records if os.path.basename(r["image_path"]) not in labels]
    if missing:
        raise SystemExit(f"{len(missing)} images have no label, e.g. {missing[0]}")
    return [{**r, "gt": labels[os.path.basename(r["image_path"])]} for r in records]


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(prog="pss evaluate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions")
    ap.add_argument("--gt", help="score against the labels of this file instead")
    ap.add_argument("--json", dest="json_out", help="also write the summary as JSON")
    args = ap.parse_args(argv)

    records = load_json(args.predictions)
    if args.gt:
        records = relabel(records, label_map(args.gt))
    summary = evaluate(records).summary()
    print(format_summary(summary))
    if args.json_out:
        dump_json(summary, args.json_out)
    return summary


if __name__ == "__main__":
    main()
