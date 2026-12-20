"""Result analysis: bad cases for manual review, and an error-type breakdown.

    # images whose largest predicted box is wrong (several files are de-duplicated by image path)
    pss analyze badcases sft/results/enable_vit/test.json --output outputs/enable_vit/test_badcases.json

    # error types: character substitution / missing / extra characters, missed slot, hallucinated slot
    pss analyze errors sft/results/enable_vit/test.json --output outputs/enable_vit/test_errors.json

Bad cases are what gets reviewed by hand: each one is a wrong label (fix it), a
missed label (add it) or a genuinely hard image. The error report keeps the
Chinese error-type names used in the published reports.
"""

from __future__ import annotations

import argparse
import difflib
import json
from collections import Counter, defaultdict

from .io import dump_json, load_json
from .metrics import iou, largest_text
from .prompts import SFT_HUMAN_TURN

MATCH_IOU = 0.1


# ---------------------------------------------------------------- bad cases

def is_badcase(record: dict) -> bool:
    """A non-empty prediction whose largest box text is not a ground-truth text."""
    pred = record["pred"]
    return bool(pred) and largest_text(pred) not in {g["text_content"] for g in record["gt"]}


def export_badcases(paths: list[str]) -> list[dict]:
    seen: set[str] = set()
    out = []
    for path in paths:
        found = [r for r in load_json(path) if is_badcase(r)]
        print(f"{path}: {len(found)} bad cases")
        for r in found:
            if r["image_path"] in seen:
                continue
            seen.add(r["image_path"])
            out.append({
                "conversations": [{"from": "human", "value": SFT_HUMAN_TURN}],
                "gt": {"from": "gpt", "value": json.dumps(r["gt"], ensure_ascii=False)},
                "pred": {"from": "gpt", "value": json.dumps(r["pred"], ensure_ascii=False)},
                "images": [r["image_path"]],
            })
    return out


# ---------------------------------------------------------------- error types

def match(gt: list[dict], pred: list[dict], threshold: float = MATCH_IOU):
    """One-to-one matching by IoU, highest first. Returns (matched, missed gt, extra pred)."""
    pairs = sorted(
        (-v, i, j) for i, g in enumerate(gt) for j, p in enumerate(pred)
        if (v := iou(g["bbox_2d"], p["bbox_2d"])) >= threshold
    )
    used_g, used_p, matched = set(), set(), []
    for neg, i, j in pairs:
        if i not in used_g and j not in used_p:
            matched.append((gt[i], pred[j], -neg))
            used_g.add(i)
            used_p.add(j)
    return (matched,
            [g for i, g in enumerate(gt) if i not in used_g],
            [p for j, p in enumerate(pred) if j not in used_p])


def classify_text_error(gt: str, pred: str) -> tuple[str, str]:
    if gt == pred:
        return "正确", ""
    diff = list(difflib.ndiff(gt, pred))
    missing, extra, replaced = [], [], []
    i = 0
    while i < len(diff):
        if diff[i].startswith("- "):
            if i + 1 < len(diff) and diff[i + 1].startswith("+ "):
                replaced.append((diff[i][2], diff[i + 1][2]))
                i += 2
                continue
            missing.append(diff[i][2])
        elif diff[i].startswith("+ "):
            extra.append(diff[i][2])
        i += 1

    types, details = [], []
    if replaced:
        types.append("字符错检")
        details.append("字符替换: " + ", ".join(f"{g}->{p}" for g, p in replaced))
    if missing:
        types.append("内容缺失")
        details.append("缺失字符: " + "".join(missing))
    if extra:
        types.append("多余字符")
        details.append("多余字符: " + "".join(extra))
    return "|".join(types) or "其他错误", "; ".join(details)


def analyze_errors(records: list[dict]) -> dict:
    counts: Counter = Counter()
    by_image: dict[str, list] = defaultdict(list)
    summary: Counter = Counter()
    for r in records:
        name = r["image_path"].split("/")[-1]
        gt, pred = r["gt"], r["pred"]
        summary.update(total_images=1, total_gt=len(gt), total_pred=len(pred))
        matched, missed, extra = match(gt, pred)
        summary["matched"] += len(matched)
        for g, p, v in matched:
            if g["text_content"] == p["text_content"]:
                summary["correct_text"] += 1
                continue
            kind, detail = classify_text_error(g["text_content"], p["text_content"])
            counts[kind] += 1
            by_image[name].append({"type": "text_error", "gt": g["text_content"], "pred": p["text_content"],
                                   "error_type": kind, "details": detail, "iou": v,
                                   "gt_bbox": g["bbox_2d"], "pred_bbox": p["bbox_2d"]})
        for g in missed:
            counts["漏检"] += 1
            by_image[name].append({"type": "missing", "gt": g["text_content"], "gt_bbox": g["bbox_2d"]})
        for p in extra:
            counts["无中生有"] += 1
            by_image[name].append({"type": "hallucination", "pred": p["text_content"], "pred_bbox": p["bbox_2d"]})

    keys = ["total_images", "total_gt", "total_pred", "matched", "correct_text"]
    return {"summary": {k: summary[k] for k in keys},
            "error_type_counts": dict(counts),
            "errors_by_image": dict(by_image)}


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="pss analyze", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("badcases", help="export bad cases for manual review")
    b.add_argument("predictions", nargs="+")
    b.add_argument("--output", required=True)
    e = sub.add_parser("errors", help="error-type breakdown of one prediction file")
    e.add_argument("predictions")
    e.add_argument("--output", required=True)
    args = ap.parse_args(argv)

    if args.command == "badcases":
        out = export_badcases(args.predictions)
        dump_json(out, args.output)
        print(f"{len(out)} unique bad cases -> {args.output}")
    else:
        report = analyze_errors(load_json(args.predictions))
        total = sum(report["error_type_counts"].values()) or 1
        print(report["summary"])
        for kind, n in sorted(report["error_type_counts"].items(), key=lambda x: -x[1]):
            print(f"  {kind:12s} {n:5d} ({n / total * 100:5.1f}%)")
        dump_json(report, args.output)
        print(f"report -> {args.output}")


if __name__ == "__main__":
    main()
