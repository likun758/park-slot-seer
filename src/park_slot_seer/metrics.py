"""Evaluation metrics.

All boxes are ``[x1, y1, x2, y2]`` in Qwen3-VL's 0-1000 normalised coordinates.

The definitions below reproduce the numbers in the published ``*.log`` files exactly:

* **Largest-box accuracy** (main metric): an image is correct when the text of the
  predicted box with the largest area is one of the ground-truth texts, or when
  both prediction and ground truth are empty.
* **Text P/R/F1**: a predicted text counts as correct if it appears anywhere in the
  image's ground truth (no one-to-one matching, so repeated predictions of the
  same correct text are all counted).
* **Detection P/R/F1**: a predicted box counts as correct if it has IoU >= 0.5 with
  any ground-truth box (again no one-to-one matching).
* **End-to-end P/R/F1**: one-to-one greedy matching that needs IoU >= 0.5 *and*
  identical text. **Exact match** means every prediction and ground truth pair up.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from .io import Slot

IOU_THRESHOLD = 0.5
_EMPTY_BOX = [0, 0, 0, 0]


def bbox_area(bbox: Sequence[float]) -> float:
    return (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x1 >= x2 or y1 >= y2:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    union = bbox_area(a) + bbox_area(b) - inter
    return inter / union if union > 0 else 0.0


def _box(slot: Slot) -> Sequence[float]:
    box = slot.get("bbox_2d", _EMPTY_BOX)
    return box if isinstance(box, (list, tuple)) and len(box) == 4 else _EMPTY_BOX


def largest_text(slots: Sequence[Slot]) -> str | None:
    """Text of the slot whose box has the largest area (None if no slots)."""
    if not slots:
        return None
    return max(slots, key=lambda s: bbox_area(_box(s))).get("text_content", "")


def largest_box_correct(gt: Sequence[Slot], pred: Sequence[Slot]) -> bool:
    if not pred:
        return not gt
    return largest_text(pred) in {g.get("text_content", "") for g in gt}


def _prf(correct: int, n_pred: int, n_gt: int) -> dict[str, float]:
    p = correct / n_pred if n_pred else 0.0
    r = correct / n_gt if n_gt else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "correct": correct, "n_pred": n_pred, "n_gt": n_gt}


@dataclass
class Report:
    n_images: int = 0
    largest_correct: int = 0
    text_correct: int = 0
    det_correct: int = 0
    e2e_correct: int = 0
    n_pred: int = 0
    n_gt: int = 0
    exact_match: int = 0
    ious: list[float] = field(default_factory=list)
    errors: int = 0
    ttft: list[float] = field(default_factory=list)
    tps: list[float] = field(default_factory=list)

    def add(self, gt: Sequence[Slot], pred: Sequence[Slot]) -> None:
        self.n_images += 1
        self.n_gt += len(gt)
        self.n_pred += len(pred)
        self.largest_correct += largest_box_correct(gt, pred)

        gt_texts = [g.get("text_content", "") for g in gt]
        self.text_correct += sum(p.get("text_content", "") in gt_texts for p in pred)

        for p in pred:
            for g in gt:
                v = iou(_box(p), _box(g))
                if v >= IOU_THRESHOLD:
                    self.det_correct += 1
                    self.ious.append(v)
                    break

        matched: set[int] = set()
        for p in pred:
            for gi, g in enumerate(gt):
                if gi in matched:
                    continue
                if iou(_box(p), _box(g)) >= IOU_THRESHOLD and p.get("text_content", "") == g.get("text_content", ""):
                    matched.add(gi)
                    break
        self.e2e_correct += len(matched)
        if len(pred) == len(gt) and len(matched) == len(gt):
            self.exact_match += 1

    def summary(self) -> dict:
        n = self.n_images
        out = {
            "n_images": n,
            "largest_box_accuracy": self.largest_correct / n if n else 0.0,
            "largest_box_correct": self.largest_correct,
            "text": _prf(self.text_correct, self.n_pred, self.n_gt),
            "detection": {**_prf(self.det_correct, self.n_pred, self.n_gt),
                          "mean_iou": float(np.mean(self.ious)) if self.ious else 0.0},
            "end_to_end": _prf(self.e2e_correct, self.n_pred, self.n_gt),
            "exact_match_rate": self.exact_match / n if n else 0.0,
            "exact_match": self.exact_match,
            "errors": self.errors,
        }
        if self.ttft:
            out["ttft_ms"] = {"mean": float(np.mean(self.ttft)) * 1000, "median": float(np.median(self.ttft)) * 1000}
        if self.tps:
            out["tokens_per_s"] = {"mean": float(np.mean(self.tps)), "median": float(np.median(self.tps))}
        return out


def evaluate(records: Iterable[dict]) -> Report:
    """Evaluate ``{"gt": [...], "pred": [...]}`` records (the prediction-file format)."""
    report = Report()
    for r in records:
        report.add(r.get("gt", []), r.get("pred", []))
    return report


def format_summary(s: dict) -> str:
    def prf(name: str, m: dict, extra: str = "") -> list[str]:
        return [
            f"  {name}",
            f"    Precision: {m['precision']:.4f} ({m['correct']}/{m['n_pred']})",
            f"    Recall:    {m['recall']:.4f} ({m['correct']}/{m['n_gt']})",
            f"    F1:        {m['f1']:.4f}",
        ] + ([extra] if extra else [])

    n = s["n_images"]
    lines = [
        "=" * 60,
        "Evaluation summary",
        "=" * 60,
        f"Largest-box accuracy (main): {s['largest_box_accuracy']:.4f} ({s['largest_box_correct']}/{n})",
        "",
        *prf("Text recognition", s["text"]),
        *prf("Detection (IoU>=0.5)", s["detection"], f"    Mean IoU:  {s['detection']['mean_iou']:.4f}"),
        *prf("End-to-end (text match + IoU>=0.5)", s["end_to_end"],
             f"    Exact-match images: {s['exact_match_rate']:.4f} ({s['exact_match']}/{n})"),
    ]
    if "ttft_ms" in s:
        lines += ["", f"  TTFT: mean {s['ttft_ms']['mean']:.2f} ms, median {s['ttft_ms']['median']:.2f} ms"]
    if "tokens_per_s" in s:
        lines += [f"  Speed: mean {s['tokens_per_s']['mean']:.2f} tok/s, median {s['tokens_per_s']['median']:.2f} tok/s"]
    lines += ["", f"Images: {n}, errors: {s['errors']}", "=" * 60]
    return "\n".join(lines)
