"""Small helpers for the JSON files used throughout the pipeline."""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any

Slot = dict[str, Any]  # {"text_content": str, "bbox_2d": [x1, y1, x2, y2]}


def load_json(path: str | os.PathLike) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def dump_json(obj: Any, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def parse_slots(value: Any) -> list[Slot]:
    """Parse the assistant turn of a ShareGPT sample into a list of slots."""
    if isinstance(value, list):
        return value
    try:
        parsed = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return []
    return parsed if isinstance(parsed, list) else []


def extract_json_array(text: str) -> list[Slot]:
    """Extract the JSON array from a model response (tolerates surrounding text)."""
    text = text.strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        pass
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            pass
    return []


def image_to_data_url(image_path: str | os.PathLike) -> str:
    ext = os.path.splitext(str(image_path))[1].lower().lstrip(".")
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/{ext};base64,{encoded}"


def sample_to_record(sample: dict) -> tuple[str, list[Slot]]:
    """Return (relative image path, ground-truth slots) of a ShareGPT sample."""
    return sample["images"][0], parse_slots(sample["conversations"][1]["value"])
