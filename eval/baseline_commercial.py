"""Zero-shot baselines with commercial multimodal models.

    uv sync --extra baseline && cp .env.example .env     # then fill in the keys / endpoints
    uv run python eval/baseline_commercial.py --provider qwen      # -> outputs/baselines/qwen.json (+ .log)
    uv run python eval/baseline_commercial.py --provider doubao
    uv run python eval/baseline_commercial.py --provider gemini

``qwen`` and ``doubao`` go through any OpenAI-compatible endpoint (``OPENAI_BASE_URL``);
``gemini`` uses the google-genai SDK (``GEMINI_BASE_URL`` optional, for a proxy).

Caveat: the baselines are prompted with ``BASELINE_PROMPT`` (a ``<bbox>`` string
format, no stated coordinate system), not the fine-tuning prompt, so box-level
metrics are not strictly comparable (Gemini's boxes in particular are in a different
coordinate system). The text-based largest-box accuracy is the fairer comparison.
Published results: eval/results/baselines/.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

from park_slot_seer.io import dump_json, extract_json_array, image_to_data_url, load_json, sample_to_record
from park_slot_seer.metrics import Report, format_summary
from park_slot_seer.prompts import BASELINE_PROMPT

DEFAULT_MODELS = {
    "qwen": "qwen3-vl-plus",
    "doubao": "doubao-seed-2-0-lite-260215",
    "gemini": "gemini-3-flash-preview",
}


def parse_bbox_string(s: str) -> list[int]:
    m = re.search(r"<bbox>\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*</bbox>", s) or re.search(r"(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", s)
    return [int(v) for v in m.groups()] if m else [0, 0, 0, 0]


def to_slots(text: str) -> list[dict]:
    out = []
    for item in extract_json_array(text):
        if not isinstance(item, dict):
            continue
        item = dict(item)
        if isinstance(item.get("bbox"), str):
            item["bbox_2d"] = parse_bbox_string(item["bbox"])
        out.append(item)
    return out


def make_client(provider: str, model: str):
    """Return ``ask(image_path) -> str``."""
    if provider == "gemini":
        from google import genai
        from google.genai import types

        base_url = os.environ.get("GEMINI_BASE_URL")
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"],
                              http_options={"base_url": base_url} if base_url else None)

        def ask(image_path: str) -> str:
            with open(image_path, "rb") as f:
                part = types.Part.from_bytes(data=f.read(), mime_type="image/jpeg")
            return client.models.generate_content(model=model, contents=[part, BASELINE_PROMPT]).text

        return ask

    from openai import OpenAI

    client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL"), api_key=os.environ["OPENAI_API_KEY"])

    def ask(image_path: str) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": BASELINE_PROMPT},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": image_to_data_url(image_path)}}]},
            ],
            # turn off "thinking" for both Qwen and Doubao
            extra_body={"enable_thinking": False, "thinking": {"type": "disabled"}},
        )
        return resp.choices[0].message.content

    return ask


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", choices=sorted(DEFAULT_MODELS), required=True)
    ap.add_argument("--model", help="model id (default depends on --provider)")
    ap.add_argument("--data", default="data/parking/test_correct.json")
    ap.add_argument("--image-root", default="data/parking")
    ap.add_argument("--output", help="default: outputs/baselines/<provider>.json")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    output = args.output or f"outputs/baselines/{args.provider}.json"
    ask = make_client(args.provider, args.model or DEFAULT_MODELS[args.provider])
    samples = load_json(args.data)[: args.limit]
    report, results = Report(), []
    for i, sample in enumerate(samples, 1):
        rel_path, gt = sample_to_record(sample)
        print(f"[{i}/{len(samples)}] {rel_path}")
        raw, pred = None, []
        try:
            raw = ask(os.path.join(args.image_root, rel_path))
            pred = to_slots(raw or "")
        except Exception as e:
            print(f"  error: {e}")
            report.errors += 1
        report.add(gt, pred)
        results.append({"image_path": rel_path, "gt": gt, "pred": pred, "model_raw_output": raw})

    dump_json(results, output)
    summary = report.summary()
    text = format_summary(summary)
    Path(output).with_suffix(".log").write_text(text + "\n", encoding="utf-8")
    print(f"\nPredictions -> {output}\n{text}")
    return summary


if __name__ == "__main__":
    main()
