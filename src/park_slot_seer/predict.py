"""Run the served model over a ShareGPT label file, then score it.

Start a server first (``pss serve <model>``), then:

    pss predict --data data/parking/test_correct.json --output outputs/dpo/test_correct.json

Writes ``[{"image_path", "gt", "pred"}]`` to ``--output``, prints the metrics and
saves the same summary next to it as ``<output>.log``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import requests

from .io import dump_json, extract_json_array, image_to_data_url, load_json, sample_to_record
from .metrics import Report, format_summary
from .prompts import USER_PROMPT
from .serve import DEFAULT_PORT, SERVED_MODEL_NAME


def stream_chat(url: str, model: str, image_url: str, timeout: float) -> tuple[str, float | None, int]:
    """Send one request; return (full text, seconds to the first chunk, chunks received)."""
    payload = {
        "model": model,
        "stream": True,
        "temperature": 0,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": USER_PROMPT},
            ],
        }],
    }
    start = time.time()
    first = None
    text, chunks = "", 0
    with requests.post(url, json=payload, timeout=timeout, stream=True) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if first is None:
                first = time.time() - start
            line = line.decode("utf-8") if isinstance(line, bytes) else line
            if not line.startswith("data: "):
                continue
            data = line[len("data: "):]
            if data == "[DONE]":
                break
            try:
                delta = json.loads(data)["choices"][0].get("delta", {})
            except (json.JSONDecodeError, KeyError, IndexError):
                continue
            if delta.get("content"):
                text += delta["content"]
                chunks += 1
    return text, first, chunks


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(prog="pss predict", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="ShareGPT label file, e.g. data/parking/test_correct.json")
    ap.add_argument("--output", required=True, help="where to write the predictions JSON")
    ap.add_argument("--image-root", help="directory image paths are relative to (default: the --data file's directory)")
    ap.add_argument("--url", default=os.environ.get("PSS_URL", f"http://localhost:{DEFAULT_PORT}/v1/chat/completions"))
    ap.add_argument("--model", default=os.environ.get("PSS_MODEL", SERVED_MODEL_NAME))
    ap.add_argument("--timeout", type=float, default=30)
    ap.add_argument("--limit", type=int, help="only the first N samples (smoke test)")
    args = ap.parse_args(argv)

    image_root = args.image_root or os.path.dirname(os.path.abspath(args.data))
    samples = load_json(args.data)[: args.limit]
    report, results = Report(), []
    for i, sample in enumerate(samples, 1):
        rel_path, gt = sample_to_record(sample)
        print(f"[{i}/{len(samples)}] {rel_path}", flush=True)
        pred: list = []
        try:
            start = time.time()
            text, ttft, chunks = stream_chat(args.url, args.model, image_to_data_url(os.path.join(image_root, rel_path)), args.timeout)
            elapsed = time.time() - start
            pred = extract_json_array(text)
            if ttft is not None:
                report.ttft.append(ttft)
            if chunks and elapsed > 0:
                report.tps.append(chunks / elapsed)
        except Exception as e:  # keep going: the error is counted and the image scored as empty
            print(f"  error: {e}")
            report.errors += 1
        report.add(gt, pred)
        results.append({"image_path": rel_path, "gt": gt, "pred": pred})

    dump_json(results, args.output)
    text = format_summary(report.summary())
    Path(args.output).with_suffix(".log").write_text(text + "\n", encoding="utf-8")
    print(f"\nPredictions -> {args.output}\n{text}")
    return report.summary()


if __name__ == "__main__":
    main()
