"""Serve a merged model with vLLM behind an OpenAI-compatible API.

    pss serve saves/merged/enable_vit              # http://localhost:8000, model name "qwen3-2b"
    pss serve timek/park-slot-seer-qwen3vl-2b --port 8001

Every stage is evaluated with the same settings, which are kept in this file.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil

SERVED_MODEL_NAME = "qwen3-2b"
DEFAULT_PORT = 8000


def build_command(model: str, port: int, gpu_memory_utilization: float, max_model_len: int) -> list[str]:
    return [
        "vllm", "serve", model,
        "--dtype", "auto",
        "--port", str(port),
        "--max-model-len", str(max_model_len),
        "--served-model-name", SERVED_MODEL_NAME,
        "--gpu-memory-utilization", str(gpu_memory_utilization),
    ]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="pss serve", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="merged model directory or hub id")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--dry-run", action="store_true", help="print the command instead of running it")
    args = ap.parse_args(argv)

    cmd = build_command(args.model, args.port, args.gpu_memory_utilization, args.max_model_len)
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return
    if shutil.which("vllm") is None:
        raise SystemExit("vllm not found: install it with `uv sync --extra serve` (Linux + CUDA)")
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
