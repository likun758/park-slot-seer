#!/usr/bin/env bash
# Download the base model into pretrained/ and the dataset into data/parking/.
# Usage: bash data/download.sh [modelscope|hf]        (default: modelscope)
# Needs `uv sync --extra train` (modelscope / huggingface-hub CLIs).
set -euo pipefail
cd "$(dirname "$0")/.."
SRC="${1:-modelscope}"
MS_NS="${MS_NAMESPACE:-likun758}"
HF_NS="${HF_NAMESPACE:-timek}"

case "$SRC" in
  modelscope)
    modelscope download --model Qwen/Qwen3-VL-2B-Instruct --local_dir pretrained/Qwen3-VL-2B-Instruct
    modelscope download --dataset "$MS_NS/park-slot-seer-data" --local_dir data/parking ;;
  hf)
    hf download Qwen/Qwen3-VL-2B-Instruct --local-dir pretrained/Qwen3-VL-2B-Instruct
    hf download "$HF_NS/park-slot-seer-data" --repo-type dataset --local-dir data/parking ;;
  *) echo "usage: $0 [modelscope|hf]" >&2; exit 1 ;;
esac

# the registry in git is the source of truth
cp data/dataset_info.json data/parking/dataset_info.json
echo "Base model -> pretrained/Qwen3-VL-2B-Instruct, dataset -> data/parking"
