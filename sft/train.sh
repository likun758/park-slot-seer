#!/usr/bin/env bash
# Train one sft stage with LLaMA-Factory.   Usage: bash sft/train.sh <lm|enable_vit|enable_vit_correct>
# The LoRA adapter is written to saves/<stage>/.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { echo "+ $*"; [ -n "${DRY_RUN:-}" ] || "$@"; }
# use the tools from the active environment, or from the uv project
if command -v pss >/dev/null; then PSS=pss; else PSS="uv run pss"; fi
if command -v llamafactory-cli >/dev/null; then LF=llamafactory-cli; else LF="uv run llamafactory-cli"; fi
STAGE="${1:?usage: $0 <lm|enable_vit|enable_vit_correct>}"
[ -f "sft/configs/$STAGE.yaml" ] || { echo "unknown stage: $STAGE (see sft/configs/)" >&2; exit 1; }
run $LF train "sft/configs/$STAGE.yaml"
