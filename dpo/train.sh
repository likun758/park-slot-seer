#!/usr/bin/env bash
# Train one dpo stage with LLaMA-Factory.   Usage: bash dpo/train.sh <dpo|kto>
# The LoRA adapter is written to saves/<stage>/.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { echo "+ $*"; [ -n "${DRY_RUN:-}" ] || "$@"; }
# use the tools from the active environment, or from the uv project
if command -v pss >/dev/null; then PSS=pss; else PSS="uv run pss"; fi
if command -v llamafactory-cli >/dev/null; then LF=llamafactory-cli; else LF="uv run llamafactory-cli"; fi
STAGE="${1:?usage: $0 <dpo|kto>}"
[ -f "dpo/configs/$STAGE.yaml" ] || { echo "unknown stage: $STAGE (see dpo/configs/)" >&2; exit 1; }
run $LF train "dpo/configs/$STAGE.yaml"
