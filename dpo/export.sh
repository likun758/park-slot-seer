#!/usr/bin/env bash
# Merge a dpo stage's LoRA adapter into its base model.   Usage: bash dpo/export.sh <dpo|kto>
# The merged model is written to saves/merged/<stage>/, ready for: pss serve saves/merged/<stage>
set -euo pipefail
cd "$(dirname "$0")/.."
run() { echo "+ $*"; [ -n "${DRY_RUN:-}" ] || "$@"; }
# use the tools from the active environment, or from the uv project
if command -v pss >/dev/null; then PSS=pss; else PSS="uv run pss"; fi
if command -v llamafactory-cli >/dev/null; then LF=llamafactory-cli; else LF="uv run llamafactory-cli"; fi
STAGE="${1:?usage: $0 <dpo|kto>}"
[ -f "dpo/configs/$STAGE.yaml" ] || { echo "unknown stage: $STAGE (see dpo/configs/)" >&2; exit 1; }
run $LF export "dpo/configs/merge/$STAGE.yaml"
