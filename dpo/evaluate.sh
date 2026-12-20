#!/usr/bin/env bash
# Evaluate a dpo stage on the test set: predictions, metrics, error breakdown and bad cases.
# Usage: bash dpo/evaluate.sh <dpo|kto> [test_correct|test]      (default: test_correct)
#   1. start the stage's model in another terminal:  pss serve saves/merged/<stage>
#   2. bash dpo/evaluate.sh dpo
# Outputs go to outputs/<stage>/ (the published reference results in dpo/results/ are never overwritten).
set -euo pipefail
cd "$(dirname "$0")/.."
run() { echo "+ $*"; [ -n "${DRY_RUN:-}" ] || "$@"; }
# use the tools from the active environment, or from the uv project
if command -v pss >/dev/null; then PSS=pss; else PSS="uv run pss"; fi
if command -v llamafactory-cli >/dev/null; then LF=llamafactory-cli; else LF="uv run llamafactory-cli"; fi
STAGE="${1:?usage: $0 <dpo|kto> [test_correct|test]}"
[ -f "dpo/configs/$STAGE.yaml" ] || { echo "unknown stage: $STAGE (see dpo/configs/)" >&2; exit 1; }
SPLIT="${2:-test_correct}"
OUT="outputs/$STAGE"
URL="${PSS_URL:-http://localhost:8000/v1/chat/completions}"
if [ -z "${DRY_RUN:-}" ]; then
  MODELS=$(curl -sf "${URL%/chat/completions}/models") || { echo "No model server at $URL. Start one first: pss serve saves/merged/$STAGE" >&2; exit 1; }
  echo "Server is serving: $(echo "$MODELS" | grep -o "\"root\":\"[^\"]*\"" | head -1)"
fi
run $PSS predict --data "data/parking/$SPLIT.json" --output "$OUT/$SPLIT.json"
run $PSS analyze errors "$OUT/$SPLIT.json" --output "$OUT/${SPLIT}_errors.json"
run $PSS analyze badcases "$OUT/$SPLIT.json" --output "$OUT/${SPLIT}_badcases.json"
