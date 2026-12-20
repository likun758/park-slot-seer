#!/usr/bin/env bash
# Find label errors: run a model on the training set and on its crop / perspective
# augmentations (images it has not memorised), then export the images whose largest
# predicted box disagrees with the label. Review them by hand and record the fixes in
# data/corrections/train.json (test-set bad cases come from evaluate.sh).
#
# Usage: bash sft/mine_badcases.sh [stage]          (default: enable_vit)
#   prerequisites: uv run python data/augment_crop.py --source train_sft
#                  uv run python data/augment_perspective.py --source train_sft
#                  pss serve saves/merged/enable_vit
# Outputs go to outputs/<stage>/mining/.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { echo "+ $*"; [ -n "${DRY_RUN:-}" ] || "$@"; }
# use the tools from the active environment, or from the uv project
if command -v pss >/dev/null; then PSS=pss; else PSS="uv run pss"; fi
if command -v llamafactory-cli >/dev/null; then LF=llamafactory-cli; else LF="uv run llamafactory-cli"; fi
STAGE="${1:-enable_vit}"
OUT="outputs/$STAGE/mining"
URL="${PSS_URL:-http://localhost:8000/v1/chat/completions}"
if [ -z "${DRY_RUN:-}" ]; then
  MODELS=$(curl -sf "${URL%/chat/completions}/models") || { echo "No model server at $URL. Start one first: pss serve saves/merged/$STAGE" >&2; exit 1; }
  echo "Server is serving: $(echo "$MODELS" | grep -o "\"root\":\"[^\"]*\"" | head -1)"
fi
for S in "" _cut _perspective; do
  run $PSS predict --data "data/parking/train_sft$S.json" --output "$OUT/train$S.json"
  run $PSS analyze errors "$OUT/train$S.json" --output "$OUT/train${S}_errors.json"
done
run $PSS analyze badcases "$OUT/train.json" "$OUT/train_cut.json" "$OUT/train_perspective.json" --output "$OUT/badcases.json"
