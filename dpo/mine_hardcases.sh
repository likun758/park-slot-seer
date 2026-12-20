#!/usr/bin/env bash
# Mine hard cases for DPO/KTO: run the stage-3 model (enable_vit_correct) on the corrected
# training set and its crop / perspective augmentations. dpo/build_dpo_data.py turns the
# predictions into preference pairs.
#
# Usage: bash dpo/mine_hardcases.sh
#   prerequisites: uv run python data/augment_crop.py --source train_sft_correct
#                  uv run python data/augment_perspective.py --source train_sft_correct
#                  pss serve saves/merged/enable_vit_correct
# Outputs go to outputs/dpo/mining/.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { echo "+ $*"; [ -n "${DRY_RUN:-}" ] || "$@"; }
# use the tools from the active environment, or from the uv project
if command -v pss >/dev/null; then PSS=pss; else PSS="uv run pss"; fi
if command -v llamafactory-cli >/dev/null; then LF=llamafactory-cli; else LF="uv run llamafactory-cli"; fi
STAGE=enable_vit_correct
OUT="outputs/dpo/mining"
URL="${PSS_URL:-http://localhost:8000/v1/chat/completions}"
if [ -z "${DRY_RUN:-}" ]; then
  MODELS=$(curl -sf "${URL%/chat/completions}/models") || { echo "No model server at $URL. Start one first: pss serve saves/merged/$STAGE" >&2; exit 1; }
  echo "Server is serving: $(echo "$MODELS" | grep -o "\"root\":\"[^\"]*\"" | head -1)"
fi
for S in "" _cut _perspective; do
  run $PSS predict --data "data/parking/train_sft${S}_correct.json" --output "$OUT/train${S}_correct.json"
done
