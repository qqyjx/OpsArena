#!/usr/bin/env bash
# Train GRPO (config of the reported run). GPU needed.
# Usage: bash launch/train_grpo.sh [42|123|7]     default seed 42
set -euo pipefail
cd "$(dirname "$0")/.."
SEED="${1:-42}"
case "$SEED" in
  42)  CFG=real_capo/configs/p3_full_v6.yaml ;;
  123) CFG=real_capo/configs/p3_full_v6_seed123.yaml ;;
  7)   CFG=real_capo/configs/p3_full_v6_seed7.yaml ;;
  *) echo "seed must be 42, 123 or 7" >&2; exit 2 ;;
esac
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -u real_capo/scripts/p3_driver.py --config "$CFG" --baseline grpo \
  --output-dir "runs/grpo_s${SEED}" --resume-if-exists
