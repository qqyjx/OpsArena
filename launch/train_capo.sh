#!/usr/bin/env bash
# Train CAPO (config of the reported run). GPU needed.
# Usage: bash launch/train_capo.sh [42|123|7]     default seed 42
# Set model_path in the config to your local Llama-3.1-8B-Instruct directory first.
set -euo pipefail
cd "$(dirname "$0")/.."
SEED="${1:-42}"
case "$SEED" in
  42)  CFG=real_capo/configs/p2_full_v6_igshape.yaml ;;
  123) CFG=real_capo/configs/p2_full_v6_igshape_seed123.yaml ;;
  7)   CFG=real_capo/configs/p2_full_v6_igshape_seed7.yaml ;;
  *) echo "seed must be 42, 123 or 7" >&2; exit 2 ;;
esac
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -u real_capo/scripts/p2_train.py --config "$CFG" \
  --output-dir "runs/capo_s${SEED}" --resume-if-exists
