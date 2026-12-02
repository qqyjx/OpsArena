#!/usr/bin/env bash
# Evaluate one adapter on the 300 held-out ids (scenario_0780 to scenario_1079), 20 steps, greedy decoding.
# Usage: bash launch/eval_heldout.sh <name> <adapter_dir> [extra eval_baseline.py flags]
# Default: corrected resolution criterion. Add --legacy-clock-resolution to reproduce the submitted records.
# GPU needed. Set BASE_MODEL_PATH to your local Llama-3.1-8B-Instruct directory.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="${1:?name}"; ADAPTER="${2:?adapter dir}"; shift 2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -u real_capo/scripts/eval_baseline.py --baseline "$NAME" --adapter "$ADAPTER" \
  --num-scenarios 300 --strict-resolution --gate-time-bonus --min-active-actions 1 \
  --seed 42 --temperature 0.0 --max-tokens 80 --t-max-steps 20 --deterministic \
  --log-episode-detail --output "runs/eval_${NAME}_300.json" "$@"
