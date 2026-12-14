#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
CONFIG=${1:?Usage: bash train_nft.sh /path/to/config.yaml [overrides...]}
shift
WORKERS=${REST_NUM_PROCESSES:-8}
LAUNCH=(launch --num_processes "$WORKERS" --mixed_precision bf16)
if [ "$WORKERS" -gt 1 ]; then LAUNCH+=(--multi_gpu); fi
exec "${REST_ACCELERATE:-accelerate}" "${LAUNCH[@]}" scripts/nft_training_sd3.py "$CONFIG" "$@"
