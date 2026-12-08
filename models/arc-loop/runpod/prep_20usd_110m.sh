#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
data=${DATA:-/workspace/arc_loop_data}
for stage in stable cooldown; do
  mix=stage1_stable
  tokens=${STABLE_TOKENS:-9000000000}
  if [[ $stage == cooldown ]]; then
    mix=stage2_cooldown
    tokens=${COOLDOWN_TOKENS:-2000000000}
  fi
  for split in train val; do
    dest="$data/$stage/$split"
    if [[ -f $dest/summary.json ]]; then
      echo "Using prepared split $dest"
      continue
    fi
    limit=$tokens
    if [[ $split == val ]]; then limit=${VAL_TOKENS:-5000000}; fi
    python scripts/shard_text.py --mix "configs/${mix}_mix.jsonl" --out "$dest" \
      --split "$split" --max_tokens "$limit" --shard_tokens 250000000
  done
done
