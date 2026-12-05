#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
data=${DATA:-out/data}
for stage in stable cooldown; do
  if [[ $stage == stable ]]; then
    mix=stage1_stable
    count=${STABLE_TOKENS:-102000000}
  else
    mix=stage2_cooldown
    count=${COOLDOWN_TOKENS:-12000000}
  fi
  for split in train val; do
    limit=$count
    if [[ $split == val ]]; then limit=${VAL_TOKENS:-200000}; fi
    python scripts/shard_text.py --mix "configs/${mix}_mix.jsonl" --out "$data/$stage/$split" --split "$split" --max_tokens "$limit" --shard_tokens "${SHARD_TOKENS:-2000000}"
  done
done
