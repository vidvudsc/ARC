#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
data=${DATA:-out/data}/stable
seq=${SEQ_LEN:-2048}
for cfg in arc_flat_40m arc_loop_40m; do
  tokens=$(python - "$cfg" "$seq" "${FLOP_BUDGET:-600000000000000000}" <<'PY'
import sys
from arc_loop.config import load_config
cfg,seq,budget=sys.argv[1:]
print(int(budget)//load_config(f'configs/{cfg}.json').training_flops_per_token(int(seq)))
PY
)
  torchrun --standalone --nproc_per_node="${GPUS:-1}" -m arc_loop.train --config "configs/$cfg.json" --train_dir "$data/train" --val_dir "$data/val" --out "out/ab/$cfg" --seq_len "$seq" --batch_size "${BATCH_SIZE:-8}" --grad_accum "${GRAD_ACCUM:-8}" --total_tokens "$tokens" --warmup_tokens "$((tokens/20))" --decay_tokens "$((tokens/10))" --val_interval 250 --save_interval 500 --bf16 --compile
done
