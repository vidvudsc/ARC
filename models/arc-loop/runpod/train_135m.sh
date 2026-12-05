#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob
cd "$(dirname "$0")/.."
data=${DATA:-out/data}
args=(--config configs/arc_loop_135m.json --seq_len "${SEQ_LEN:-2048}" --batch_size "${BATCH_SIZE:-8}" --grad_accum "${GRAD_ACCUM:-16}" --val_interval 500 --save_interval 1000 --compile --bf16)
launch=(torchrun --standalone --nproc_per_node="${GPUS:-1}" -m arc_loop.train)
target=${STABLE_TARGET:-20000000000}
"${launch[@]}" "${args[@]}" --train_dir "$data/stable/train" --val_dir "$data/stable/val" --out out/135m/stable --total_tokens "$target" --warmup_tokens "$((target/20))"
checkpoints=(out/135m/stable/step-*.pt)
if (( ${#checkpoints[@]} == 0 )); then
  echo "No stable checkpoint found in out/135m/stable" >&2
  exit 1
fi
"${launch[@]}" "${args[@]}" --train_dir "$data/cooldown/train" --val_dir "$data/cooldown/val" --out out/135m/cooldown --resume "${checkpoints[-1]}" --cooldown_only --decay_style 1-sqrt --total_tokens "${COOLDOWN_TARGET:-3000000000}"
