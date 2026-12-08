#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob
cd "$(dirname "$0")/.."
data=${DATA:-/workspace/arc_loop_data}
out=${OUT:-/workspace/arc_loop_runs/110m}
seq_len=${SEQ_LEN:-2048}
mkdir -p "$out"
args=(--config "${CONFIG:-configs/arc_loop_110m.json}" --device cuda --seq_len "$seq_len"
      --batch_size "${BATCH_SIZE:-16}" --grad_accum "${GRAD_ACCUM:-8}" --lr 3e-4
      --muon_lr 1e-3 --bf16 --compile --val_interval 500 --save_interval 1000
      --keep_checkpoints 2)
stable=("$out"/stable/step-*.pt)
resume=()
if (( ${#stable[@]} )); then resume=(--resume "${stable[-1]}"); fi
python -m arc_loop.train "${args[@]}" "${resume[@]}" --train_dir "$data/stable/train" \
  --val_dir "$data/stable/val" --out "$out/stable" --train_loops 1,2,3,4 \
  --warmup_tokens "${WARMUP_TOKENS:-400000000}" --total_tokens "${STABLE_TARGET:-8500000000}" \
  2>&1 | tee -a "$out/stable.log"

stable=("$out"/stable/step-*.pt)
cooldown=("$out"/cooldown/step-*.pt)
source_ckpt=${stable[-1]}
if (( ${#cooldown[@]} )); then source_ckpt=${cooldown[-1]}; fi
teacher=()
if [[ ${USE_DISTILL:-1} == 1 ]]; then
  teacher=(--teacher_model HuggingFaceTB/SmolLM2-1.7B --distill_alpha 0.3 --distill_temp 2.0 --distill_topk 64)
fi
python -m arc_loop.train "${args[@]}" "${teacher[@]}" --resume "$source_ckpt" \
  --train_dir "$data/cooldown/train" --val_dir "$data/cooldown/val" --out "$out/cooldown" \
  --train_loops 2,3,4,5,6 --cooldown_only --decay_style 1-sqrt --min_lr_ratio 0.05 \
  --total_tokens "${COOLDOWN_TARGET:-1500000000}" 2>&1 | tee -a "$out/cooldown.log"

cooldown=("$out"/cooldown/step-*.pt)
checkpoint=${cooldown[-1]}
python scripts/eval_loops.py --checkpoint "$checkpoint" --val_dir "$data/cooldown/val" \
  --loops 1,2,3,4,6,8,12 --seq_len "$seq_len" --batches 64 --device cuda | tee "$out/eval.log"
for k in 4 8; do
  for prompt in 'The next prime number after 17 is' 'def factorial(n):' 'Water freezes at'; do
    python scripts/infer.py --checkpoint "$checkpoint" --prompt "$prompt" \
      --n_loops "$k" --temperature 0 --device cuda
  done | tee "$out/infer-k$k.log"
done
