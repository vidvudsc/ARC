# Arc-Loop

Arc-Loop is a text-only causal Transformer. A prelude encodes the prompt once. Each recurrent step projects the concatenated, normalized current state and prelude output, then runs the same core blocks. The adapter starts as two half-identity matrices. The core receives no loop index, so the same checkpoint can run at different depths.

| Configuration | Unique parameters | Prelude / core / coda | Training loops | Final-state path depth |
|---|---:|---|---:|---:|
| arc_flat_40m | 50,365,312 | 0 / 20 / 0 | 1 | 20 |
| arc_loop_40m | 48,253,953 | 1 / 6 / 1 | 4 | 26 |
| arc_loop_110m | 103,100,288 | 2 / 12 / 2 | sampled (4 at eval) | 52 |
| arc_loop_135m | 127,056,641 | 2 / 10 / 2 | 4 | 44 |
| arc_loop_tiny_smoke | 1,346,305 | 1 / 2 / 1 | 3 | 8 |

Counts include one copy of the tied token embedding and vocabulary projection. The flat control omits the adapter and exit gate. All blocks use grouped-query attention, QK normalization, rotary positions, SwiGLU and sandwich RMSNorm.

## Offline CPU verification

From this directory, activate a Python environment with CPU PyTorch 2.4+, NumPy, tokenizers and pytest. The following commands need no network after dependency installation. Use a fresh scratch directory for each run.

```bash
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
scratch="$HOME/scratch/$(date +%F)-arc-loop-test"
mkdir -p "$scratch"
pytest -vs -p no:cacheprovider --basetemp="$scratch/pytest-run"
```

The CLI integration test trains a local 4,096-token BPE, packs synthetic documents, trains five steps, resumes for three, and starts a three-step cooldown. It then evaluates depths 1, 2, 3, 4, 6 and 8 and generates text with adaptive exit. Its temporary train and validation inputs are the same fixture. RunPod validation uses a separate document split.

## Training and evaluation

Use `python -m arc_loop.train --config config.json --dry_run --seq_len 2048` to print the parameter count, path depth and estimated training FLOPs per token. Use `--train_dir` and `--val_dir` for directories of little-endian uint16 shards prepared by `scripts/shard_text.py`. Shards carry EOS metadata in `summary.json`. Attention cannot cross EOS, and the loss ignores predictions of a new document from the preceding EOS.

Ouro applies a learned exit probability per token. The last step receives all remaining probability. Training minimizes expected cross-entropy plus a KL penalty toward uniform exit probabilities. Validation reports the objective, each step’s unweighted cross-entropy, and the expected exit step. Both `logits` and `final_logits` are the final executed readout. `weighted` uses fixed linearly increasing loss weights. `last` reads only the final step unless diagnostics request all loops. Increasing depth beyond `bptt_steps` detaches the early recurrence during training.

The default optimizer runs Muon on hidden matrices and AdamW on the remaining parameters. Pass `--optimizer adamw` for an AdamW control. `--max_steps` and `--total_tokens` are absolute stop targets on ordinary resumes. A fresh `--cooldown_only` resume measures its token budget from the stable checkpoint. Resuming that cooldown preserves its original starting token. Training finishes on a full optimizer step. Use the same optimizer mode and batch geometry when resuming.

```bash
python scripts/eval_loops.py --checkpoint "$CKPT" --val_dir "$VAL" --loops 1,2,3,4,6,8
python scripts/infer.py --checkpoint "$CKPT" --prompt "A prime number" --n_loops 6 --adaptive_exit_threshold 0.9
```

Evaluation uses final-readout cross-entropy and perplexity at each depth. For a flat checkpoint pass `--loops 1`. Adaptive generation stops when cumulative exit probability at the newest position reaches the threshold. Generation recomputes the context for each new token.

Optional online distillation uses `--teacher_model HuggingFaceTB/SmolLM2-1.7B` with the shared SmolLM2 tokenizer. The frozen teacher processes the whole packed batch in one forward pass, so its predictions can use context across document boundaries. The KL term uses distributions renormalized over the teacher’s top-K tokens. KL excludes positions with ignored labels. Allow memory for the full batch of teacher logits.

## Single-GPU 110M run

1. On a CPU pod, mount a 50 GB volume at `/workspace`, install `.[online]` and run `bash runpod/prep_20usd_110m.sh`.
2. Attach the volume to an H100 pod, run `bash runpod/install_pod_deps.sh`, then `bash runpod/run_20usd_110m.sh`. For a 4090, start with `BATCH_SIZE=4 GRAD_ACCUM=32`.
3. Download the latest cooldown checkpoint, depth sweep and generation logs from `/workspace/arc_loop_runs/110m/`. Size the targets to measured throughput and your rental budget as described in the [RunPod guide](runpod/README.md#single-gpu-110m-run).

The tied embedding accounts for 31,457,280 parameters (30.5%). The final-state path reaches 76 layers at six loops. Each micro-step samples uniformly from `--train_loops` using the seed and absolute micro-step. Omitting the flag uses the configured depth. Validation always reports all readouts through the configured depth.

## RunPod workflow

1. **Stage 1** prepares web, code and math shards and compares the flat and looped small models at approximately equal estimated training FLOPs.
2. **Stage 2** trains the main model on the stable mixture and resumes from that checkpoint for token-driven decay on the cooldown mixture.
3. **Stage 3** is a future vision experiment. The model accepts `inputs_embeds` shaped `[batch, time, d_model]`. Supply aligned `input_ids` too when packed embeddings need EOS masking. A vision encoder and projection can be trained or loaded externally.

Pod setup, data access and launch commands are in [the RunPod guide](runpod/README.md).
