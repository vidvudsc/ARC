# RunPod training

On the source machine, run `bash runpod/package_repo.sh`. Transfer `out/arc-loop-pod.tgz` to the pod, unpack it into an empty working directory and run the commands below from that directory. Use a PyTorch CUDA image with bf16 support. Point the Hugging Face cache and training workspace at persistent storage.

```bash
bash runpod/install_pod_deps.sh
export HF_HOME=/workspace/hf-cache
export DATA=/workspace/arc-loop-data
bash runpod/prep_tokens.sh
bash runpod/train_ab_40m.sh
bash runpod/train_135m.sh
```

Both mixtures use the ungated Python corpus `codeparrot/codeparrot-clean`. To use `bigcode/the-stack-smol` instead, obtain access, authenticate on the pod and set its mixture entry to use `data_dir` of `data/python` with the same `content` field. The other mix entries select FineWeb-Edu, DCLM, FineMath and Cosmopedia by dataset and configuration. Mixture weights are document sampling probabilities. The packer appends EOS after each document and assigns about 2% of document hashes to validation consistently across mixtures. [The Stack Smol access conditions](https://huggingface.co/datasets/bigcode/the-stack-smol)

**Stage 1.** Set `FLOP_BUDGET` to the estimated training operations per arm and `SEQ_LEN` for context length. The script computes each arm’s token budget using dense matrix multiplies, causal attention and all training readouts. Batch rounding, masking, optimizer operations and hardware utilization can change observed cost. Compare both checkpoints on the same held-out stable shards.

**Stage 2.** Set `STABLE_TARGET` and `COOLDOWN_TARGET` for training tokens. The first run warms up for 5% of its budget, then holds the peak rate. The second keeps optimizer state and applies 1-sqrt decay to 10% of peak over the cooldown window. All launchers write under `out/`. Start a fresh experiment with a fresh output location. The 40M comparison defaults to 6e17 FLOPs per arm, batch size 8 and 8 accumulation steps (131,072 tokens per optimizer step on one GPU). The 135M run defaults to 20B stable tokens and 3B cooldown tokens, batch size 8 and 16 accumulation steps (262,144 tokens per optimizer step on one GPU). These totals assume the default sequence length of 2,048. `STABLE_TOKENS`, `COOLDOWN_TOKENS`, `VAL_TOKENS` and `SHARD_TOKENS` independently control shard preparation. Training cycles through the prepared shards when the training target exceeds the prepared token count.

**Stage 3.** Load the Stage 2 checkpoint as a text backbone and feed projected encoder features via `inputs_embeds`. This package provides the interface for that experiment.

## Single-GPU 110M run

| Configuration | Unique parameters | Default evaluation depth | Stable / cooldown training loops |
|---|---:|---:|---|
| arc_loop_110m | 103,100,288 | 52 layers (K=4) | 1–4 / 2–6 |

1. Unpack the project on a CPU prep pod with a 50 GB persistent volume at `/workspace`. Run the following from the package directory.

   ```bash
   python -m pip install -e '.[online]'
   export HF_HOME=/workspace/hf-cache
   bash runpod/prep_20usd_110m.sh
   ```

   The four splits occupy about 22 GB as uint16 shards. Use `DATA` to override `/workspace/arc_loop_data`. Preparation skips each split with a summary. For a smaller run, set `STABLE_TOKENS`, `COOLDOWN_TOKENS` and `VAL_TOKENS` before prepping.

2. Mount the same volume on the GPU pod and open the package directory. Choose token targets before launching. The defaults request 8.5B stable and 1.5B cooldown tokens. Finishing 10B in eight hours requires 347k tokens/s including overhead. The $20 label describes a budget goal. GPU fit, throughput and rental cost require measurement. For an $18 GPU allowance, divide 18 by your hourly rate, reserve time for compilation and evaluation, and scale each phase using measured tokens/s. Distillation changes cooldown throughput.

   ```bash
   export HF_HOME=/workspace/hf-cache
   bash runpod/install_pod_deps.sh
   # Set STABLE_TARGET, WARMUP_TOKENS and COOLDOWN_TARGET for your budget.
   bash runpod/run_20usd_110m.sh
   ```

   H100 defaults use batch 16 and accumulation 8. For a 24 GB RTX 4090 launch with `BATCH_SIZE=4 GRAD_ACCUM=32 bash runpod/run_20usd_110m.sh`. Both process 262,144 tokens per optimizer step. If memory is tight, reduce the batch and increase accumulation proportionally before starting the run. Set `USE_DISTILL=0` for teacher-free cooldown. Rerunning the same command resumes the latest checkpoint in each phase.

3. The launcher evaluates seven depths and generates three greedy completions each at K=4 and K=8. Download the latest `cooldown/step-*.pt`, `eval.log` and `infer-k*.log` from `/workspace/arc_loop_runs/110m/` using the pod file browser before releasing the volume. Override that directory with `OUT` for a new experiment.
