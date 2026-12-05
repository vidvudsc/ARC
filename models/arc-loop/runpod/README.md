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
