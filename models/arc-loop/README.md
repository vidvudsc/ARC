# Arc-Loop (`arc-loop-110m`)

**A 103.1M-parameter recurrent-depth ("looped") causal Transformer trained from scratch on 6.04B tokens for `$17.08` — beating GPT-2 Small (124M) on standard 0-shot benchmarks while extrapolating stably to 148 effective layers (`K=12`) at test time.**

| Metric | Value |
|---|---|
| **Unique Parameters** | **103,100,288** (`31.5M` tied emb + `71.6M` body; `d=640`, `10Q/2KV` GQA, `ffn=1792`) |
| **Topology** | `2 Prelude + 12 Looped Core + 2 Coda` → **52 eff. layers @ `K=4`**, **76 @ `K=6`**, **148 @ `K=12`** |
| **Total Tokens Trained** | **6.04B** (`5.40B` Phase 1 Stable + `600M` Phase 2 `SmolLM2-1.7B` Distilled Cooldown + `40M` ChatML SFT) |
| **0-Shot Benchmark Avg** | **`43.87%`** Base `K=6` / **`43.61%`** SFT `K=4` — **beats `GPT-2 Small (124M)` (`42.99%`)** with 17% fewer params |
| **Test-Time Extrapolation** | `K=1` (`7.195` PPL) → `K=6` (**`6.325` PPL, `-12.1%`**) → `K=12` (**`6.326` PPL, `0.00%` drift!**) |
| **Total Cloud Compute Cost** | **`$17.08`** (`$16.73` 6B pretraining on 1× RTX 4090 + `$0.25` 40M SFT on 1× RTX 3090 + `$0.07` retry) |

---

## Architecture Flow Visualizer

Arc-Loop is a **Huginn + Ouro hybrid**: a 2-layer Prelude encodes the prompt once into $e$, a shared 12-layer recurrent Core iterates $K$ times using a **half-identity input-injection adapter** (fusing the normalized current hidden state $s^{(k-1)}$ with $e$), and a 2-layer Coda decodes to the tied 49,152-vocab `lm_head`. Because the core receives **no loop-index embedding**, the exact same checkpoint runs at any depth $K \in \{1, 2, 3, 4, 6, 8, 12, \dots\}$ at test time.

```mermaid
flowchart TD
    IN["Input Token IDs (SmolLM2 49,152 BPE, seq_len ≤ 2048)<br/>or external inputs_embeds (Stage 3 Vision Hook)"]
    EMB["Token Embedding (tied with LM Head)<br/>d_model = 640 · 31.5M params"]
    PRE["Prelude: 2× TransformerBlock<br/>Encodes static context e once"]

    subgraph LOOP["Looped Core — Executed K Times (K = 1..12 at test time)"]
        direction TB
        NORM["RMSNorm(s) ⊕ RMSNorm(e)<br/>Concatenate [2·d_model]"]
        ADAPT["Half-Identity Input-Injection Adapter<br/>Linear(1280 → 640, init = [0.5·I | 0.5·I])"]
        CORE["12× Shared TransformerBlock<br/>(EOS Document-Boundary Causal Mask)"]
        NORM --> ADAPT --> CORE
    end

    CODA["Coda: 2× TransformerBlock + Final RMSNorm"]
    HEAD["Tied LM Head (49,152 vocab) → Next-Token Logits"]

    IN --> EMB --> PRE
    PRE -->|"static anchor e"| NORM
    PRE -->|"initial state s₀ = e"| NORM
    CORE -->|"loop k → k+1 (truncated BPTT ≤ 4)"| NORM
    CORE -->|"final state s_K"| CODA --> HEAD
```

### Inside Each `TransformerBlock` & 3-Stage Training Pipeline

```mermaid
flowchart LR
    subgraph BLK["TransformerBlock (Sandwich RMSNorm)"]
        direction TB
        X["Hidden State h"] --> N1["Pre-Attn RMSNorm"]
        N1 --> ATTN["GQA (10 Q / 2 KV, head_dim=64)<br/>QK-Norm + RoPE (base 100k)<br/>EOS Doc-Boundary Causal SDPA"]
        ATTN --> N2["Post-Attn RMSNorm"] --> ADD1["Residual Add (+)"]
        X --> ADD1
        ADD1 --> N3["Pre-MLP RMSNorm"] --> MLP["SwiGLU MLP (640 → 1792 → 640)"]
        MLP --> N4["Post-MLP RMSNorm"] --> ADD2["Residual Add (+)"]
        ADD1 --> ADD2 --> Y["Block Output"]
    end

    subgraph PIPE["3-Stage Training Pipeline ($17.08 Total)"]
        direction TB
        S1["Phase 1: Stable Pretraining (5.40B tok)<br/>Muon (1e-3) + AdamW (3e-4) · Peak LR 1.0<br/>Random K ∈ {1,2,3,4} · 45% FineWeb-Edu,<br/>25% DCLM, 15% CodeParrot, 15% FineMath"]
        S2["Phase 2: Distilled WSD Cooldown (600M tok)<br/>1-sqrt LR Decay (1.0 → 0.05) · Random K ∈ {2..6}<br/>SmolLM2-1.7B Top-64 KL Distillation (α=0.3)<br/>35% FineMath, 25% Cosmopedia-v2, 20% Code, 20% Edu"]
        S3["Phase 3: ChatML SFT (40M tok · $0.25)<br/>HuggingFaceTB/smol-smoltalk · Assistant-only loss<br/>AdamW 5e-5 cosine → 0 · Random K ∈ {2..6}"]
        S1 --> S2 --> S3
    end
```

---

## Training Loss & Test-Time Loop Extrapolation (`6.0B` Tokens)

![Training & Validation Loss Curve (0 to 6.0B tokens) and Test-Time Loop Extrapolation (K=1 to 12)](assets/training_loss_and_extrapolation.png)

### Test-Time Depth Sweep (`eval_loops.py` on `cooldown/val`, 64 × 2,048-token sequences)

| Recurrent Loops (`K`) | Effective Layers (`4 + 12K`) | Cross-Entropy (nats) | Perplexity | Delta vs. `K=1` |
|---:|---:|---:|---:|---:|
| `1` | 16 | `1.9734` | `7.195` | baseline |
| `2` | 28 | `1.8581` | `6.412` | `-10.9%` PPL |
| `3` | 40 | `1.8464` | `6.337` | `-11.9%` PPL |
| `4` | 52 | `1.8446` | `6.326` | `-12.1%` PPL |
| **`6`** | **76** | **`1.8445`** | **`6.325`** | **`-12.1%` PPL (best)** |
| `8` *(unseen)* | 100 | `1.8446` | `6.326` | `+0.0001` nats vs `K=6` |
| **`12`** *(unseen, 2× max train)* | **148** | **`1.8447`** | **`6.326`** | **`+0.0002` nats vs `K=6`** |

---

## Standard Zero-Shot Benchmarks (vs. GPT-2 Small & SmolLM2-135M)

All 10 rows were scored on the exact same log-likelihood harness (length-normalized `acc_norm` for ARC-Easy, ARC-Challenge, PIQA, HellaSwag; raw `acc` for WinoGrande; verified `0.0000` max per-token log-prob diff between `batch_size=1` and batched scoring across all 10 runs).

![Standard 0-Shot Benchmarks: arc-loop-110m vs GPT-2 Small (124M) and SmolLM2-135M](assets/benchmarks_vs_gpt2.png)

| Model | Params / Tokens | Loops | ARC-Easy (2,376) | ARC-Chall. (1,172) | PIQA (1,838) | WinoGrande (1,267) | HellaSwag (1,000) | **5-Task Avg** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`GPT-2 Small`** *(2019 baseline)* | 124M / ~10B | flat | 39.48% | 22.78% | 62.35% | 51.85% | 38.50% | **42.99%** |
| `arc-loop-110m` Phase 1 Pure *(no distill)* | 103.1M / 5.4B | `K=4` | 43.18% | 23.72% | 60.23% | **52.72%** | 38.60% | **43.69%** |
| `arc-loop-110m` Phase 2 Base | 103.1M / 6.0B | `K=1` | 43.01% | 24.06% | 59.85% | 50.12% | 39.00% | **43.21%** |
| `arc-loop-110m` Phase 2 Base | 103.1M / 6.0B | `K=2` | 43.90% | 23.81% | 59.90% | 52.25% | 39.40% | **43.85%** |
| `arc-loop-110m` Phase 2 Base | 103.1M / 6.0B | `K=4` | 43.98% | 24.23% | **60.66%** | 51.22% | 39.20% | **43.86%** |
| `arc-loop-110m` Phase 2 Base | 103.1M / 6.0B | `K=6` | **44.02%** | 23.98% | 60.55% | 51.38% | 39.40% | **43.87%** |
| `arc-loop-110m` Post-SFT | 103.1M / 6.04B | `K=2` | 42.55% | 25.34% | 58.98% | 51.85% | 39.10% | **43.56%** |
| **`arc-loop-110m` Post-SFT** | 103.1M / 6.04B | `K=4` | 42.47% | **25.94%** | 59.25% | 50.99% | 39.40% | **43.61%** |
| `arc-loop-110m` Post-SFT | 103.1M / 6.04B | `K=6` | 42.17% | 25.77% | 59.25% | 51.30% | **39.50%** | **43.60%** |
| *`SmolLM2-135M`* *(333× more tokens)* | 135M / 2,000B | flat | *58.50%* | *29.61%* | *68.66%* | *53.28%* | *44.20%* | *50.85%* |

---

## R&D Ablation & 40M ChatML SFT Results

Before committing our `$20` RunPod budget, we ran a controlled **3-way IsoFLOP (`2×10¹⁷` FLOPs) ablation** on Google Colab (NVIDIA L4):

- **`arc_flat_40m` (50.4M, 20L flat):** `572.7M` tok @ `48.8k tok/s` → CE `2.9530` (PPL `19.16`)
- **`arc_loop_40m_last` (48.3M, fixed `K=4`):** `291.9M` tok @ `29.4k tok/s` → CE `3.0878` (PPL `21.93`), **blew up `+107.7%` PPL at `K=6` (`45.55`)!**
- **`arc_loop_40m` (48.3M, Ouro exit gate):** `166.9M` tok @ `19.0k tok/s` → CE `3.3194` (PPL `27.64`), stable fixed point (`K=6`: `27.83`, `K=8`: `27.91`), but `-35%` throughput from scoring the 49k-vocab `lm_head` on every loop.
- **Key finding → Random-`K` + single readout (`loss_mode="last"`):** Sampling `K ∈ {1,2,3,4}` in Phase 1 and `K ∈ {2,3,4,5,6}` in Phase 2 + SFT kept **full single-readout speed (`45.1k tok/s` on RTX 4090)** while **completely eliminating extrapolation blow-up through `K=12` (`0.00%` drift)**!

![Colab IsoFLOP Extrapolation Ablation and 40M ChatML SFT Validation Curve](assets/sft_and_ablation.png)

In **Phase 3 (40M-token ChatML SFT on `HuggingFaceTB/smol-smoltalk`)**, assistant-only held-out validation loss (`500` test conversations) dropped from `1.9867 → 1.6405` (`-0.346` nats) with a **`-0.149` nat (~14% PPL) recurrent-depth advantage** (`L1=1.790 → L5=1.640`), while boosting `ARC-Challenge` by `+1.71%` (`24.23% → 25.94%`).

---

## Model Configurations

| Configuration | Unique Params | Prelude / Core / Coda | Training Loops | Eff. Depth (`K=4` / `K=6`) |
|---|---:|---|---:|---:|
| `configs/arc_flat_40m.json` | 50,365,312 | 0 / 20 / 0 | 1 | 20 / — |
| `configs/arc_loop_40m.json` | 48,253,953 | 1 / 6 / 1 | 4 (`ouro`) | 26 / 38 |
| `configs/arc_loop_40m_last.json` | 48,253,953 | 1 / 6 / 1 | 4 (`last`) | 26 / 38 |
| **`configs/arc_loop_110m.json`** | **103,100,288** | **2 / 12 / 2** | **sampled `1..4` → `2..6`** | **52 / 76** |
| `configs/arc_loop_135m.json` | 127,056,641 | 2 / 10 / 2 | 4 | 44 / 64 |
| `configs/arc_loop_tiny_smoke.json` | 1,346,305 | 1 / 2 / 1 | 3 | 8 / 12 |

---

## Quickstart

### 1. Install & Run Offline Test Suite (36 tests)
```bash
cd models/arc-loop
pip install -e ".[online]"
pytest -q
```

### 2. Interactive Local Chat (Apple Silicon MPS / CUDA / CPU)
```bash
python scripts/chat.py \
  --checkpoint /path/to/final_bf16.pt \
  --device auto --bf16 --n_loops 4 \
  --temperature 0.6 --top_p 0.9 --repetition_penalty 1.12
```
Inside the REPL, switch thinking depth live with `/loops 2`, `/loops 6`, or `/loops 12`, clear history with `/reset`, or exit with `/quit`.

### 3. Pretrain, Distilled Cooldown & ChatML SFT
```bash
# Dry run: inspect parameter count, path depth, and FLOPs/token
python -m arc_loop.train --config configs/arc_loop_110m.json --dry_run --seq_len 2048

# Phase 1 + Phase 2 RunPod pipeline (see runpod/README.md for full details)
bash runpod/prep_20usd_110m.sh
bash runpod/run_20usd_110m.sh

# Phase 3 ChatML SFT (~40M tokens, ~15–25 min on 1× 24GB GPU)
python scripts/sft.py \
  --init_from /path/to/cooldown/step-000022889.pt \
  --out_dir out/sft \
  --dataset HuggingFaceTB/smol-smoltalk \
  --max_examples 60000 --max_tokens 40000000 --val_examples 500 \
  --device cuda --bf16 --compile \
  --seq_len 2048 --batch_size 4 --grad_accum 8 \
  --epochs 2 --train_loops 2,3,4,5,6 \
  --lr 5e-5 --min_lr 0.0 --warmup_ratio 0.05

# Test-time loop depth evaluation
python scripts/eval_loops.py --checkpoint "$CKPT" --val_dir "$VAL" --loops 1,2,3,4,6,8,12
```

---

## Cost Breakdown

| Stage | Hardware | Tokens | Wall Time | Cost |
|---|---|---:|---:|---:|
| Data Sharding (`5.4B` stable + `1.5B` cooldown) | 1× Community RTX 4090 (`$0.353/hr`) | 6.9B sharded | ~3.4h | `$1.19` |
| Phase 1 Stable Pretraining (`K ∈ {1..4}`) | 1× Community RTX 4090 (`$0.353/hr`) | 5.40B | ~33.3h | `$11.76` |
| Phase 2 `SmolLM2-1.7B` Distilled Cooldown (`K ∈ {2..6}`) + Eval | 1× Community RTX 4090 (`$0.353/hr`) | 600M | ~10.7h | `$3.78` |
| Phase 3 ChatML SFT (`smol-smoltalk`, `K ∈ {2..6}`) + Chat Eval | 1× Community RTX 3090 (`$0.22/hr`) | 40M | ~1.1h | `$0.25` |
| Aborted upload attempt | 1× Secure RTX 4090 | — | ~5m | `$0.07` |
| **Total** | | **6.04B trained** | **~48.5h** | **`$17.08`** |
