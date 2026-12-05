import math
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class RMSNorm(nn.RMSNorm):
    def __init__(self, width):
        super().__init__(width, eps=1e-6)

    def forward(self, x):
        return super().forward(x.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, c):
        super().__init__()
        inv = c.rope_base ** (-torch.arange(0, c.head_dim, 2).float() / c.head_dim)
        phase = torch.outer(torch.arange(c.max_seq_len), inv)
        self.register_buffer("cos", phase.cos(), persistent=False)
        self.register_buffer("sin", phase.sin(), persistent=False)

    def forward(self, x):
        return self.cos[: x.size(1)].to(x.dtype), self.sin[: x.size(1)].to(x.dtype)


def rotate(x, cos, sin):
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class GroupedQueryAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.q_proj = nn.Linear(c.d_model, c.d_model, bias=False)
        kv = c.n_kv_heads * c.head_dim
        self.k_proj = nn.Linear(c.d_model, kv, bias=False)
        self.v_proj = nn.Linear(c.d_model, kv, bias=False)
        self.o_proj = nn.Linear(c.d_model, c.d_model, bias=False)
        self.q_norm = RMSNorm(c.head_dim)
        self.k_norm = RMSNorm(c.head_dim)

    def forward(self, x, cos, sin, mask):
        def heads(t):
            return t.view(*x.shape[:2], -1, self.c.head_dim).transpose(1, 2)

        q = rotate(self.q_norm(heads(self.q_proj(x))), cos, sin)
        k = rotate(self.k_norm(heads(self.k_proj(x))), cos, sin)
        v = heads(self.v_proj(x))
        repeats = self.c.n_heads // self.c.n_kv_heads
        y = F.scaled_dot_product_attention(
            q.to(v.dtype),
            k.to(v.dtype).repeat_interleave(repeats, 1),
            v.repeat_interleave(repeats, 1),
            attn_mask=mask,
            is_causal=mask is None,
        )
        return self.o_proj(y.transpose(1, 2).reshape_as(x))


class SwiGLU(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.w1 = nn.Linear(c.d_model, c.ffn_hidden, bias=False)
        self.w3 = nn.Linear(c.d_model, c.ffn_hidden, bias=False)
        self.w2 = nn.Linear(c.ffn_hidden, c.d_model, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attn = GroupedQueryAttention(c)
        self.mlp = SwiGLU(c)
        (
            self.pre_attn_norm,
            self.post_attn_norm,
            self.pre_mlp_norm,
            self.post_mlp_norm,
        ) = [RMSNorm(c.d_model) for _ in range(4)]

    def forward(self, x, cos, sin, mask):
        x = x + self.post_attn_norm(self.attn(self.pre_attn_norm(x), cos, sin, mask))
        return x + self.post_mlp_norm(self.mlp(self.pre_mlp_norm(x)))


@dataclass
class ArcLoopOutput:
    logits: Tensor
    loss: Tensor | None
    per_loop_losses: tuple
    mean_exit_step: Tensor | None
    exit_probs: Tensor | None
    final_logits: Tensor


class ArcLoopModel(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model)
        self.rope = RotaryEmbedding(c)

        def blocks(n):
            return nn.ModuleList(TransformerBlock(c) for _ in range(n))

        self.prelude, self.core_blocks, self.coda = (
            blocks(c.n_prelude),
            blocks(c.n_core),
            blocks(c.n_coda),
        )
        self.coda_norm = RMSNorm(c.d_model)
        if c.use_loop_adapter:
            self.adapter_norm_s, self.adapter_norm_e = (
                RMSNorm(c.d_model),
                RMSNorm(c.d_model),
            )
            self.adapter = nn.Linear(2 * c.d_model, c.d_model, bias=False)
        if c.loss_mode == "ouro" and not c.flat:
            self.exit_gate = nn.Linear(c.d_model, 1)
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        if c.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        with torch.no_grad():
            for name, p in self.named_parameters():
                if p.ndim == 2:
                    std = (
                        0.02 / math.sqrt(2 * c.effective_layers())
                        if name.endswith(("o_proj.weight", "w2.weight"))
                        else 0.02
                    )
                    nn.init.normal_(p, std=std)
                elif name.endswith(".bias"):
                    p.zero_()
            if c.use_loop_adapter:
                eye = 0.5 * torch.eye(c.d_model, device=self.adapter.weight.device)
                self.adapter.weight.copy_(torch.cat((eye, eye), 1))

    def forward(
        self,
        input_ids=None,
        labels=None,
        *,
        inputs_embeds=None,
        eos_id=None,
        n_loops=None,
        return_all_loops=False,
        adaptive_exit_threshold=None,
    ):
        c = self.config
        k = c.n_loops if n_loops is None else n_loops
        if k < 1 or (c.flat and k != 1):
            raise ValueError("Invalid depth for model topology")
        x = self.tok_emb(input_ids) if inputs_embeds is None else inputs_embeds
        if x.ndim != 3 or x.size(-1) != c.d_model:
            raise ValueError("Expected embeddings shaped [batch, time, d_model]")
        if input_ids is not None and input_ids.shape != x.shape[:2]:
            raise ValueError("Token IDs must align with embeddings")
        if not 0 < x.size(1) <= c.max_seq_len:
            raise ValueError("Context length exceeded")
        if adaptive_exit_threshold is not None and (
            self.training
            or labels is not None
            or not hasattr(self, "exit_gate")
            or not 0 < adaptive_exit_threshold <= 1
        ):
            raise ValueError(
                "Adaptive exit requires Ouro inference and a threshold in (0,1]"
            )
        cos, sin = self.rope(x)
        mask = None
        if eos_id is not None and input_ids is not None and (input_ids == eos_id).any():
            docs = F.pad(input_ids[:, :-1] == eos_id, (1, 0)).long().cumsum(1)
            mask = (docs[:, :, None] == docs[:, None, :]).tril()[:, None]

        def run(blocks, h):
            for block in blocks:
                h = block(h, cos, sin, mask)
            return h

        e = run(self.prelude, x)
        s = e
        survival = torch.ones_like(x[..., 0], dtype=torch.float32)
        probs = []
        losses = []
        objective = 0.0
        valid = (
            labels.ne(-100)
            if labels is not None
            else torch.ones_like(survival, dtype=torch.bool)
        )

        def avg(t):
            return (t * valid).sum() / valid.sum().clamp_min(1)

        for i in range(k):
            with torch.no_grad() if i < k - c.bptt_steps else nullcontext():
                if c.use_loop_adapter:
                    s = self.adapter(
                        torch.cat((self.adapter_norm_s(s), self.adapter_norm_e(e)), -1)
                    )
                s = run(self.core_blocks, s)
                if i + 1 < k and c.loss_mode == "last" and not return_all_loops:
                    continue
                h = self.coda_norm(run(self.coda, s))
                logits = self.lm_head(h)
                if c.loss_mode == "ouro" and not c.flat:
                    hazard = self.exit_gate(h).squeeze(-1).float().sigmoid()
                    p = survival * hazard if i + 1 < k else survival + 0 * hazard
                    survival = survival * (1 - hazard)
                    if (
                        adaptive_exit_threshold is not None
                        and (1 - survival[:, -1] >= adaptive_exit_threshold).all()
                    ):
                        probs.append(p + survival if i + 1 < k else p)
                        break
                    probs.append(p)
                elif c.loss_mode == "weighted":
                    p = 2 * (i + 1) / (k * (k + 1))
                else:
                    p = float(i + 1 == k)
                if labels is not None:
                    ce = F.cross_entropy(
                        logits.reshape(-1, c.vocab_size).float(),
                        labels.reshape(-1),
                        reduction="none",
                    )
                    ce = ce.view_as(labels)
                    losses.append(avg(ce).detach())
                    term = p * ce
                    if probs:
                        term = term + c.exit_kl_beta * p * (
                            p.clamp_min(1e-30).log() + math.log(k)
                        )
                    objective = objective + avg(term)
        exits = torch.stack(probs, -1) if probs else None
        mean = (
            avg((exits * torch.arange(1, len(probs) + 1, device=x.device)).sum(-1))
            if probs
            else None
        )
        return ArcLoopOutput(
            logits,
            objective if labels is not None else None,
            tuple(losses),
            mean,
            exits,
            logits,
        )
