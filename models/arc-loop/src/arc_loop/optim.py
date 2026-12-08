import math

import torch


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr, weight_decay, momentum=0.95):
        super().__init__(
            params, {"lr": lr, "weight_decay": weight_decay, "momentum": momentum}
        )

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                buf = self.state[p].setdefault("momentum_buffer", torch.zeros_like(g))
                mu = group["momentum"]
                buf.lerp_(g, 1 - mu)
                x = g.lerp(buf, mu).to(torch.bfloat16 if p.is_cuda else torch.float32)
                transpose = x.shape[0] > x.shape[1]
                if transpose:
                    x = x.T
                x = x / (x.norm() + 1e-7)
                for _ in range(5):
                    a = x @ x.T
                    x = 3.4445 * x + (-4.775 * a + 2.0315 * (a @ a)) @ x
                lr = group["lr"]
                p.mul_(1 - lr * group["weight_decay"]).add_(
                    x.T if transpose else x, alpha=-lr * 0.2 * math.sqrt(max(p.shape))
                )


class HybridOptimizer:
    def __init__(
        self, model, optimizer="muon", lr=3e-4, muon_lr=1e-3, weight_decay=0.1
    ):
        if optimizer not in {"adamw", "muon"}:
            raise ValueError(optimizer)
        hidden, decay, no_decay = [], [], []
        self.legacy_adam_groups = [[], []]
        seen = set()
        for name, p in model.named_parameters():
            if id(p) in seen or not p.requires_grad:
                continue
            seen.add(id(p))
            if p.ndim == 1 or name in {
                "tok_emb.weight",
                "exit_gate.weight",
                "lm_head.weight",
            }:
                no_decay.append(p)
                old_group = int(p.ndim != 1 and name != "tok_emb.weight")
                self.legacy_adam_groups[old_group].append(p)
            elif optimizer == "muon" and name.split(".")[-2] in {
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "w1",
                "w2",
                "w3",
                "adapter",
            }:
                hidden.append(p)
            else:
                decay.append(p)
                self.legacy_adam_groups[1].append(p)
        self.opts = {
            "adamw": torch.optim.AdamW(
                [
                    {"params": no_decay, "weight_decay": 0.0},
                    {"params": decay, "weight_decay": weight_decay},
                ],
                lr=lr,
                betas=(0.9, 0.95),
                fused=all(p.is_cuda for p in no_decay + decay),
            )
        }
        if hidden:
            self.opts["muon"] = Muon(hidden, muon_lr, weight_decay)
        for opt in self.opts.values():
            for g in opt.param_groups:
                g["base_lr"] = g["lr"]

    def set_lr_scale(self, scale):
        for opt in self.opts.values():
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * scale

    def step(self):
        for opt in self.opts.values():
            opt.step()

    def zero_grad(self):
        for opt in self.opts.values():
            opt.zero_grad(set_to_none=True)

    def state_dict(self):
        return {k: v.state_dict() for k, v in self.opts.items()}

    def load_state_dict(self, state):
        if state.keys() != self.opts.keys():
            raise ValueError("Checkpoint optimizer mismatch")
        for k, opt in self.opts.items():
            saved = state[k]
            if k == "adamw":
                groups = [dict(g) for g in saved["param_groups"]]
                if len(groups[0]["params"]) != len(opt.param_groups[0]["params"]):
                    # Older checkpoints placed the exit gate and untied head in decay.
                    ids = {
                        id(p): index
                        for params, group in zip(self.legacy_adam_groups, groups)
                        for p, index in zip(params, group["params"], strict=True)
                    }
                    for group, current in zip(groups, opt.param_groups):
                        group["params"] = [ids[id(p)] for p in current["params"]]
                for group in groups:
                    group["fused"] = opt.defaults["fused"]
                saved = dict(saved, param_groups=groups)
            opt.load_state_dict(saved)
