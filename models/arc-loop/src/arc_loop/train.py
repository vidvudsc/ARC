import argparse
import json
import os
import random
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .checkpoint import load_checkpoint, save_checkpoint
from .config import load_config
from .data import PackedMemmapDataset, split_inputs_labels
from .model import ArcLoopModel
from .optim import HybridOptimizer
from .schedule import wsd_scale


def parse_loop_counts(value):
    try:
        counts = tuple(int(item) for item in value.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("Expected comma-separated positive integers") from None
    if min(counts) < 1:
        raise argparse.ArgumentTypeError("Loop counts must be positive")
    return counts


def sample_depth(counts, seed, micro_index):
    if len(counts) == 1:
        return counts[0]
    return random.Random(seed ^ (micro_index * 0x9E3779B97F4A7C15)).choice(counts)


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    for name in ["train_dir", "val_dir", "resume", "out"]:
        p.add_argument(
            "--" + name, type=Path, default=Path("out/train") if name == "out" else None
        )
    for name, default in {
        "batch_size": 2,
        "seq_len": 128,
        "grad_accum": 1,
        "total_tokens": 1000000,
        "warmup_tokens": 0,
        "decay_tokens": 0,
        "max_steps": None,
        "val_interval": 100,
        "val_batches": 4,
        "save_interval": 100,
        "keep_checkpoints": 2,
        "seed": 42,
        "eos_id": None,
        "distill_topk": 64,
    }.items():
        p.add_argument("--" + name, type=int, default=default)
    for name, default in {
        "lr": 0.0003,
        "muon_lr": 1e-3,
        "weight_decay": 0.1,
        "min_lr_ratio": 0.1,
        "clip_grad": 1.0,
        "distill_alpha": 0.3,
        "distill_temp": 2.0,
    }.items():
        p.add_argument("--" + name, type=float, default=default)
    for name in ["dry_run", "compile", "bf16", "cooldown_only"]:
        p.add_argument("--" + name, action="store_true")
    p.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    p.add_argument(
        "--decay_style", choices=["linear", "cosine", "1-sqrt"], default="linear"
    )
    p.add_argument("--train_loops", type=parse_loop_counts)
    p.add_argument("--teacher_model")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


class EpochSampler:
    """Read batches at absolute sample offsets in a stream of shuffled epochs."""

    def __init__(self, size, seed):
        self.size = size
        self.seed = seed
        self.epoch = None

    def indices(self, offset, count):
        parts = []
        while count:
            epoch, index = divmod(offset, self.size)
            if epoch != self.epoch:
                gen = torch.Generator().manual_seed(self.seed + epoch)
                self.order = torch.randperm(self.size, generator=gen)
                self.epoch = epoch
            take = min(count, self.size - index)
            parts.append(self.order[index : index + take])
            count -= take
            offset += take
        return torch.cat(parts)


def main():
    a = arguments()
    c = load_config(a.config)
    depths = a.train_loops or (c.n_loops,)
    if c.flat and any(k != 1 for k in depths):
        raise ValueError("Flat models require --train_loops 1")
    depth_count = len(set(depths))
    if a.dry_run:
        print(
            f"unique_params={c.parameter_count()} effective_layers={c.effective_layers()} training_flops_per_token={c.training_flops_per_token(a.seq_len)}"
        )
        return
    if (
        not a.train_dir
        or min(
            a.seq_len,
            a.grad_accum,
            a.batch_size,
            a.keep_checkpoints,
            a.save_interval,
            a.val_interval,
            a.val_batches,
        )
        <= 0
    ):
        raise ValueError(
            "Provide training shards and positive training dimensions/intervals"
        )
    rank, world, local = [
        int(os.environ.get(k, d))
        for k, d in [("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)]
    ]
    device = torch.device(a.device)
    if device.type == "cuda":
        device = torch.device("cuda", local)
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    torch.manual_seed(a.seed)
    raw = ArcLoopModel(c).to(device)
    opt = HybridOptimizer(raw, a.optimizer, a.lr, a.muon_lr, a.weight_decay)
    step = tokens = start = 0
    if a.resume:
        ck = load_checkpoint(a.resume)
        if ck["config"] != vars(c):
            raise ValueError("Model configuration differs from checkpoint")
        raw.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step, tokens = ck["step"], ck["tokens_seen"]
        if a.cooldown_only:
            start = ck["metadata"].get("cooldown_start", tokens)
        del ck
    if a.compile and depth_count > 1:
        config = torch._dynamo.config
        config.cache_size_limit = max(config.cache_size_limit, depth_count * 4 + 8)
    model = torch.compile(raw) if a.compile else raw
    if world > 1:
        model = DistributedDataParallel(
            model, device_ids=[local] if device.type == "cuda" else None
        )
    teacher = None
    if a.teacher_model:
        from .distill import TeacherDistiller

        teacher = TeacherDistiller(
            a.teacher_model,
            device,
            a.distill_alpha,
            a.distill_temp,
            a.distill_topk,
            bf16=a.bf16,
        )
    train = PackedMemmapDataset(a.train_dir, a.seq_len)
    val = PackedMemmapDataset(a.val_dir, a.seq_len) if a.val_dir else None
    if a.eos_id is None:
        a.eos_id = json.loads((a.train_dir / "summary.json").read_text())["eos_id"]

    sampler = EpochSampler(len(train), a.seed)

    def batch(dataset, ids):
        return split_inputs_labels(
            torch.stack([dataset[int(i)] for i in ids]).to(device), a.eos_id
        )

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=a.bf16)

    stride = a.seq_len * a.batch_size * a.grad_accum * world
    while tokens - start < a.total_tokens and (
        a.max_steps is None or step < a.max_steps
    ):
        scale = wsd_scale(
            tokens - start + stride,
            a.total_tokens,
            a.warmup_tokens,
            a.decay_tokens,
            a.decay_style,
            a.min_lr_ratio,
            a.cooldown_only,
        )
        opt.set_lr_scale(scale)
        opt.zero_grad()
        step_loss = torch.zeros((), device=device)
        for micro in range(a.grad_accum):
            micro_index = step * a.grad_accum + micro
            k = sample_depth(depths, a.seed, micro_index)
            global_batch = micro_index * world + rank
            x, y = batch(
                train, sampler.indices(global_batch * a.batch_size, a.batch_size)
            )
            with (
                model.no_sync()
                if world > 1 and micro + 1 < a.grad_accum
                else nullcontext()
            ):
                with amp():
                    output = model(x, y, eos_id=a.eos_id, n_loops=k)
                    loss = (
                        teacher.blend(x, y, output, a.eos_id)
                        if teacher
                        else output.loss
                    )
                step_loss += loss.detach() / a.grad_accum
                (loss / a.grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(raw.parameters(), a.clip_grad)
        opt.step()
        step += 1
        tokens += stride
        done = tokens - start >= a.total_tokens or step == a.max_steps
        validate = val is not None and (step % a.val_interval == 0 or done)
        save = step % a.save_interval == 0 or done
        if world > 1:
            dist.all_reduce(step_loss)
            step_loss /= world
        if rank == 0:
            print(
                f"step={step} tokens={tokens} loss={step_loss.item():.4f} lr_scale={scale:.5f}"
                + (f" k={k}" if depth_count > 1 else ""),
                flush=True,
            )
            if validate:
                metrics = None
                count = 0
                raw.eval()
                with torch.no_grad(), amp():
                    for i in range(a.val_batches):
                        gen = torch.Generator().manual_seed(a.seed + i)
                        ids = torch.randint(len(val), (a.batch_size,), generator=gen)
                        x, y = batch(val, ids)
                        o = raw(x, y, eos_id=a.eos_id, n_loops=c.n_loops, return_all_loops=True)
                        values = [o.loss, *o.per_loop_losses]
                        if o.mean_exit_step is not None:
                            values.append(o.mean_exit_step)
                        n = (y != -100).sum()
                        weighted = torch.stack(values) * n
                        metrics = weighted if metrics is None else metrics + weighted
                        count += n
                names = [
                    "val_loss",
                    *[f"L{i + 1}" for i in range(len(o.per_loop_losses))],
                ]
                if o.mean_exit_step is not None:
                    names.append("mean_exit")
                print(
                    " ".join(
                        f"{key}={value:.4f}"
                        for key, value in zip(
                            names, (metrics / count.clamp_min(1)).tolist()
                        )
                    ),
                    flush=True,
                )
                raw.train()
            if save:
                save_checkpoint(
                    a.out / f"step-{step:09d}.pt",
                    raw,
                    opt,
                    step,
                    tokens,
                    dict(
                        eos_id=a.eos_id,
                        **({"cooldown_start": start} if a.cooldown_only else {}),
                    ),
                )
                for old in sorted(a.out.glob("step-*.pt"))[: -a.keep_checkpoints]:
                    old.unlink()
        if world > 1 and (validate or save):
            dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
