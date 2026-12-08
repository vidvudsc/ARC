import argparse
import json
import random
from itertools import islice
from pathlib import Path

import torch

from arc_loop.chatml import ChatML, resolve_device
from arc_loop.checkpoint import load_checkpoint, save_checkpoint
from arc_loop.config import ArcLoopConfig
from arc_loop.model import ArcLoopModel
from arc_loop.optim import HybridOptimizer
from arc_loop.schedule import wsd_scale


def datasets(args):
    if args.local_jsonl:
        with args.local_jsonl.open() as f:
            rows = [json.loads(line) for line in f if line.strip()]
    else:
        from datasets import load_dataset

        splits = load_dataset(args.dataset, args.dataset_config)
        rows = splits[args.split]
        if "test" in splits and args.split != "test":
            return islice(rows, args.max_examples), islice(
                splits["test"], args.val_examples
            )
    n = len(rows)
    holdout = min(args.val_examples, n - 1) if n else 0
    boundary = n - holdout
    end = boundary if args.max_examples is None else min(boundary, args.max_examples)
    return (rows[i] for i in range(end)), (rows[i] for i in range(boundary, n))


def pack(rows, chat, length):
    """Shift once across the stream, carrying one input token across window edges."""
    ids, targets = [], []
    started = False
    for row in rows:
        turn, labels = chat.format(row["messages"])
        turn, labels = turn[:length], labels[:length]
        if all(label == -100 for label in labels):
            continue
        if started:
            ids.append(chat.eos)
            targets.append(-100)
        started = True
        ids.extend(turn)
        targets.extend(labels)
        while len(ids) > length:
            if any(label != -100 for label in targets[1 : length + 1]):
                yield torch.tensor(
                    [ids[:length], targets[1 : length + 1]], dtype=torch.int32
                )
            del ids[:length], targets[:length]
    if any(label != -100 for label in targets[1:]):
        yield torch.tensor([ids[:-1], targets[1:]], dtype=torch.int32)


def batches(windows, batch_size, rng=None):
    order = list(range(len(windows)))
    tail = (
        order.pop()
        if len(order) > 1 and windows[-1].shape != windows[0].shape
        else None
    )
    if rng:
        rng.shuffle(order)
    for start in range(0, len(order), batch_size):
        yield torch.stack(
            [windows[i] for i in order[start : start + batch_size]], dim=1
        )
    if tail is not None:
        yield windows[tail].unsqueeze(1)


@torch.no_grad()
def evaluate(model, windows, depths, chat, a):
    model.eval()
    totals = dict.fromkeys(depths, 0.0)
    count = 0
    for batch in batches(windows, a.batch_size):
        x, y = batch.to(a.device, torch.long)
        n = (y != -100).sum().item()
        with torch.autocast(a.device, torch.bfloat16, enabled=a.bf16):
            for k in depths:
                out = model(x, y, eos_id=chat.eos, n_loops=k)
                totals[k] += out.per_loop_losses[-1].item() * n
                del out
        count += n
    model.train()
    return {f"L{k}": round(total / count, 5) for k, total in totals.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init_from", required=True)
    p.add_argument("--out_dir", type=Path, default=Path("out/sft"))
    p.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--dataset", default="HuggingFaceTB/smol-smoltalk")
    p.add_argument("--dataset_config")
    p.add_argument("--split", default="train")
    p.add_argument("--local_jsonl", type=Path)
    p.add_argument("--val_examples", type=int, default=500)
    p.add_argument("--max_examples", type=int)
    p.add_argument(
        "--max_tokens",
        type=int,
        help="Override epochs with a packed input token budget",
    )
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--seq_len", type=int, default=2048)
    p.add_argument("--train_loops", default="2,3,4,5,6")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--min_lr", type=float, default=0.0)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--save_every", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--compile", action="store_true")
    a = p.parse_args()
    depths = [int(x) for x in a.train_loops.split(",")]
    if (
        min(a.epochs, a.batch_size, a.grad_accum, a.seq_len, *depths) < 1
        or any(v is not None and v <= 0 for v in (a.max_examples, a.max_tokens))
        or min(a.val_examples, a.eval_every, a.save_every, a.weight_decay, a.grad_clip)
        < 0
        or not 0 <= a.warmup_ratio <= 1
        or a.lr <= 0
        or not 0 <= a.min_lr <= a.lr
    ):
        p.error("Invalid SFT data, optimizer or schedule arguments")
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    a.device = resolve_device(a.device)
    ck = load_checkpoint(a.init_from)
    model = ArcLoopModel(ArcLoopConfig(**ck["config"])).to(a.device)
    model.load_state_dict(ck["model"])
    del ck
    if a.seq_len > model.config.max_seq_len:
        p.error("--seq_len exceeds checkpoint context length")
    chat = ChatML(a.tokenizer)
    rows, heldout = datasets(a)
    train = list(pack(rows, chat, a.seq_len))
    val = list(pack(heldout, chat, a.seq_len))
    if not train:
        p.error("No assistant targets in training data after truncation")
    budget = a.max_tokens or a.epochs * sum(w.shape[1] for w in train)
    warmup = int(budget * a.warmup_ratio)
    opt = HybridOptimizer(model, "adamw", lr=a.lr, weight_decay=a.weight_decay)
    if a.compile:
        torch._dynamo.config.cache_size_limit = max(
            64, torch._dynamo.config.cache_size_limit
        )
    net = torch.compile(model) if a.compile else model
    eval_depths = [1, 2, 3, 4] + ([6] if 6 in depths else [])
    if val and a.eval_every:
        print(f"step=0 val_loss={evaluate(model, val, eval_depths, chat, a)}", flush=True)
    step = tokens = 0
    while tokens < budget:
        stream = batches(train, a.batch_size, rng)
        while tokens < budget and (group := list(islice(stream, a.grad_accum))):
            k = rng.choice(depths)
            start = tokens
            pending = []
            for batch in group:
                # The final token budget can end midway through a batch or a window.
                length = batch.size(-1)
                full, extra = divmod(budget - tokens, length)
                full = min(full, batch.size(1))
                if full:
                    pending.append(batch[:, :full])
                    tokens += full * length
                if full < batch.size(1) and extra:
                    pending.append(batch[:, full : full + 1, :extra])
                    tokens += extra
                if tokens == budget:
                    break
            supervised = [(b, int(b[1].ne(-100).sum())) for b in pending]
            targets = sum(n for _, n in supervised)
            if targets == 0:
                continue
            position = min(tokens, warmup) if start < warmup else tokens
            if start == 0 and not warmup:
                position = 0
            scale = wsd_scale(
                position, budget, warmup, budget - warmup, "cosine", a.min_lr / a.lr
            )
            opt.set_lr_scale(scale)
            opt.zero_grad()
            loss_sum = 0.0
            for batch, n in supervised:
                if n:
                    x, y = batch.to(a.device, torch.long)
                    with torch.autocast(a.device, torch.bfloat16, enabled=a.bf16):
                        loss = net(x, y, eos_id=chat.eos, n_loops=k).loss
                    (loss * (n / targets)).backward()
                    loss_sum += loss.detach().item() * n
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
            opt.step()
            step += 1
            print(
                f"step={step} tokens={tokens} train_loss={loss_sum / targets:.5f} "
                f"lr={a.lr * scale:.3g} k={k}",
                flush=True,
            )
            if val and a.eval_every and step % a.eval_every == 0:
                print(
                    f"val_loss={evaluate(model, val, eval_depths, chat, a)}", flush=True
                )
            if a.save_every and step % a.save_every == 0:
                save_checkpoint(
                    a.out_dir / f"step-{step:08d}.pt", model, opt, step, tokens
                )
    if not step:
        p.error("Token budget ended before any assistant targets")
    if val and a.eval_every and step % a.eval_every != 0:
        print(f"final val_loss={evaluate(model, val, eval_depths, chat, a)}", flush=True)
    save_checkpoint(a.out_dir / "final.pt", model, opt, step, tokens)


if __name__ == "__main__":
    main()
