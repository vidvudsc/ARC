import argparse
from pathlib import Path

import torch

from arc_loop.chatml import ChatML, resolve_device
from arc_loop.checkpoint import load_checkpoint
from arc_loop.config import ArcLoopConfig
from arc_loop.model import ArcLoopModel


@torch.inference_mode()
def reply(model, chat, history, args):
    ids, _ = chat.format(history)
    ids.extend(chat.headers["assistant"])
    generated = []
    for _ in range(args.max_new_tokens):
        x = torch.tensor([ids[-model.config.max_seq_len :]], device=args.device)
        with torch.autocast(args.device, torch.bfloat16, enabled=args.bf16):
            logits = (
                model(x, eos_id=chat.eos, n_loops=args.n_loops).logits[0, -1].float()
            )
        if args.repetition_penalty != 1:
            seen = x.unique()
            scores = logits[seen]
            logits[seen] = torch.where(
                scores < 0,
                scores * args.repetition_penalty,
                scores / args.repetition_penalty,
            )
        if args.temperature == 0:
            token = logits.argmax().item()
        else:
            probs, order = (logits / args.temperature).softmax(-1).sort(descending=True)
            probs.masked_fill_(probs.cumsum(0) - probs >= args.top_p, 0)
            token = order[torch.multinomial(probs, 1)].item()
        if token in (chat.end, chat.eos):
            break
        ids.append(token)
        generated.append(token)
    return chat.tok.decode(generated)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-135M")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prompt")
    mode.add_argument(
        "--prompts_file", type=Path, help="One independent prompt per line"
    )
    p.add_argument("--system_prompt", default="You are a helpful AI assistant.")
    p.add_argument("--n_loops", type=int, default=4)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--repetition_penalty", type=float, default=1.15)
    p.add_argument("--seed", type=int)
    p.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    p.add_argument("--bf16", action="store_true")
    a = p.parse_args()
    if (
        a.n_loops < 1
        or a.max_new_tokens < 0
        or a.temperature < 0
        or not 0 < a.top_p <= 1
        or a.repetition_penalty <= 0
    ):
        p.error("Invalid depth, length, temperature, top_p or repetition penalty")
    a.device = resolve_device(a.device)
    if a.seed is not None:
        torch.manual_seed(a.seed)
    ck = load_checkpoint(a.checkpoint)
    model = ArcLoopModel(ArcLoopConfig(**ck["config"])).to(a.device).eval()
    model.load_state_dict(ck["model"])
    del ck
    chat = ChatML(a.tokenizer)
    system = [{"role": "system", "content": a.system_prompt}] if a.system_prompt else []
    history = system.copy()

    def answer(prompt):
        history.append({"role": "user", "content": prompt})
        result = reply(model, chat, history, a)
        print(result, flush=True)
        history.append({"role": "assistant", "content": result})

    if a.prompt is not None:
        answer(a.prompt)
    elif a.prompts_file:
        with a.prompts_file.open() as prompts:
            for line in prompts:
                history = system.copy()
                answer(line.rstrip("\r\n"))
    else:
        while True:
            try:
                line = input("user> ")
            except EOFError:
                break
            if line == "/quit":
                break
            if line == "/reset":
                history = system.copy()
            elif line.split()[:1] == ["/loops"]:
                parts = line.split()
                if (
                    len(parts) == 2
                    and parts[1].isascii()
                    and parts[1].isdigit()
                    and int(parts[1]) > 0
                ):
                    a.n_loops = int(parts[1])
                else:
                    print("Usage: /loops <positive integer>")
            elif line.strip():
                answer(line)


if __name__ == "__main__":
    main()
