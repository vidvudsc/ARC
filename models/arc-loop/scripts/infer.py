import argparse

import torch

from arc_loop.checkpoint import load_checkpoint
from arc_loop.config import ArcLoopConfig
from arc_loop.model import ArcLoopModel
from arc_loop.tokenizer import ArcLoopTokenizer


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--n_loops", type=int)
    p.add_argument("--adaptive_exit_threshold", type=float)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.temperature < 0 or not 0 < a.top_p <= 1:
        p.error("Require nonnegative temperature and 0 < top_p <= 1")
    ck = load_checkpoint(a.checkpoint)
    c = ArcLoopConfig(**ck["config"])
    m = ArcLoopModel(c).to(a.device).eval()
    m.load_state_dict(ck["model"])
    del ck
    tok = ArcLoopTokenizer(a.tokenizer)
    ids = tok.encode(a.prompt) or [tok.eos_id]
    for _ in range(a.max_new_tokens):
        x = torch.tensor([ids[-c.max_seq_len :]], device=a.device)
        logits = (
            m(
                x,
                eos_id=tok.eos_id,
                n_loops=a.n_loops,
                adaptive_exit_threshold=a.adaptive_exit_threshold,
            )
            .logits[0, -1]
            .float()
        )
        if a.temperature == 0:
            token = logits.argmax().item()
        else:
            probs, order = (logits / a.temperature).softmax(-1).sort(descending=True)
            probs.masked_fill_(probs.cumsum(0) - probs >= a.top_p, 0)
            token = order[torch.multinomial(probs, 1)].item()
        ids.append(token)
        if token == tok.eos_id:
            break
    print(tok.decode(ids))


if __name__ == "__main__":
    main()
