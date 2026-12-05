import argparse
import math

import torch
import torch.nn.functional as F

from arc_loop.checkpoint import load_checkpoint
from arc_loop.config import ArcLoopConfig
from arc_loop.data import PackedMemmapDataset, split_inputs_labels
from arc_loop.model import ArcLoopModel


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--val_dir", required=True)
    p.add_argument("--loops", default="1,2,3,4,6,8")
    p.add_argument("--seq_len", type=int, default=128)
    p.add_argument("--batches", type=int, default=16)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    ck = load_checkpoint(a.checkpoint)
    m = ArcLoopModel(ArcLoopConfig(**ck["config"])).to(a.device).eval()
    m.load_state_dict(ck["model"])
    eos = ck["metadata"]["eos_id"]
    del ck
    ds = PackedMemmapDataset(a.val_dir, a.seq_len)
    print("loops   final_CE   perplexity   mean_exit")
    for k in map(int, a.loops.split(",")):
        ce = exit_sum = count = 0
        for i in range(min(len(ds), a.batches)):
            x, y = split_inputs_labels(ds[i][None].to(a.device), eos)
            o = m(x, y, n_loops=k, eos_id=eos)
            n = (y != -100).sum().item()
            ce += F.cross_entropy(
                o.final_logits.transpose(1, 2), y, reduction="sum"
            ).item()
            count += n
            exit_sum += n * (
                o.mean_exit_step.item() if o.mean_exit_step is not None else k
            )
        if not count:
            raise ValueError("No valid evaluation targets")
        print(
            f"{k:5d} {ce / count:10.4f} {math.exp(ce / count):12.3f} {exit_sum / count:11.3f}"
        )


if __name__ == "__main__":
    main()
