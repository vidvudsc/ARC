import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch


def save_checkpoint(path, model, optimizer, step, tokens_seen, metadata=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = f.name
    try:
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": asdict(model.config),
                "step": step,
                "tokens_seen": tokens_seen,
                "metadata": metadata or {},
            },
            tmp,
        )
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def load_checkpoint(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=True)
