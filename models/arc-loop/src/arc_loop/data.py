import bisect
import json
import random
from pathlib import Path

import numpy as np
import torch


def mixture_text(path, seed=42):
    from datasets import load_dataset

    rows = [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]
    streams = []
    for r in rows:
        dataset = load_dataset(
            r["dataset"],
            r.get("config"),
            data_dir=r.get("data_dir"),
            split="train",
            streaming=True,
        )
        streams.append(iter(dataset))
    rng = random.Random(seed)
    while rows:
        i = rng.choices(range(len(rows)), weights=[r["weight"] for r in rows])[0]
        record = next(streams[i], None)
        if record is None:
            del rows[i], streams[i]
        else:
            yield record[rows[i]["text_field"]]


class PackedMemmapDataset(torch.utils.data.Dataset):
    def __init__(self, directory, seq_len):
        self.length = seq_len
        self.shards = []
        self.ends = []
        count = 0
        for path in sorted(Path(directory).glob("*.bin")):
            shard = np.memmap(path, mode="r", dtype="<u2")
            self.shards.append(shard)
            count += max(0, (len(shard) - 1) // seq_len)
            self.ends.append(count)
        if not count:
            raise ValueError(f"No complete sequences in {directory}")

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        i = bisect.bisect_right(self.ends, index)
        pos = (index - (self.ends[i - 1] if i else 0)) * self.length
        return torch.from_numpy(
            self.shards[i][pos : pos + self.length + 1].astype(np.int64)
        )


def split_inputs_labels(batch, eos_id=None):
    x = batch[:, :-1]
    labels = batch[:, 1:].clone()
    if eos_id is not None:
        labels.masked_fill_(x == eos_id, -100)
    return x, labels
