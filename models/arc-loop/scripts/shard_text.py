import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from arc_loop.data import mixture_text
from arc_loop.tokenizer import ArcLoopTokenizer


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source_jsonl", type=Path)
    source.add_argument("--mix")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--shard_tokens", type=int, default=2000000)
    parser.add_argument("--max_tokens", type=int, default=100000000)
    parser.add_argument("--split", choices=["all", "train", "val"], default="all")
    parser.add_argument("--seed", type=int, default=42)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if any(a.out.iterdir()) or min(a.max_tokens, a.shard_tokens) < 1:
        parser.error("Provide an empty output directory and positive token limits")
    tok = ArcLoopTokenizer(a.tokenizer)

    def local():
        with a.source_jsonl.open() as f:
            for line in f:
                yield json.loads(line)["text"]

    texts = local() if a.source_jsonl else mixture_text(a.mix, a.seed)
    buf = []
    shards = []
    count = 0

    def flush():
        name = f"shard-{len(shards):06d}.bin"
        np.asarray(buf, dtype="<u2").tofile(a.out / name)
        shards.append({"file": name, "tokens": len(buf)})
        buf.clear()

    for doc in texts:
        if a.split != "all":
            held_out = (
                int.from_bytes(
                    hashlib.blake2b(doc.encode(), digest_size=8).digest(), "little"
                )
                % 50
                == 0
            )
            if held_out != (a.split == "val"):
                continue
        ids = (tok.encode(doc) + [tok.eos_id])[: a.max_tokens - count]
        if max(ids) > 65535 or min(ids) < 0:
            raise ValueError("Token outside uint16 range")
        count += len(ids)
        offset = 0
        while offset < len(ids):
            chunk = ids[offset : offset + a.shard_tokens - len(buf)]
            buf.extend(chunk)
            offset += len(chunk)
            if len(buf) == a.shard_tokens:
                flush()
        if count == a.max_tokens:
            break
    if buf:
        flush()
    (a.out / "manifest.json").write_text(json.dumps(shards, indent=2))
    (a.out / "summary.json").write_text(
        json.dumps(
            {"tokens": count, "eos_id": tok.eos_id, "tokenizer": a.tokenizer}, indent=2
        )
    )


if __name__ == "__main__":
    main()
    # Bypass PyArrow streaming thread teardown after all shard files are closed.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
