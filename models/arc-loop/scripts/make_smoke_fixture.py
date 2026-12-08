import argparse
import json
import random
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(137)
    docs = [
        "Arc loop sample " + str(i) + " " + rng.randbytes(128).hex()
        for i in range(1024)
    ]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        docs,
        trainers.BpeTrainer(
            vocab_size=4096,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<|endoftext|>"],
        ),
    )
    tok.save(str(out / "tokenizer.json"))
    (out / "text.jsonl").write_text(
        "".join(json.dumps({"text": s}) + "\n" for s in docs)
    )


if __name__ == "__main__":
    main()
