from pathlib import Path


class ArcLoopTokenizer:
    def __init__(self, source="HuggingFaceTB/SmolLM2-135M"):
        path = Path(source)
        self.local = path.exists()
        if self.local:
            from tokenizers import Tokenizer, decoders, models, pre_tokenizers

            file = path / "tokenizer.json" if path.is_dir() else path
            if file.is_file() and file.name != "vocab.json":
                self.backend = Tokenizer.from_file(str(file))
            else:
                root = path if path.is_dir() else path.parent
                self.backend = Tokenizer(
                    models.BPE.from_file(
                        str(root / "vocab.json"), str(root / "merges.txt")
                    )
                )
                self.backend.pre_tokenizer = pre_tokenizers.ByteLevel(
                    add_prefix_space=False
                )
                self.backend.decoder = decoders.ByteLevel()
            self.eos_id = next(
                (
                    v
                    for t in ("<|endoftext|>", "</s>", "<eos>")
                    if (v := self.backend.token_to_id(t)) is not None
                ),
                None,
            )
        else:
            from transformers import AutoTokenizer

            self.backend = AutoTokenizer.from_pretrained(source)
            self.eos_id = self.backend.eos_token_id
        if self.eos_id is None:
            raise ValueError("Tokenizer requires an EOS token")

    def encode(self, text):
        result = self.backend.encode(text, add_special_tokens=False)
        return result.ids if self.local else result

    def decode(self, ids):
        return self.backend.decode(ids, skip_special_tokens=True)
