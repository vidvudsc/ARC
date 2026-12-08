import re

import torch

from .tokenizer import ArcLoopTokenizer


def resolve_device(device):
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if torch.backends.mps.is_available() else "cpu"
    return device


class ChatML:
    def __init__(self, source):
        self.tok = ArcLoopTokenizer(source)
        backend = self.tok.backend
        lookup = (
            backend.token_to_id if self.tok.local else backend.convert_tokens_to_ids
        )
        markers = ("<|endoftext|>", "<|im_start|>", "<|im_end|>")
        ids = [lookup(marker) for marker in markers]
        if (
            None in ids
            or len(set(ids)) != 3
            or ids[0] != self.tok.eos_id
            or any(self.tok.encode(m) != [i] for m, i in zip(markers, ids))
            or getattr(backend, "unk_token_id", None) in ids
        ):
            raise ValueError(
                f"ChatML requires distinct tokenizer entries for {markers}"
            )
        self.eos, self.start, self.end = ids
        self.newline = self.tok.encode("\n")
        self.headers = {
            role: [self.start, *self.tok.encode(role + "\n")]
            for role in ("system", "user", "assistant")
        }
        self.markers = re.compile("(" + "|".join(map(re.escape, markers)) + ")")

    def format(self, messages):
        ids, targets = [], []
        for message in messages:
            role, content = message["role"], message["content"]
            if role not in self.headers or not isinstance(content, str):
                raise ValueError("Expected a ChatML role and string content")
            # Encode literal protocol markers in message text as ordinary characters.
            body = []
            for index, part in enumerate(self.markers.split(content)):
                if index % 2:
                    body.extend(self.tok.encode(part[:1]))
                    part = part[1:]
                body.extend(self.tok.encode(part))
            header = self.headers[role]
            body.append(self.end)
            ids.extend(header + body + self.newline)
            targets.extend([-100] * len(header))
            targets.extend(body if role == "assistant" else [-100] * len(body))
            targets.extend([-100] * len(self.newline))
        return ids, targets
