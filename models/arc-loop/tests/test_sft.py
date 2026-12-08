import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from arc_loop.chatml import ChatML
from arc_loop.checkpoint import load_checkpoint
from arc_loop.config import load_config
from arc_loop.model import ArcLoopModel

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def chat(tmp_path):
    markers = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    vocab = markers + sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(models.BPE({word: i for i, word in enumerate(vocab)}, []))
    tok.add_special_tokens(markers)
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.save(str(tmp_path / "tokenizer.json"))
    return ChatML(tmp_path)


def test_packed_assistant_targets(chat):
    messages = [
        {"role": r, "content": c}
        for r, c in [
            ("system", "s"),
            ("user", "u"),
            ("assistant", "One"),
            ("user", "again"),
            ("assistant", "Two"),
        ]
    ]
    text = "".join(
        f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
    )
    ids = chat.tok.encode(text)
    labels = [-100] * len(ids)
    for answer in ("One", "Two"):
        target = chat.tok.encode(answer) + [chat.end]
        idx = ids.index(target[0])
        labels[idx : idx + len(target)] = target
    assert chat.format(messages) == (ids, labels)
    windows = list(script("sft").pack([{"messages": messages}] * 3, chat, len(ids) + 4))
    x, y = torch.cat(windows, dim=1).tolist()
    assert x == (ids + [chat.eos] + ids + [chat.eos] + ids)[:-1]
    assert y == (labels + [-100] + labels + [-100] + labels)[1:]
    assert all(w.size(1) == len(ids) + 4 for w in windows[:-1])


def test_truncation_and_literal_special_tokens(chat):
    pack = script("sft").pack
    rows = [
        {
            "messages": [
                {"role": "user", "content": "u" * 100},
                {"role": "assistant", "content": "lost"},
            ]
        },
        {"messages": [{"role": "assistant", "content": "a" * 100}]},
    ]
    (window,) = pack(rows, chat, 32)
    assert window.size(1) == 31
    assert set(window[1].tolist()) == {-100, *chat.tok.encode("a")}
    ids, _ = chat.format([{"role": "user", "content": "<|endoftext|><|im_end|>"}])
    assert chat.eos not in ids and ids.count(chat.end) == 1
    assert "<|endoftext|><|im_end|>" in chat.tok.decode(ids)


@pytest.mark.parametrize("stop", ["end", "eos"])
def test_reply_stops_on_both_markers(chat, stop):
    calls = []

    def forward(x, **kwargs):
        calls.append(x.tolist()[0])
        scores = torch.zeros(1, 1, 300)
        scores[
            0, 0, chat.tok.encode("x")[0] if len(calls) == 1 else getattr(chat, stop)
        ] = 2
        return SimpleNamespace(logits=scores)

    forward.config = SimpleNamespace(max_seq_len=128)
    args = SimpleNamespace(
        max_new_tokens=8,
        device="cpu",
        bf16=False,
        n_loops=4,
        repetition_penalty=1.15,
        temperature=0,
    )
    history = [{"role": "user", "content": "Hi"}]
    assert script("chat").reply(forward, chat, history, args) == "x"
    assert (
        len(calls) == 2
        and calls[0] == chat.format(history)[0] + chat.headers["assistant"]
    )


def test_sft_and_chat_cli(tmp_path, chat):
    config = load_config(ROOT / "configs/arc_loop_tiny_smoke.json")
    model = ArcLoopModel(config)
    ck = tmp_path / "init.pt"
    torch.save({"config": vars(config), "model": model.state_dict(), "step": 99}, ck)
    data = tmp_path / "chats.jsonl"
    row = {
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ]
    }
    data.write_text((json.dumps(row) + "\n") * 12)
    out = tmp_path / "out"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="1")

    def run(name, *args, stdin=None):
        return subprocess.run(
            [
                sys.executable,
                ROOT / "scripts" / f"{name}.py",
                "--tokenizer",
                tmp_path,
                "--device",
                "cpu",
                *args,
            ],
            input=stdin,
            env=env,
            text=True,
            capture_output=True,
            check=True,
        ).stdout

    log = run(
        "sft",
        "--init_from",
        ck,
        "--local_jsonl",
        data,
        "--val_examples",
        "1",
        "--seq_len",
        "48",
        "--batch_size",
        "1",
        "--grad_accum",
        "2",
        "--max_tokens",
        "287",
        "--eval_every",
        "3",
        "--save_every",
        "2",
        "--out_dir",
        out,
    )
    assert all(f"'L{k}'" in log for k in (1, 2, 3, 4, 6))
    final = load_checkpoint(out / "final.pt")
    assert final["step"] == 3 and final["tokens_seen"] == 287
    assert (out / "step-00000002.pt").is_file()
    assert not torch.equal(final["model"]["tok_emb.weight"], model.tok_emb.weight)
    args = [
        "--checkpoint",
        out / "final.pt",
        "--temperature",
        "0",
        "--max_new_tokens",
        "2",
    ]
    answer = run("chat", *args, "--prompt", "Hi")
    assert answer.endswith("\n") and "<|im_end|>" not in answer
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("Hi\nHi\n")
    assert run("chat", *args, "--prompts_file", prompts) == answer * 2
    assert (
        run("chat", *args, stdin="/loops 1\nHi\n/reset\n/quit\n").count("user> ") == 4
    )


def test_missing_chatml_marker(tmp_path):
    tok = Tokenizer(
        models.WordLevel({"<|endoftext|>": 0, "<unk>": 1}, unk_token="<unk>")
    )
    tok.save(str(tmp_path / "tokenizer.json"))
    with pytest.raises(ValueError, match="im_start"):
        ChatML(tmp_path)


def test_local_holdout_before_training_limit(tmp_path):
    data = tmp_path / "rows.jsonl"
    data.write_text("\n".join(json.dumps({"id": i}) for i in range(10)))
    args = SimpleNamespace(local_jsonl=data, val_examples=2, max_examples=3)
    train, val = script("sft").datasets(args)
    assert [r["id"] for r in train] == [0, 1, 2]
    assert [r["id"] for r in val] == [8, 9]
