import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from arc_loop.checkpoint import load_checkpoint
from arc_loop.config import load_config
from arc_loop.data import split_inputs_labels
from arc_loop.model import ArcLoopModel
from arc_loop.optim import HybridOptimizer
from arc_loop.schedule import wsd_scale

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


def tiny(**overrides):
    cfg = load_config(ROOT / "configs/arc_loop_tiny_smoke.json")
    return replace(
        cfg,
        **(
            {
                "vocab_size": 96,
                "d_model": 32,
                "n_heads": 4,
                "n_kv_heads": 2,
                "ffn_hidden": 48,
            }
            | overrides
        ),
    )


@pytest.mark.parametrize(
    "name,count,depth",
    [
        ("arc_flat_40m", 50365312, 20),
        ("arc_loop_40m", 48253953, 26),
        ("arc_loop_40m_last", 48253440, 26),
        ("arc_loop_110m", 103100288, 52),
        ("arc_loop_135m", 127056641, 44),
    ],
)
def test_counts(name, count, depth):
    cfg = load_config(ROOT / f"configs/{name}.json")
    with torch.device("meta"):
        m = ArcLoopModel(cfg)
    assert sum(p.numel() for p in m.parameters()) == count == cfg.parameter_count()
    assert count <= 150000000 and cfg.effective_layers() == depth


def test_document_isolation():
    model = ArcLoopModel(tiny()).eval()
    x, y = split_inputs_labels(torch.tensor([[3, 4, 0, 8, 7, 5, 9]]), 0)
    assert y[0, 2] == -100 and y[0, 1] == 0
    a = model(x, eos_id=0).logits
    x[0, :2] = 10
    b = model(x, eos_id=0).logits
    assert (a[:, 3:] - b[:, 3:]).abs().max().item() == 0
    x[0, -1] = 11
    assert torch.equal(b[:, :-1], model(x, eos_id=0).logits[:, :-1])


def test_flat():
    m = ArcLoopModel(
        tiny(n_loops=1, n_prelude=0, n_coda=0, use_loop_adapter=False, loss_mode="last")
    )
    assert not hasattr(m, "adapter") and not hasattr(m, "exit_gate")
    x = torch.randint(96, (2, 7))
    m(x, x).loss.backward()
    assert all(p.grad is not None for p in m.parameters())


@pytest.mark.parametrize("mode", ["ouro", "weighted", "last"])
def test_loop_objective(mode):
    m = ArcLoopModel(tiny(loss_mode=mode, n_loops=4, bptt_steps=2))
    x = torch.randint(96, (1, 8))
    y = x.clone()
    y[:, -1] = -100
    features = m.tok_emb(x).detach().requires_grad_()
    grads = []
    handle = m.core_blocks[-1].register_forward_hook(
        lambda mod, args, out: grads.append(out.requires_grad)
    )
    reads = []
    hook = m.lm_head.register_forward_hook(lambda mod, args, out: reads.append(out))
    o = m(inputs_embeds=features, labels=y, return_all_loops=True)
    assert grads == [False, False, True, True]
    handle.remove()
    hook.remove()
    assert len(o.per_loop_losses) == 4
    ce = torch.stack(
        [
            torch.nn.functional.cross_entropy(z.transpose(1, 2), y, reduction="none")
            for z in reads
        ],
        -1,
    )
    if mode == "ouro":
        p = o.exit_probs
        torch.testing.assert_close(p.sum(-1), torch.ones_like(x).float())
        expected = (p * ce + 0.05 * p * (p * 4).log()).sum(-1)
        assert 1 <= o.mean_exit_step <= 4
    elif mode == "weighted":
        expected = (ce * torch.arange(1, 5) / 10).sum(-1)
    else:
        expected = ce[:, :, -1]
    torch.testing.assert_close(o.loss, expected[y != -100].mean())
    o.loss.backward()
    assert features.grad.abs().sum() > 0
    assert m(x, x, n_loops=6).loss.isfinite()


@pytest.mark.parametrize("mode", ["muon", "adamw"])
def test_optimizer(mode):
    m = ArcLoopModel(tiny(tie_embeddings=False))
    opt = HybridOptimizer(m, mode)
    assert opt.opts["adamw"].defaults["betas"] == (0.9, 0.95)
    if mode == "muon":
        assert opt.opts["muon"].defaults["lr"] == 1e-3
    seen = set()
    names = {id(p): n for n, p in m.named_parameters()}
    for key, sub in opt.opts.items():
        for group in sub.param_groups:
            for p in group["params"]:
                assert id(p) not in seen
                seen.add(id(p))
                if key == "muon":
                    assert p.ndim == 2 and names[id(p)].split(".")[-2] in {
                        "adapter",
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj",
                        "w1",
                        "w2",
                        "w3",
                    }
                if p.ndim == 1 or names[id(p)] in {
                    "exit_gate.weight",
                    "lm_head.weight",
                    "tok_emb.weight",
                }:
                    assert key == "adamw"
                    assert group["weight_decay"] == 0
    assert seen == names.keys()
    x = torch.randint(96, (1, 8))
    m(x, x).loss.backward()
    before = m.core_blocks[0].attn.q_proj.weight.detach().clone()
    opt.set_lr_scale(0.5)
    opt.step()
    assert not torch.equal(before, m.core_blocks[0].attn.q_proj.weight)
    assert all(p.isfinite().all() for p in m.parameters())
    restored = HybridOptimizer(m, mode)
    restored.load_state_dict(opt.state_dict())
    torch.testing.assert_close(restored.state_dict(), opt.state_dict())


@pytest.mark.parametrize(
    "style,mid", [("linear", 0.55), ("1-sqrt", 1 - 0.9 * 0.5**0.5), ("cosine", 0.55)]
)
def test_wsd(style, mid):
    def scale(t, cd=False):
        return wsd_scale(t, 100, 10, 20, style, 0.1, cd)

    assert [scale(t) for t in (0, 5, 10, 50, 80, 100, 120)] == [
        0,
        0.5,
        1,
        1,
        1,
        0.1,
        0.1,
    ]
    assert scale(90) == pytest.approx(mid)
    assert [scale(t, True) for t in (0, 50, 100)] == pytest.approx([1, mid, 0.1])


def test_cli(tmp_path):
    env = os.environ | {
        "PYTHONPATH": str(ROOT / "src"),
        "OMP_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    def run(*cmd):
        result = subprocess.run(
            [sys.executable, *map(str, cmd)],
            cwd=ROOT,
            check=False,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        print(result.stdout)
        assert result.returncode == 0, result.stdout
        return result.stdout

    fixture = tmp_path / "fixture"
    data = tmp_path / "shards"
    out = tmp_path / "train"
    run("scripts/make_smoke_fixture.py", "--out", fixture)
    run(
        "scripts/shard_text.py",
        "--source_jsonl",
        fixture / "text.jsonl",
        "--tokenizer",
        fixture,
        "--out",
        data,
        "--max_tokens",
        4096,
        "--shard_tokens",
        2048,
    )
    base = [
        "-m",
        "arc_loop.train",
        "--device",
        "cpu",
        "--config",
        "configs/arc_loop_tiny_smoke.json",
        "--train_dir",
        data,
        "--val_dir",
        data,
        "--out",
        out,
        "--seq_len",
        16,
        "--batch_size",
        1,
        "--val_batches",
        1,
        "--save_interval",
        2,
    ]
    first = out / "step-000000005.pt"
    second = out / "step-000000008.pt"
    last = out / "step-000000011.pt"
    run(*base, "--train_loops", "1,2,3", "--max_steps", 5)
    run(*base, "--train_loops", "1,2,3", "--resume", first, "--max_steps", 8)
    result = run(*base, "--train_loops", "2,3,4,5", "--resume", second, "--cooldown_only", "--total_tokens", 48)
    assert "mean_exit=" in result and "lr_scale=0.10000" in result
    ck = load_checkpoint(last)
    assert ck["tokens_seen"] == 176 and ck["metadata"]["cooldown_start"] == 128
    assert len(list(out.glob("*.pt"))) == 2
    run(
        "scripts/eval_loops.py",
        "--checkpoint",
        last,
        "--val_dir",
        data,
        "--seq_len",
        16,
        "--batches",
        2,
    )
    run(
        "scripts/infer.py",
        "--checkpoint",
        last,
        "--prompt",
        "Arc",
        "--tokenizer",
        fixture,
        "--max_new_tokens",
        3,
        "--n_loops",
        6,
        "--adaptive_exit_threshold",
        0.8,
    )


def test_adaptive_readout():
    m = ArcLoopModel(tiny()).eval()
    x = torch.randint(96, (1, 8))
    with torch.no_grad():
        m.exit_gate.weight.zero_()
        m.exit_gate.bias.zero_()
        out = m(x, n_loops=8, adaptive_exit_threshold=0.7)
        assert out.exit_probs.shape[-1] == 2
        torch.testing.assert_close(out.exit_probs.sum(-1), torch.ones_like(x).float())
        torch.testing.assert_close(out.logits, m(x, n_loops=2).logits)


def test_local_tokenizer_formats(tmp_path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    from arc_loop.tokenizer import ArcLoopTokenizer

    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        ["hello world"],
        trainers.BpeTrainer(
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<|endoftext|>"],
        ),
    )
    backend.model.save(str(tmp_path))
    raw = ArcLoopTokenizer(tmp_path)
    backend.save(str(tmp_path / "tokenizer.json"))
    serialized = ArcLoopTokenizer(tmp_path)
    prompt = "Hello,  world!"
    assert raw.encode(prompt) == serialized.encode(prompt)
    assert raw.decode(raw.encode(prompt)) == prompt


def test_epoch_sampler():
    from arc_loop.train import EpochSampler

    ranks = [EpochSampler(7, 42), EpochSampler(7, 42)]
    stream = torch.cat([ranks[i % 2].indices(i * 3, 3) for i in range(7)])
    epochs = stream.view(3, 7)
    for epoch in epochs:
        assert epoch.sort().values.tolist() == list(range(7))
    assert not torch.equal(epochs[0], epochs[1])
    assert torch.equal(EpochSampler(7, 42).indices(12, 9), stream[12:])


def test_teacher_blend(monkeypatch):
    from types import SimpleNamespace

    from arc_loop.distill import TeacherDistiller

    class Teacher(torch.nn.Module):
        def forward(self, ids, use_cache):
            calls.append(ids.shape)
            assert not use_cache and not torch.is_grad_enabled()
            return SimpleNamespace(logits=torch.nn.functional.one_hot(ids, 96).float())

    calls = []
    teacher = Teacher()
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoModelForCausalLM=SimpleNamespace(
                from_pretrained=lambda name, dtype: teacher.to(dtype)
            )
        ),
    )
    distiller = TeacherDistiller("fixture", "cpu", alpha=1.0, temp=2.0, topk=8)
    x, y = split_inputs_labels(torch.tensor([[1, 0, 3, 5, 4], [2, 1, 0, 4, 6]]), 0)
    student = ArcLoopModel(tiny())
    out = student(x, y, eos_id=0)
    out.final_logits.retain_grad()
    loss = distiller.blend(x, y, out, eos_id=0)
    assert loss.isfinite() and not teacher.training
    loss.backward()
    assert calls == [x.shape]
    assert torch.count_nonzero(out.final_logits.grad[y == -100]) == 0
    assert student.lm_head.weight.grad.isfinite().all()
    assert student.lm_head.weight.grad.abs().sum() > 0


def test_sampling_after_resume():
    from arc_loop.train import parse_loop_counts, sample_depth

    depths = parse_loop_counts("1,2,3,4")
    def sequence(start):
        return [sample_depth(depths, 42, step * 3 + micro)
                for step in range(start, 10) for micro in range(3)]

    full = sequence(0)
    assert set(full) == set(depths)
    assert sequence(4) == full[12:]


@pytest.mark.parametrize("depth", [1, 2, 5, 6])
@pytest.mark.parametrize("mode", ["last", "ouro"])
def test_sampled_depth_gradients(depth, mode):
    model = ArcLoopModel(tiny(loss_mode=mode, bptt_steps=4))
    x = torch.randint(96, (1, 8))
    tracked = []
    model.core_blocks[-1].register_forward_hook(
        lambda module, args, output: tracked.append(output.requires_grad)
    )
    out = model(x, x, n_loops=depth)
    assert tracked == [i >= depth - 4 for i in range(depth)]
    assert out.loss.isfinite()
    out.loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
