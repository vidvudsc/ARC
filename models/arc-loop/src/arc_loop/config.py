import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ArcLoopConfig:
    vocab_size: int = 49152
    d_model: int = 768
    n_heads: int = 12
    n_kv_heads: int = 4
    ffn_hidden: int = 2048
    n_prelude: int = 2
    n_core: int = 10
    n_coda: int = 2
    n_loops: int = 4
    bptt_steps: int = 4
    use_loop_adapter: bool = True
    loss_mode: str = "ouro"
    exit_kl_beta: float = 0.05
    max_seq_len: int = 2048
    rope_base: float = 100000.0
    tie_embeddings: bool = True

    def __post_init__(self):
        if (
            self.d_model % self.n_heads
            or self.n_heads % self.n_kv_heads
            or self.head_dim % 2
        ):
            raise ValueError("Incompatible attention dimensions")
        if min(
            self.n_loops, self.bptt_steps, self.n_core, self.max_seq_len
        ) < 1 or self.loss_mode not in {"last", "weighted", "ouro"}:
            raise ValueError("Invalid recurrence or loss configuration")

    @property
    def head_dim(self):
        return self.d_model // self.n_heads

    def effective_layers(self, n_loops=None):
        return (
            self.n_prelude
            + self.n_core * (self.n_loops if n_loops is None else n_loops)
            + self.n_coda
        )

    @property
    def block_matrices(self):
        d = self.d_model
        return 2 * d * (d + self.head_dim * self.n_kv_heads) + 3 * d * self.ffn_hidden

    def parameter_count(self):
        d = self.d_model
        return (
            self.vocab_size * d * (2 - int(self.tie_embeddings))
            + (self.n_prelude + self.n_core + self.n_coda)
            * (self.block_matrices + 4 * d + 2 * self.head_dim)
            + d
            + self.use_loop_adapter * (2 * d * d + 2 * d)
            + (self.loss_mode == "ouro" and not self.flat) * (d + 1)
        )

    @property
    def flat(self):
        return self.n_loops == 1 and not (
            self.n_prelude or self.n_coda or self.use_loop_adapter
        )

    def training_flops_per_token(self, seq_len=None):
        """Forward/backward estimate incl. causal attention and repeated vocabulary heads."""
        k = self.n_loops
        readouts = 1 if self.loss_mode == "last" else k
        blocks = self.n_prelude + k * self.n_core + readouts * self.n_coda
        return 6 * (
            blocks
            * (self.block_matrices + (seq_len or self.max_seq_len) * self.d_model)
            + readouts * self.vocab_size * self.d_model
            + k * self.use_loop_adapter * 2 * self.d_model**2
        )


def load_config(path):
    return ArcLoopConfig(**json.loads(Path(path).read_text()))
