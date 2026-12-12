"""Model sizes, arms, run specification, and compute accounting."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

GPT2_VOCAB = 50257
MASK_ID = 50257  # one extra token appended to the GPT-2 vocabulary, as in the paper
VOCAB_SIZE = 50258
VOCAB_PAD_TO = 64

ARMS = ("baseline", "dropout_copy", "mir")


def mlp_hidden(n_embd: int) -> int:
    """SwiGLU hidden width: 8/3 * d rounded up to a multiple of 256 (matches the paper's ladder)."""
    return -(-int(8 * n_embd / 3) // 256) * 256


@dataclass(frozen=True)
class ModelSpec:
    name: str
    n_layer: int
    n_embd: int

    @property
    def n_head(self) -> int:
        return self.n_embd // 64

    @property
    def mlp_dim(self) -> int:
        return mlp_hidden(self.n_embd)


# Small-grid sizes are named by approximate non-embedding parameters. The paper's ladder
# (Table 3) counts the untied embedding and head, so "a72" is its smallest model exactly.
SIZES: dict[str, ModelSpec] = {
    "s5": ModelSpec("s5", 6, 256),
    "s15": ModelSpec("s15", 8, 384),
    "s40": ModelSpec("s40", 12, 512),
    "a72": ModelSpec("a72", 6, 512),
    "a140": ModelSpec("a140", 9, 768),
}

# Starting learning rates per size; replace from the pilot LR sweep (see `mirp plan lr`).
DEFAULT_LR = {"s5": 6e-3, "s15": 4e-3, "s40": 3e-3, "a72": 1e-2, "a140": 3e-3}
# Weight-decay search grid per size (3 values, 4x apart). The paper's 72M optimum is 0.4.
DEFAULT_WD_GRID = {
    "s5": (0.2, 0.8, 3.2),
    "s15": (0.2, 0.8, 3.2),
    "s40": (0.2, 0.8, 3.2),
    "a72": (0.1, 0.4, 1.6),
    "a140": (0.2, 0.8, 3.2),
}


@dataclass(frozen=True)
class RunSpec:
    stage: str  # time | lr | pilot | tune | final | lamcheck | anchor | smoke
    size: str
    unique_tokens: int
    compute_level: int  # E: MIR and dropout_copy epochs; baseline runs 2E
    arm: str
    seed: int
    weight_decay: float
    lr: float
    seq_len: int = 512
    batch_seqs: int = 32
    micro_batch_seqs: int = 32
    lam: float = 0.4
    mask_min: float = 0.0
    mask_max: float = 0.5
    dropout: float = 0.1
    warmup_frac: float = 0.01
    warmdown_frac: float = 0.1
    grad_clip: float = 1.0
    local_attention: bool = True
    val_tokens: int = 2_000_000
    train_eval_tokens: int = 1_000_000
    n_evals: int = 10
    max_steps: int | None = None  # truncate for timing and smoke runs
    data_tag: str = "default"
    extra: dict = field(default_factory=dict, hash=False)

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f"unknown arm {self.arm!r}")
        if self.size not in SIZES:
            raise ValueError(f"unknown size {self.size!r}")
        if self.batch_seqs % self.micro_batch_seqs:
            raise ValueError("batch_seqs must be a multiple of micro_batch_seqs")

    @property
    def passes(self) -> int:
        return 1 if self.arm == "baseline" else 2

    @property
    def epochs(self) -> int:
        return 2 * self.compute_level if self.arm == "baseline" else self.compute_level

    @property
    def n_seqs(self) -> int:
        return (self.unique_tokens - 1) // self.seq_len

    @property
    def steps_per_epoch(self) -> int:
        return self.n_seqs // self.batch_seqs

    @property
    def total_steps(self) -> int:
        full = self.epochs * self.steps_per_epoch
        return min(full, self.max_steps) if self.max_steps else full

    @property
    def tokens_per_step(self) -> int:
        return self.batch_seqs * self.seq_len

    @property
    def run_id(self) -> str:
        u = f"{self.unique_tokens / 1e6:g}M"
        base = (
            f"{self.stage}/{self.size}_u{u}_e{self.compute_level}_{self.arm}"
            f"_wd{self.weight_decay:g}_lr{self.lr:g}_s{self.seed}"
        )
        if self.arm != "baseline" and self.lam != 0.4:
            base += f"_lam{self.lam:g}"
        if self.max_steps:
            base += f"_n{self.max_steps}"
        digest = hashlib.sha1(json.dumps(self.config_dict(), sort_keys=True).encode()).hexdigest()[:6]
        return f"{base}_{digest}"

    def config_dict(self) -> dict:
        d = asdict(self)
        d.pop("extra", None)
        return d


def param_counts(spec: ModelSpec) -> dict[str, int]:
    d, h = spec.n_embd, spec.mlp_dim
    per_layer = 4 * d * d + 3 * d * h + 2 * d + 2 * (d // spec.n_head)
    vocab = -(-VOCAB_SIZE // VOCAB_PAD_TO) * VOCAB_PAD_TO
    non_emb = spec.n_layer * per_layer + d
    emb = 2 * vocab * d
    return {"non_embedding": non_emb, "embedding": emb, "total": non_emb + emb}


def flops_per_token(spec: ModelSpec, seq_len: int) -> float:
    """Forward+backward FLOPs per token: 6 * matmul params (incl. LM head) + causal attention.

    The embedding lookup is free. Attention is 6 * L * d * T, treating every layer as global
    causal; local windows would lower it slightly, which is the conservative direction for the
    MIR-versus-baseline ratio because both sides share the same per-pass cost.
    """
    c = param_counts(spec)
    vocab = -(-VOCAB_SIZE // VOCAB_PAD_TO) * VOCAB_PAD_TO
    matmul = c["non_embedding"] + vocab * spec.n_embd
    return 6.0 * matmul + 6.0 * spec.n_layer * spec.n_embd * seq_len


def run_flops(spec: RunSpec) -> float:
    m = SIZES[spec.size]
    return flops_per_token(m, spec.seq_len) * spec.tokens_per_step * spec.total_steps * spec.passes
