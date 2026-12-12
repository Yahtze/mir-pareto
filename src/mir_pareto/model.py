"""Llama-style decoder with QK-norm, RoPE, SwiGLU and interleaved local/global attention.

Mirrors the architecture of the paper's released code: RMSNorm, untied LM head, window
pattern SSSL (short window = T/2, last layer always global), dropout on the attention output.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import VOCAB_PAD_TO, VOCAB_SIZE, ModelSpec


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), weight=self.weight.to(x.dtype), eps=self.eps)


def rotary_tables(seq_len: int, head_dim: int, base: float = 10000.0):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    freqs = torch.outer(torch.arange(seq_len).float(), inv)
    return freqs.cos(), freqs.sin()


def apply_rotary(x, cos, sin):
    # x: (B, T, H, hd)
    x1, x2 = x.chunk(2, dim=-1)
    cos, sin = cos[None, :, None, :], sin[None, :, None, :]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, d: int, n_head: int, dropout: float):
        super().__init__()
        self.n_head, self.hd = n_head, d // n_head
        self.c_q = nn.Linear(d, d, bias=False)
        self.c_k = nn.Linear(d, d, bias=False)
        self.c_v = nn.Linear(d, d, bias=False)
        self.c_proj = nn.Linear(d, d, bias=False)
        self.q_norm = RMSNorm(self.hd)
        self.k_norm = RMSNorm(self.hd)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cos, sin, mask):
        B, T, C = x.shape
        q = self.c_q(x).view(B, T, self.n_head, self.hd)
        k = self.c_k(x).view(B, T, self.n_head, self.hd)
        v = self.c_v(x).view(B, T, self.n_head, self.hd)
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        if mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.drop(self.c_proj(y.transpose(1, 2).reshape(B, T, C)))


class MLP(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.c_gate = nn.Linear(d, hidden, bias=False)
        self.c_fc = nn.Linear(d, hidden, bias=False)
        self.c_proj = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x))


class Block(nn.Module):
    def __init__(self, spec: ModelSpec, dropout: float):
        super().__init__()
        self.attn_norm = RMSNorm(spec.n_embd)
        self.attn = Attention(spec.n_embd, spec.n_head, dropout)
        self.mlp_norm = RMSNorm(spec.n_embd)
        self.mlp = MLP(spec.n_embd, spec.mlp_dim)

    def forward(self, x, cos, sin, mask):
        x = x + self.attn(self.attn_norm(x), cos, sin, mask)
        return x + self.mlp(self.mlp_norm(x))


class GPT(nn.Module):
    cos: torch.Tensor
    sin: torch.Tensor
    dist: torch.Tensor

    def __init__(
        self,
        spec: ModelSpec,
        seq_len: int,
        dropout: float = 0.1,
        local_attention: bool = True,
        window_pattern: str = "SSSL",
    ):
        super().__init__()
        self.spec, self.seq_len = spec, seq_len
        vocab = -(-VOCAB_SIZE // VOCAB_PAD_TO) * VOCAB_PAD_TO
        self.vocab = vocab
        self.wte = nn.Embedding(vocab, spec.n_embd)
        self.blocks = nn.ModuleList(Block(spec, dropout) for _ in range(spec.n_layer))
        self.final_norm = RMSNorm(spec.n_embd)
        self.lm_head = nn.Linear(spec.n_embd, vocab, bias=False)
        # window per layer: None = global causal; int = causal with that many extra left keys
        pat = window_pattern.upper()
        self.windows: list[int | None] = []
        for i in range(spec.n_layer):
            short = pat[i % len(pat)] == "S" and local_attention
            self.windows.append(seq_len // 2 if short and i != spec.n_layer - 1 else None)
        cos, sin = rotary_tables(seq_len, spec.n_embd // spec.n_head)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        idx = torch.arange(seq_len)
        dist = idx[:, None] - idx[None, :]
        self.register_buffer("dist", dist, persistent=False)
        self._masks: dict[int, torch.Tensor] = {}
        self.init_weights()

    def init_weights(self):
        d = self.spec.n_embd

        def tn(t, std):
            nn.init.trunc_normal_(t, mean=0.0, std=std, a=-2 * std, b=2 * std)

        tn(self.wte.weight, 1.0 / d)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                tn(m.weight, 1.0 / math.sqrt(m.in_features))

    def _mask(self, window: int | None, T: int):
        if window is None:
            return None
        if window not in self._masks:
            dist = self.dist
            self._masks[window] = (dist >= 0) & (dist <= window)
        return self._masks[window][:T, :T]

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.wte(idx)
        cos, sin = self.cos[:T].to(x.dtype), self.sin[:T].to(x.dtype)
        for blk, w in zip(self.blocks, self.windows, strict=True):
            x = blk(x, cos, sin, self._mask(w, T))
        logits = self.lm_head(self.final_norm(x))
        if targets is None:
            return logits
        return F.cross_entropy(logits.float().view(-1, self.vocab), targets.reshape(-1))


def count_params(model: GPT) -> dict[str, int]:
    emb = model.wte.weight.numel() + model.lm_head.weight.numel()
    total = sum(p.numel() for p in model.parameters())
    return {"total": total, "embedding": emb, "non_embedding": total - emb}
