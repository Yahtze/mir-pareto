"""Token-stream preparation and paired batch iteration.

Layout under `data/<tag>/`:
  train.bin   uint16 token stream; a unique-data budget U is the first U tokens (nested budgets)
  val.bin     uint16 held-out stream, disjoint from train, shared by every run
  meta.json   source, tokenizer, token counts
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from .config import MASK_ID


def _log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def data_dir(root: str | Path, tag: str) -> Path:
    return Path(root) / tag


def _write_stream(path: Path, chunks, target: int, label: str):
    """Write tokens from an iterator of arrays until `target` tokens, with progress."""
    t0, last, n = time.time(), time.time(), 0
    with open(path, "wb") as f:
        for arr in chunks:
            arr = arr[: target - n]
            f.write(arr.astype(np.uint16).tobytes())
            n += len(arr)
            if time.time() - last > 20 or n >= target:
                rate = n / max(time.time() - t0, 1e-9)
                eta = (target - n) / max(rate, 1e-9)
                _log(f"{label}: {n:,}/{target:,} tokens  {rate:,.0f} tok/s  eta {eta:,.0f}s")
                last = time.time()
            if n >= target:
                break
    if n < target:
        raise RuntimeError(f"{label}: source ran out at {n:,} of {target:,} tokens")


def _hf_text_chunks(dataset: str, name: str | None, text_key: str, skip_docs: int):
    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset(dataset, name, split="train", streaming=True)
    buf: list[int] = []
    for i, row in enumerate(ds):
        if i < skip_docs:
            continue
        buf.extend(enc.encode_ordinary(row[text_key]))
        buf.append(enc.eot_token)
        if len(buf) >= 1_000_000:
            yield np.array(buf, dtype=np.int64)
            buf = []
    if buf:
        yield np.array(buf, dtype=np.int64)


def _synthetic_chunks(seed: int, vocab_used: int = 512):
    """Sparse order-1 Markov source over a small vocabulary; enough structure to learn."""
    rng = np.random.default_rng(seed)
    nxt = rng.integers(0, vocab_used, size=(vocab_used, 8))
    state = int(rng.integers(vocab_used))
    while True:
        picks = rng.integers(0, 8, size=200_000)
        out = np.empty(200_000, dtype=np.int64)
        for i, p in enumerate(picks):
            state = int(nxt[state, p])
            out[i] = state
        yield out


def prepare(
    root: str | Path,
    tag: str,
    train_tokens: int,
    val_tokens: int,
    source: str = "hf",
    dataset: str = "HuggingFaceFW/fineweb-edu",
    name: str | None = "sample-10BT",
    text_key: str = "text",
):
    out = data_dir(root, tag)
    out.mkdir(parents=True, exist_ok=True)
    _log(f"preparing {tag}: train={train_tokens:,} val={val_tokens:,} source={source}")
    if source == "synthetic":
        stream = _synthetic_chunks(0)
        _write_stream(out / "train.bin", stream, train_tokens, "train")
        _write_stream(out / "val.bin", _synthetic_chunks(1), val_tokens, "val")
    else:
        # One pass over the stream: train first, then val from documents after the train docs.
        chunks = _hf_text_chunks(dataset, name, text_key, skip_docs=0)
        first = _TakeStream(chunks)
        _write_stream(out / "train.bin", first.take(train_tokens), train_tokens, "train")
        _write_stream(out / "val.bin", first.take(val_tokens), val_tokens, "val")
    meta = {
        "tag": tag,
        "source": source,
        "dataset": dataset if source != "synthetic" else "synthetic-markov",
        "name": name,
        "tokenizer": "gpt2 (tiktoken) + [MASK]=50257",
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    _log(f"done -> {out}")


class _TakeStream:
    """Hand out exactly N tokens at a time from one iterator, carrying the remainder over."""

    def __init__(self, chunks):
        self.chunks, self.carry = iter(chunks), np.empty(0, dtype=np.int64)

    def take(self, n: int):
        got = 0
        while got < n:
            if len(self.carry) == 0:
                self.carry = next(self.chunks)
            piece, self.carry = self.carry[: n - got], self.carry[n - got :]
            got += len(piece)
            yield piece


class TokenStore:
    def __init__(self, root: str | Path, tag: str):
        d = data_dir(root, tag)
        if not (d / "train.bin").exists():
            sys.exit(f"missing {d}/train.bin; run `mirp prepare` first")
        self.train = np.memmap(d / "train.bin", dtype=np.uint16, mode="r")
        self.val = np.memmap(d / "val.bin", dtype=np.uint16, mode="r")
        top = int(max(self.train[: min(len(self.train), 1_000_000)].max(), self.val[:100000].max()))
        if top >= MASK_ID:
            raise ValueError(f"token id {top} collides with the reserved MASK id {MASK_ID}")

    def budget(self, unique_tokens: int) -> np.ndarray:
        if unique_tokens > len(self.train):
            raise ValueError(f"requested U={unique_tokens:,} but train.bin has {len(self.train):,}")
        return self.train[:unique_tokens]


def epoch_order(n_seqs: int, seed: int, epoch: int) -> np.ndarray:
    """Per-epoch permutation depending only on (seed, epoch): identical across arms."""
    return np.random.default_rng([seed, epoch]).permutation(n_seqs)


def take_batch(tokens: np.ndarray, seq_ids: np.ndarray, seq_len: int) -> np.ndarray:
    starts = seq_ids * seq_len
    return tokens[starts[:, None] + np.arange(seq_len + 1)[None, :]].astype(np.int64)


def eval_windows(tokens: np.ndarray, n_tokens: int, seq_len: int) -> np.ndarray:
    n = min(n_tokens, len(tokens) - 1) // seq_len
    return np.arange(n)
