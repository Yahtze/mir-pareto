"""Single-run trainer for the three arms: baseline, dropout_copy, mir.

Per optimizer step every arm does an NTP forward/backward on the clean batch. The second two arms
add a second forward/backward weighted by `lam`:
  mir           on a randomly masked copy (per-row ratio ~ U(mask_min, mask_max), [MASK] token,
                targets are the true next tokens at ALL positions, causal attention)
  dropout_copy  on the same clean batch, differing only by an independent dropout draw
This follows the released code (`--stage1-full-seq`, `--adaptive-loss-downscale 0.4`).
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from .config import MASK_ID, SIZES, RunSpec, flops_per_token, run_flops
from .data import TokenStore, epoch_order, eval_windows, take_batch
from .model import GPT, count_params

LOCAL_TOKEN_LIMIT = 3_000_000  # train tokens processed; non-CUDA devices refuse more


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def lr_scale(step: int, total: int, warmup_frac: float, warmdown_frac: float) -> float:
    """Warmup-stable-decay: linear warmup, flat, linear warmdown to zero."""
    warm = min(total, max(1, round(warmup_frac * total))) if warmup_frac > 0 else 0
    down = min(total, max(1, round(warmdown_frac * total))) if warmdown_frac > 0 else 0
    if warm and step < warm:
        return (step + 1) / warm
    if total <= warm or down == 0 or step <= total - down:
        return 1.0
    return min(max((total - step) / down, 0.0), 1.0)


def mask_batch(x: torch.Tensor, gen: torch.Generator, lo: float, hi: float) -> torch.Tensor:
    """Replace each input token by [MASK] with a per-row ratio drawn from U(lo, hi)."""
    B, T = x.shape
    ratio = lo + (hi - lo) * torch.rand(B, 1, generator=gen)
    hit = torch.rand(B, T, generator=gen) < ratio
    return torch.where(hit.to(x.device), torch.full_like(x, MASK_ID), x)


@torch.no_grad()
def evaluate(model, tokens, n_tokens, seq_len, device, amp, bs=16) -> float:
    model.eval()
    ids = eval_windows(tokens, n_tokens, seq_len)
    total, count = 0.0, 0
    for i in range(0, len(ids), bs):
        b = torch.from_numpy(take_batch(tokens, ids[i : i + bs], seq_len)).to(device)
        with amp:
            loss = model(b[:, :-1], b[:, 1:])
        total += loss.item() * b.shape[0]
        count += b.shape[0]
    model.train()
    return total / max(count, 1)


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def run(spec: RunSpec, runs_dir: str | Path, data_root: str | Path, device: str) -> dict:
    out = Path(runs_dir) / spec.run_id
    result_path = out / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a")

    def log(msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    steps = spec.total_steps
    tokens_done_limit = steps * spec.tokens_per_step
    if device != "cuda" and tokens_done_limit > LOCAL_TOKEN_LIMIT and not os.environ.get("MIR_ALLOW_LOCAL"):
        raise RuntimeError(
            f"refusing {tokens_done_limit:,} train tokens on {device}; limit {LOCAL_TOKEN_LIMIT:,}. "
            "Run on CUDA, or set MIR_ALLOW_LOCAL=1 deliberately."
        )

    store = TokenStore(data_root, spec.data_tag)
    train = store.budget(spec.unique_tokens)
    msize = SIZES[spec.size]

    torch.manual_seed(spec.seed)  # identical initialization for every arm at a given seed
    model = GPT(msize, spec.seq_len, spec.dropout, spec.local_attention).to(device)
    pc = count_params(model)
    torch.manual_seed(spec.seed + 10_000)  # dropout stream (independent of init)
    mask_gen = torch.Generator().manual_seed(spec.seed * 1_000_003 + 17)

    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": spec.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=spec.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device == "cuda"),
    )
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)
    acc = spec.batch_seqs // spec.micro_batch_seqs
    eval_at = set(np.linspace(0, steps, spec.n_evals + 1).round().astype(int)[1:].tolist())
    eval_at.add(steps)

    log(
        f"run {spec.run_id}\n  device={device} params={pc['total']:,} (non-emb {pc['non_embedding']:,}) "
        f"steps={steps:,} epochs={spec.epochs} steps/epoch={spec.steps_per_epoch:,} "
        f"tokens/step={spec.tokens_per_step:,} passes={spec.passes}"
    )

    curve, spe = [], spec.steps_per_epoch
    perm, perm_epoch = np.empty(0, dtype=np.int64), -1
    t_start = time.time()
    train_seconds, t_mark, t_log = 0.0, time.time(), time.time()
    run_ntp, run_aux, run_n = 0.0, 0.0, 0
    sec_per_step = None
    timing_t0 = None
    model.train()
    for step in range(steps):
        epoch, it = divmod(step, spe)
        if epoch != perm_epoch:
            perm, perm_epoch = epoch_order(spec.n_seqs, spec.seed, epoch), epoch
        ids = perm[it * spec.batch_seqs : (it + 1) * spec.batch_seqs]
        batch = torch.from_numpy(take_batch(train, ids, spec.seq_len)).to(device)
        scale = lr_scale(step, steps, spec.warmup_frac, spec.warmdown_frac)
        for g in opt.param_groups:
            g["lr"] = spec.lr * scale

        ntp_sum, aux_sum = 0.0, 0.0
        for m in range(acc):
            mb = batch[m * spec.micro_batch_seqs : (m + 1) * spec.micro_batch_seqs]
            x, y = mb[:, :-1], mb[:, 1:]
            with amp:
                loss = model(x, y)
            (loss / acc).backward()
            ntp_sum += loss.item() / acc
            if spec.arm != "baseline":
                x2 = mask_batch(x, mask_gen, spec.mask_min, spec.mask_max) if spec.arm == "mir" else x
                with amp:
                    aux = model(x2, y)
                (spec.lam * aux / acc).backward()
                aux_sum += aux.item() / acc
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), spec.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        run_ntp += ntp_sum
        run_aux += aux_sum
        run_n += 1
        if not math.isfinite(ntp_sum):
            raise RuntimeError(f"non-finite loss at step {step}")

        if step == 4 and spec.stage == "time":
            _sync(device)
            timing_t0 = time.time()
        now = time.time()
        if now - t_log > 30 or step == 0 or (step + 1) in eval_at:
            done = step + 1
            el = now - t_start
            rate = done / max(el, 1e-9)
            log(
                f"step {done:,}/{steps:,} ep {done / spe:.2f}/{spec.epochs}  ntp {run_ntp / run_n:.4f} "
                f"aux {run_aux / run_n:.4f}  gnorm {float(gnorm):.2f}  lr {spec.lr * scale:.2e}  "
                f"{rate * spec.tokens_per_step:,.0f} tok/s  elapsed {el:,.0f}s  eta {(steps - done) / rate:,.0f}s"
            )
            run_ntp = run_aux = 0.0
            run_n = 0
            t_log = now
        if (step + 1) in eval_at:
            _sync(device)
            train_seconds += time.time() - t_mark
            v = evaluate(model, store.val, spec.val_tokens, spec.seq_len, device, amp)
            curve.append({"step": step + 1, "epoch": (step + 1) / spe, "val_loss": v})
            log(f"  eval step {step + 1:,}: val {v:.4f}")
            t_mark = time.time()
    _sync(device)
    if timing_t0 is not None and steps > 5:
        sec_per_step = (time.time() - timing_t0) / (steps - 5)

    train_loss = evaluate(model, train, spec.train_eval_tokens, spec.seq_len, device, amp)
    final_val = curve[-1]["val_loss"]
    result = {
        "run_id": spec.run_id,
        "spec": spec.config_dict(),
        "stage": spec.stage,
        "size": spec.size,
        "unique_tokens": spec.unique_tokens,
        "compute_level": spec.compute_level,
        "arm": spec.arm,
        "seed": spec.seed,
        "weight_decay": spec.weight_decay,
        "lr": spec.lr,
        "lam": spec.lam,
        "epochs": spec.epochs,
        "steps": steps,
        "params": pc,
        "val_loss": final_val,
        "best_val_loss": min(c["val_loss"] for c in curve),
        "train_eval_loss": train_loss,
        "gap": final_val - train_loss,
        "curve": curve,
        "flops": run_flops(spec),
        "flops_per_token_pass": flops_per_token(msize, spec.seq_len),
        "train_seconds": train_seconds,
        "wall_seconds": time.time() - t_start,
        "sec_per_step": sec_per_step,
        "device": device,
        "torch": torch.__version__,
    }
    tmp = out / "result.json.tmp"
    tmp.write_text(json.dumps(result, indent=1))
    tmp.rename(result_path)
    log(f"done: val {final_val:.4f} train {train_loss:.4f} gap {result['gap']:.4f} wall {result['wall_seconds']:.0f}s")
    logf.close()
    return result
