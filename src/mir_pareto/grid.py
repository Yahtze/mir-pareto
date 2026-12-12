"""Run planning: which RunSpecs make up each stage, and a resumable sequential runner."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from itertools import product
from pathlib import Path

from .config import ARMS, DEFAULT_LR, DEFAULT_WD_GRID, RunSpec, run_flops

M = 1_000_000


def load_results(runs_dir: str | Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(Path(runs_dir).glob("*/*/result.json"))]


def cell_key(r: dict) -> tuple:
    return (r["size"], r["unique_tokens"], r["compute_level"])


def best_wd(results: list[dict], size: str, u: int, e: int, arm: str) -> float:
    """Weight decay with the lowest tuning-stage validation loss for one (cell, arm)."""
    c = [
        r
        for r in results
        if r["stage"] == "tune"
        and r["size"] == size
        and r["unique_tokens"] == u
        and r["compute_level"] == e
        and r["arm"] == arm
    ]
    if not c:
        raise LookupError(f"no tune results for {size} U={u / M:g}M E={e} {arm}; run stage `tune` first")
    return min(c, key=lambda r: r["val_loss"])["weight_decay"]


def plan(
    stage: str,
    runs_dir: str | Path,
    sizes=("s5", "s15", "s40"),
    budgets=(5 * M, 10 * M, 20 * M),
    levels=(8, 16, 32),
    seeds: int = 3,
    lr: dict[str, float] | None = None,
    pilot_cell: tuple[str, int, int] = ("s15", 10 * M, 16),
    anchor_size: str = "a72",
    anchor_tokens: int = 22 * M,
    time_steps: int = 30,
    **overrides,
) -> list[RunSpec]:
    lrs = {**DEFAULT_LR, **(lr or {})}
    kw = dict(overrides)

    def mk(stage_, size, u, e, arm, seed, wd, lr_=None, **extra):
        return RunSpec(
            stage=stage_,
            size=size,
            unique_tokens=u,
            compute_level=e,
            arm=arm,
            seed=seed,
            weight_decay=wd,
            lr=lr_ if lr_ is not None else lrs[size],
            **{**kw, **extra},
        )

    mid_wd = lambda s: DEFAULT_WD_GRID[s][1]  # noqa: E731
    specs: list[RunSpec] = []

    if stage == "time":  # steady-state sec/step per size and arm, a few dozen steps each
        for s, arm in product(sizes, ARMS):
            u = budgets[0]
            specs.append(mk("time", s, u, levels[0], arm, 0, mid_wd(s), max_steps=time_steps, n_evals=1))
    elif stage == "lr":  # LR sweep at the pilot cell, baseline arm, seed 0
        s, u, e = pilot_cell
        for f in (1 / 3, 1.0, 3.0):
            specs.append(mk("lr", s, u, e, "baseline", 0, mid_wd(s), lr_=lrs[s] * f))
    elif stage == "pilot":  # noise floor: 5 seeds of all arms in one cell
        s, u, e = pilot_cell
        for seed, arm in product(range(5), ARMS):
            specs.append(mk("pilot", s, u, e, arm, seed, mid_wd(s)))
    elif stage == "tune":  # weight decay over 3 values, one seed, every arm
        for (s, u, e), arm in product(product(sizes, budgets, levels), ARMS):
            for w in DEFAULT_WD_GRID[s]:
                specs.append(mk("tune", s, u, e, arm, 0, w))
    elif stage == "final":  # chosen wd per (cell, arm), seeds 0..seeds-1
        res = load_results(runs_dir)
        for (s, u, e), arm, seed in product(product(sizes, budgets, levels), ARMS, range(seeds)):
            specs.append(mk("final", s, u, e, arm, seed, best_wd(res, s, u, e, arm)))
    elif stage == "lamcheck":  # one lambda check at the pilot cell, MIR only
        s, u, e = pilot_cell
        res = load_results(runs_dir)
        wd = best_wd(res, s, u, e, "mir")
        for lam, seed in product((0.1, 0.2, 0.8), range(seeds)):
            specs.append(mk("lamcheck", s, u, e, "mir", seed, wd, lam=lam))
    elif stage == "anchor":  # paper-range check: paper's own 72M hyperparameters, all arms
        wd = 0.4 if anchor_size == "a72" else DEFAULT_WD_GRID[anchor_size][1]
        anchor_kw = {"seq_len": 2048, "batch_seqs": 64, "micro_batch_seqs": 8, "val_tokens": 10 * M}
        anchor_kw.update(kw)
        kw = {}
        for seed, arm in product(range(seeds), ARMS):
            specs.append(mk("anchor", anchor_size, anchor_tokens, 16, arm, seed, wd, **anchor_kw))
    else:
        raise ValueError(f"unknown stage {stage!r}")
    return specs


def shard(specs: list[RunSpec], i: int, n: int) -> list[RunSpec]:
    return specs[i::n]


def summarize_plan(specs: list[RunSpec], timing: dict | None = None) -> str:
    by_arm = defaultdict(lambda: [0, 0.0, 0.0])
    for s in specs:
        row = by_arm[s.arm]
        row[0] += 1
        row[1] += run_flops(s)
        if timing and (s.size, s.arm, s.batch_seqs, s.seq_len) in timing:
            row[2] += timing[(s.size, s.arm, s.batch_seqs, s.seq_len)] * s.total_steps
    lines = [f"{len(specs)} runs"]
    for arm, (n, fl, secs) in by_arm.items():
        extra = f"  ~{secs / 3600:.1f} h measured-rate" if secs else ""
        lines.append(f"  {arm:13s} {n:4d} runs  {fl:.3e} FLOPs{extra}")
    total = sum(v[1] for v in by_arm.values())
    secs = sum(v[2] for v in by_arm.values())
    lines.append(f"  total {total:.3e} FLOPs" + (f"  ~{secs / 3600:.1f} GPU-hours at measured rates" if secs else ""))
    return "\n".join(lines)


def load_timing(runs_dir: str | Path) -> dict:
    t = {}
    for r in load_results(runs_dir):
        if r["stage"] == "time" and r.get("sec_per_step"):
            sp = r["spec"]
            t[(r["size"], r["arm"], sp["batch_seqs"], sp["seq_len"])] = r["sec_per_step"]
    return t


def execute(specs: list[RunSpec], runs_dir, data_root, device: str):
    from .train import run

    t0, n = time.time(), len(specs)
    failures = []
    for i, s in enumerate(specs, 1):
        done = (Path(runs_dir) / s.run_id / "result.json").exists()
        print(f"[{time.strftime('%H:%M:%S')}] === run {i}/{n} {'(cached) ' if done else ''}{s.run_id}", flush=True)
        try:
            run(s, runs_dir, data_root, device)
        except Exception as ex:  # keep the sweep going; report at the end
            failures.append((s.run_id, repr(ex)))
            print(f"!!! FAILED {s.run_id}: {ex!r}", flush=True)
        el = time.time() - t0
        print(
            f"[{time.strftime('%H:%M:%S')}] sweep {i}/{n} elapsed {el:,.0f}s eta {el / i * (n - i):,.0f}s", flush=True
        )
    if failures:
        print(f"{len(failures)} failed:", *[f"  {a}: {b}" for a, b in failures], sep="\n", flush=True)
        raise SystemExit(1)
    print("SWEEP COMPLETE", flush=True)
