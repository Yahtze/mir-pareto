"""`mirp` command line: prepare data, plan/run stages, analyze."""

from __future__ import annotations

import argparse
import os
import sys

from . import grid
from .config import SIZES, flops_per_token, param_counts

M = 1_000_000


def _csv(s: str, cast=str):
    return tuple(cast(x) for x in s.split(","))


def _tokens(s: str) -> int:
    return int(float(s[:-1]) * M) if s.lower().endswith("m") else int(s)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mirp", description=__doc__)
    p.add_argument("--runs", default="runs")
    p.add_argument("--data", default="data")
    p.add_argument("--tag", default="default", help="data tag under --data")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare", help="tokenize a text stream into train.bin / val.bin")
    s.add_argument("--train-tokens", type=_tokens, default=20 * M)
    s.add_argument("--val-tokens", type=_tokens, default=2 * M)
    s.add_argument("--source", choices=("hf", "synthetic"), default="hf")
    s.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    s.add_argument("--name", default="sample-10BT")

    sub.add_parser("sizes", help="parameter counts and FLOPs per token for every size")

    for name in ("plan", "run"):
        s = sub.add_parser(name, help=f"{name} a stage")
        s.add_argument("stage", choices=("time", "lr", "pilot", "tune", "final", "lamcheck", "anchor"))
        s.add_argument("--sizes", type=_csv, default=("s5", "s15", "s40"))
        s.add_argument("--budgets", type=lambda x: _csv(x, _tokens), default=(5 * M, 10 * M, 20 * M))
        s.add_argument("--levels", type=lambda x: _csv(x, int), default=(8, 16, 32))
        s.add_argument("--seeds", type=int, default=3)
        s.add_argument("--lr", nargs="*", default=[], metavar="SIZE=LR")
        s.add_argument("--seq-len", type=int)
        s.add_argument("--batch-seqs", type=int)
        s.add_argument("--micro-batch-seqs", type=int)
        s.add_argument("--time-steps", type=int, default=30)
        s.add_argument("--max-steps", type=int, help="truncate every run (smoke tests)")
        s.add_argument("--val-tokens", type=_tokens)
        s.add_argument("--pilot-cell", default="s15:10M:16", help="size:U:E")
        s.add_argument("--shard", default="0/1", help="i/n split for parallel workers")
        if name == "run":
            s.add_argument("--device", default="auto")

    s = sub.add_parser("analyze", help="margin map, noise floor, accounting")
    s.add_argument("--out", default="reports")
    s.add_argument("--z", type=float, default=2.0)
    return p


def _plan_from(a) -> list:
    over = {
        k: getattr(a, k)
        for k in ("seq_len", "batch_seqs", "micro_batch_seqs", "max_steps", "val_tokens")
        if getattr(a, k, None) is not None
    }
    if "batch_seqs" in over and "micro_batch_seqs" not in over:
        over["micro_batch_seqs"] = over["batch_seqs"]
    ps, pu, pe = a.pilot_cell.split(":")
    specs = grid.plan(
        a.stage,
        a.runs,
        sizes=a.sizes,
        budgets=a.budgets,
        levels=a.levels,
        seeds=a.seeds,
        lr={k: float(v) for k, v in (x.split("=") for x in a.lr)},
        pilot_cell=(ps, _tokens(pu), int(pe)),
        time_steps=a.time_steps,
        data_tag=a.tag,
        **over,
    )
    i, n = (int(x) for x in a.shard.split("/"))
    return grid.shard(specs, i, n)


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.cmd == "prepare":
        from .data import prepare

        prepare(a.data, a.tag, a.train_tokens, a.val_tokens, a.source, a.dataset, a.name)
        # HF streaming leaves non-daemon threads that keep the process alive after the work is done.
        sys.stdout.flush()
        os._exit(0)
    elif a.cmd == "sizes":
        print(f"{'size':6s} {'layers':>6s} {'d':>5s} {'non-emb':>12s} {'embedding':>12s} {'GFLOP/tok(T=512)':>18s}")
        for k, m in SIZES.items():
            c = param_counts(m)
            print(
                f"{k:6s} {m.n_layer:6d} {m.n_embd:5d} {c['non_embedding']:12,d} {c['embedding']:12,d} "
                f"{flops_per_token(m, 512) / 1e9:18.3f}"
            )
    elif a.cmd == "plan":
        specs = _plan_from(a)
        for s in specs[:12]:
            print(" ", s.run_id)
        if len(specs) > 12:
            print(f"  ... ({len(specs) - 12} more)")
        print(grid.summarize_plan(specs, grid.load_timing(a.runs)))
    elif a.cmd == "run":
        from .train import pick_device

        specs = _plan_from(a)
        print(grid.summarize_plan(specs, grid.load_timing(a.runs)), flush=True)
        grid.execute(specs, a.runs, a.data, pick_device(a.device))
    elif a.cmd == "analyze":
        from .analysis import full_report

        print(full_report(a.runs, a.out, a.z))


if __name__ == "__main__":
    main()
