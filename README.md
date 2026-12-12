# MIR Pareto

Compute-matched frontier for masked-input regularization (MIR) in multi-epoch pretraining.
Arms at matched compute: `baseline` (2E epochs), `dropout_copy` (E epochs, two passes), `mir` (E epochs, two passes).

## Setup

```bash
uv sync
uv run pytest -q
```

## Stages

Each stage is `mirp plan <stage>` (dry run, counts and FLOPs) then `mirp run <stage>`. Runs are resumable (finished runs are skipped) and `--shard i/n` splits a stage across workers.

```bash
uv run mirp prepare --train-tokens 20M --val-tokens 2M      # FineWeb-Edu slice, GPT-2 tokens
uv run mirp run time                                        # sec/step per size and arm
uv run mirp run lr                                          # LR sweep at the pilot cell
uv run mirp run pilot                                       # 5 seeds x 3 arms, noise floor
uv run mirp run tune --budgets 10M                          # weight decay, 3 values per arm
uv run mirp run final --budgets 10M                         # chosen wd, 3 seeds
uv run mirp run lamcheck                                    # lambda check at the pilot cell
uv run mirp run anchor --sizes a72                          # paper-scale anchor (CUDA)
uv run mirp analyze                                         # reports/report.md + margin maps
```

Non-CUDA devices refuse runs above 3M train tokens unless `MIR_ALLOW_LOCAL=1`.

## Layout

- `src/mir_pareto/config.py` sizes, `RunSpec`, FLOPs accounting
- `src/mir_pareto/model.py` Llama-style GPT, QK-norm, SSSL local/global attention
- `src/mir_pareto/data.py` tokenization, nested budgets, paired epoch order
- `src/mir_pareto/train.py` single-run trainer for the three arms
- `src/mir_pareto/grid.py` stage planner and sweep runner
- `src/mir_pareto/analysis.py` paired margins, noise floor, weight-decay rule, anchor check, maps
