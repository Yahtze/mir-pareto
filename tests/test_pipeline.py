import json

import numpy as np
import pandas as pd
import pytest
import torch

from mir_pareto import analysis, grid
from mir_pareto.config import MASK_ID, SIZES, RunSpec, flops_per_token, param_counts
from mir_pareto.data import epoch_order, prepare, take_batch
from mir_pareto.model import GPT, count_params
from mir_pareto.train import lr_scale, mask_batch, run

M = 1_000_000


def test_paper_ladder_param_counts():
    # Table 3 of the paper: k=0.5 -> 71,965,952 ; k=0.75 -> 140,983,680
    assert param_counts(SIZES["a72"])["total"] == 71_965_952
    assert param_counts(SIZES["a140"])["total"] == 140_983_680


@pytest.mark.parametrize("name", ["s5", "s15"])
def test_config_count_matches_model(name):
    m = GPT(SIZES[name], 64)
    assert count_params(m)["total"] == param_counts(SIZES[name])["total"]


def test_init_is_paired_across_arms():
    torch.manual_seed(3)
    a = GPT(SIZES["s5"], 64)
    torch.manual_seed(3)
    b = GPT(SIZES["s5"], 64)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True))


def test_causal_and_local_masks():
    m = GPT(SIZES["s5"], 64).eval()
    x = torch.randint(0, 1000, (1, 64))
    base = m(x)
    x2 = x.clone()
    x2[0, 40] = (x2[0, 40] + 1) % 1000
    out = m(x2)
    assert torch.allclose(base[0, :40], out[0, :40], atol=1e-5)  # earlier positions unaffected
    assert not torch.allclose(base[0, 40:], out[0, 40:], atol=1e-5)
    assert m.windows[-1] is None and m.windows[0] == 32  # SSSL, last layer global


def test_mask_batch_semantics():
    gen = torch.Generator().manual_seed(0)
    x = torch.randint(0, 1000, (256, 512))
    xm = mask_batch(x, gen, 0.0, 0.5)
    hit = xm == MASK_ID
    assert (xm[~hit] == x[~hit]).all()
    per_row = hit.float().mean(1)
    assert 0.2 < per_row.mean() < 0.3  # E[r] = 0.25
    assert per_row.min() < 0.1 and per_row.max() > 0.4  # ratio varies per sequence
    assert (mask_batch(x, gen, 0.0, 0.0) == x).all()


def test_lr_schedule():
    t = 1000
    assert lr_scale(0, t, 0.01, 0.1) == pytest.approx(0.1)
    assert lr_scale(500, t, 0.01, 0.1) == 1.0
    assert lr_scale(t - 1, t, 0.01, 0.1) == pytest.approx(0.01)
    assert lr_scale(950, t, 0.01, 0.1) == pytest.approx(0.5)


def test_data_order_paired_and_shifted():
    assert (epoch_order(100, 1, 3) == epoch_order(100, 1, 3)).all()
    assert not (epoch_order(100, 1, 3) == epoch_order(100, 2, 3)).all()
    toks = np.arange(1000, dtype=np.uint16)
    b = take_batch(toks, np.array([0, 2]), 10)
    assert b.shape == (2, 11) and (b[1] == np.arange(20, 31)).all()


def test_compute_matching_in_flops():
    kw = dict(size="s5", unique_tokens=5 * M, compute_level=8, seed=0, weight_decay=0.8, lr=6e-3, stage="final")
    base, mir, dc = (RunSpec(arm=a, **kw) for a in ("baseline", "mir", "dropout_copy"))
    assert base.epochs == 2 * mir.epochs == 2 * dc.epochs
    assert grid.run_flops(base) == pytest.approx(grid.run_flops(mir)) == pytest.approx(grid.run_flops(dc))
    assert flops_per_token(SIZES["s5"], 512) > 6 * param_counts(SIZES["s5"])["non_embedding"]


def test_plan_sizes(tmp_path):
    assert len(grid.plan("tune", tmp_path)) == 27 * 3 * 3
    assert len(grid.plan("pilot", tmp_path)) == 15
    assert len(grid.plan("anchor", tmp_path)) == 9
    assert {s.seq_len for s in grid.plan("anchor", tmp_path)} == {2048}
    assert len({s.run_id for s in grid.plan("tune", tmp_path)}) == 243
    with pytest.raises(LookupError):
        grid.plan("final", tmp_path)


def _fake(arm, seed, val, size="s15", u=10 * M, e=16, stage="final"):
    return {
        "stage": stage,
        "size": size,
        "U": u,
        "E": e,
        "arm": arm,
        "seed": seed,
        "wd": 0.8,
        "lr": 1e-3,
        "lam": 0.4,
        "val": val,
        "train": val - 0.5,
        "gap": 0.5,
        "flops": 1.0,
        "train_s": 1.0,
        "wall_s": 1.0,
        "params": 1,
    }


def test_margin_verdicts():
    rng = np.random.default_rng(0)
    rows = []
    for seed in range(5):
        shared = rng.normal(0, 0.01)  # seed-level noise common to all arms (paired)
        rows += [
            _fake("baseline", seed, 3.50 + shared + rng.normal(0, 1e-4)),
            _fake("dropout_copy", seed, 3.49 + shared + rng.normal(0, 1e-4)),
            _fake("mir", seed, 3.48 + shared + rng.normal(0, 1e-4)),
            _fake("baseline", seed, 3.50 + shared, e=8),
            _fake("dropout_copy", seed, 3.50 + shared, e=8),
            _fake("mir", seed, 3.50 + shared + rng.normal(0, 1e-2), e=8),
        ]
    m = analysis.margins(pd.DataFrame(rows)).set_index("E")
    assert m.loc[16, "verdict"] == "win" and m.loc[16, "stronger_control"] == "dropout_copy"
    assert m.loc[16, "margin"] == pytest.approx(0.01, abs=1e-3)
    assert m.loc[8, "verdict"] == "tie"
    assert analysis.seeds_needed(0.002, 0.001) == 16


def test_smoke_end_to_end(tmp_path, monkeypatch):
    prepare(tmp_path / "data", "t", train_tokens=40_000, val_tokens=8_000, source="synthetic")
    results = {}
    for arm in ("baseline", "dropout_copy", "mir"):
        spec = RunSpec(
            stage="smoke",
            size="s5",
            unique_tokens=40_000,
            compute_level=1,
            arm=arm,
            seed=0,
            weight_decay=0.8,
            lr=3e-3,
            seq_len=64,
            batch_seqs=4,
            micro_batch_seqs=2,
            val_tokens=8_000,
            train_eval_tokens=8_000,
            n_evals=2,
            max_steps=12,
            data_tag="t",
        )
        results[arm] = run(spec, tmp_path / "runs", tmp_path / "data", "cpu")
    for r in results.values():
        assert r["steps"] == 12 and np.isfinite(r["val_loss"]) and len(r["curve"]) == 2
    assert results["mir"]["val_loss"] != results["baseline"]["val_loss"]
    # cached re-run returns the stored result without retraining
    again = run(RunSpec(**{**results["mir"]["spec"], "extra": {}}), tmp_path / "runs", tmp_path / "data", "cpu")
    assert again["val_loss"] == results["mir"]["val_loss"]
    assert len(grid.load_results(tmp_path / "runs")) == 3
    json.dumps(results["mir"])


def test_local_guard(tmp_path):
    spec = RunSpec(
        stage="smoke",
        size="s5",
        unique_tokens=5 * M,
        compute_level=8,
        arm="baseline",
        seed=0,
        weight_decay=0.8,
        lr=6e-3,
    )
    with pytest.raises(RuntimeError, match="refusing"):
        run(spec, tmp_path, tmp_path, "cpu")
