"""Margins, verdicts, noise floor, compute accounting, weight-decay rule, anchor check, maps.

margin = val_loss(stronger control) - val_loss(MIR), paired by seed within a cell at matched
compute. Positive means MIR is on the frontier. A cell is a MIR win only when the paired margin
exceeds `z` standard errors against the stronger control (z = 2 by default).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .config import SIZES, param_counts
from .grid import load_results

CONTROLS = ("baseline", "dropout_copy")


def to_frame(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append(
            {
                "stage": r["stage"],
                "size": r["size"],
                "U": r["unique_tokens"],
                "E": r["compute_level"],
                "arm": r["arm"],
                "seed": r["seed"],
                "wd": r["weight_decay"],
                "lr": r["lr"],
                "lam": r["lam"],
                "val": r["val_loss"],
                "train": r["train_eval_loss"],
                "gap": r["gap"],
                "flops": r["flops"],
                "train_s": r["train_seconds"],
                "wall_s": r["wall_seconds"],
                "params": r["params"]["non_embedding"],
            }
        )
    return pd.DataFrame(rows)


def _paired(a: pd.Series, b: pd.Series) -> tuple[float, float, int, float]:
    """Mean, standard error, n, sd of (a - b) over shared seeds."""
    d = (a - b).dropna()
    n = len(d)
    if n < 2:
        return (float(d.mean()) if n else math.nan, math.nan, n, math.nan)
    sd = float(d.std(ddof=1))
    return float(d.mean()), sd / math.sqrt(n), n, sd


def margins(df: pd.DataFrame, stage: str = "final", z: float = 2.0, lam: float = 0.4) -> pd.DataFrame:
    """One row per cell: paired margins against each control and against the stronger one."""
    d = df[(df.stage == stage) & ((df.arm != "mir") | (df.lam == lam))]
    out = []
    for (size, u, e), g in d.groupby(["size", "U", "E"]):
        piv = g.pivot_table(index="seed", columns="arm", values="val")
        if not set(("mir", *CONTROLS)) <= set(piv.columns):
            continue
        means = piv[list(CONTROLS)].dropna().mean()
        stronger = means.idxmin()
        m, se, n, sd = _paired(piv[stronger], piv["mir"])
        mb, seb, _, _ = _paired(piv["baseline"], piv["mir"])
        md, sed, _, _ = _paired(piv["dropout_copy"], piv["mir"])
        if n < 2 or not math.isfinite(se):
            verdict = "n<2"
        elif m > z * se:
            verdict = "win"
        elif m < -z * se:
            verdict = "loss"
        else:
            verdict = "tie"
        out.append(
            {
                "size": size,
                "U": u,
                "E": e,
                "n": n,
                "stronger_control": stronger,
                "margin": m,
                "se": se,
                "t": m / se if se else math.nan,
                "detect_limit": z * se,
                "margin_vs_baseline": mb,
                "se_vs_baseline": seb,
                "margin_vs_dropout": md,
                "se_vs_dropout": sed,
                "verdict": verdict,
                "val_mir": piv["mir"].mean(),
                "val_baseline": piv["baseline"].mean(),
                "val_dropout": piv["dropout_copy"].mean(),
            }
        )
    return pd.DataFrame(out).sort_values(["U", "size", "E"]).reset_index(drop=True) if out else pd.DataFrame()


def noise_floor(df: pd.DataFrame, z: float = 2.0, target_n: int = 3) -> pd.DataFrame:
    """From the pilot: paired-difference sd per control, and the smallest margin n seeds resolve."""
    d = df[df.stage == "pilot"]
    rows = []
    for (size, u, e), g in d.groupby(["size", "U", "E"]):
        piv = g.pivot_table(index="seed", columns="arm", values="val")
        for ctrl in CONTROLS:
            if ctrl not in piv or "mir" not in piv:
                continue
            m, se, n, sd = _paired(piv[ctrl], piv["mir"])
            rows.append(
                {
                    "size": size,
                    "U": u,
                    "E": e,
                    "control": ctrl,
                    "n": n,
                    "mean_margin": m,
                    "paired_sd": sd,
                    "se": se,
                    f"detect_limit_n{target_n}": z * sd / math.sqrt(target_n),
                    "seed_sd_of_loss": float(piv[ctrl].std(ddof=1)) if n > 1 else math.nan,
                }
            )
    return pd.DataFrame(rows)


def seeds_needed(paired_sd: float, effect: float, z: float = 2.0) -> int:
    """Seeds for `effect` to sit z standard errors from zero."""
    return math.ceil((z * paired_sd / effect) ** 2) if effect > 0 else 10**9


def compute_accounting(df: pd.DataFrame, stage: str = "final") -> pd.DataFrame:
    """Estimated FLOPs and measured train time by arm, relative to the baseline in the same cell."""
    d = df[df.stage == stage].groupby(["size", "U", "E", "arm"], as_index=False)[["flops", "train_s"]].mean()
    base = d[d.arm == "baseline"].set_index(["size", "U", "E"])
    d = d.join(base[["flops", "train_s"]].rename(columns={"flops": "f0", "train_s": "t0"}), on=["size", "U", "E"])
    d["flops_ratio"], d["time_ratio"] = d.flops / d.f0, d.train_s / d.t0
    return d.drop(columns=["f0", "t0"])


def overfit_table(df: pd.DataFrame, stage: str = "final") -> pd.DataFrame:
    d = df[df.stage == stage]
    return d.groupby(["size", "U", "E", "arm"], as_index=False)[["train", "val", "gap"]].mean()


def optimal_wd(df: pd.DataFrame) -> pd.DataFrame:
    """Per (cell, arm): grid argmin and a log-quadratic interpolated optimum from the tune stage."""
    d = df[df.stage == "tune"]
    rows = []
    for (size, u, e, arm), g in d.groupby(["size", "U", "E", "arm"]):
        g = g.sort_values("wd")
        x, y = np.log(g.wd.values), g.val.values
        grid_best = float(g.wd.values[y.argmin()])
        interp = grid_best
        if len(g) >= 3:
            a, b, _ = np.polyfit(x, y, 2)
            if a > 0:
                interp = float(np.exp(np.clip(-b / (2 * a), x.min(), x.max())))
        rows.append(
            {
                "size": size,
                "U": u,
                "E": e,
                "arm": arm,
                "lr": float(g.lr.iloc[0]),
                "wd_grid_best": grid_best,
                "wd_interp": interp,
                "at_edge": grid_best in (g.wd.min(), g.wd.max()),
            }
        )
    return pd.DataFrame(rows)


def fit_wd_rule(opt: pd.DataFrame, arm: str = "baseline", holdout_size: str | None = None) -> dict:
    """log wd* = a + b log N + c log U + d log E; also reports the lr*wd product spread.

    With `holdout_size`, fit on the other sizes and predict that one; the rule passes when the
    prediction is within the grid spacing of the held-out optimum.
    """
    d = opt[opt.arm == arm].copy()
    d["N"] = d["size"].map(lambda s: param_counts(SIZES[s])["non_embedding"])
    train = d[d["size"] != holdout_size] if holdout_size else d
    if len(train) < 4:
        return {"error": "need >=4 cells to fit"}
    X = np.column_stack([np.ones(len(train)), np.log(train.N), np.log(train.U), np.log(train.E)])
    coef, *_ = np.linalg.lstsq(X, np.log(train.wd_interp.values), rcond=None)
    out = {
        "coef_const_logN_logU_logE": coef.tolist(),
        "lr_wd_product_cv": float((d.lr * d.wd_interp).std() / (d.lr * d.wd_interp).mean()),
    }
    if holdout_size:
        h = d[d["size"] == holdout_size]
        Xh = np.column_stack([np.ones(len(h)), np.log(h.N), np.log(h.U), np.log(h.E)])
        pred = np.exp(Xh @ coef)
        out["holdout"] = pd.DataFrame(
            {"U": h.U.values, "E": h.E.values, "predicted_wd": pred, "grid_optimum": h.wd_interp.values}
        ).to_dict("records")
        out["max_log_ratio"] = float(np.max(np.abs(np.log(pred / h.wd_interp.values))))
    return out


def anchor_check(marg: pd.DataFrame, anchor: pd.DataFrame, z: float = 2.0) -> dict:
    """Does the 72M anchor margin fall within z SE of the small-grid trend (margin vs log N)?"""
    if marg.empty or anchor.empty:
        return {"error": "need final-stage margins and anchor-stage margins"}
    m = marg.copy()
    m["logN"] = m["size"].map(lambda s: math.log(param_counts(SIZES[s])["non_embedding"]))
    g = m.groupby("logN").margin.mean().reset_index()
    if len(g) < 2:
        return {"error": "need >=2 model sizes in the small grid"}
    slope, icpt = np.polyfit(g.logN, g.margin, 1)
    a = anchor.iloc[0]
    pred = icpt + slope * math.log(param_counts(SIZES[a["size"]])["non_embedding"])
    # SE of the trend prediction is not estimated from 3 points; the check uses the anchor SE only.
    ok = abs(a.margin - pred) <= z * a.se if math.isfinite(a.se) else None
    return {
        "predicted_margin": pred,
        "anchor_margin": float(a.margin),
        "anchor_se": float(a.se),
        "within_z_se": ok,
        "slope_per_log_param": float(slope),
    }


def fmt_markdown(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    if df.empty:
        return "No Data Yet"
    return df.to_markdown(index=False, floatfmt=floatfmt)


def plot_margin_maps(marg: pd.DataFrame, out_dir: str | Path) -> list[Path]:
    """One heatmap per unique-data budget: model size by compute level, colored by margin."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = []
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    lim = max(float(marg.margin.abs().max()), 1e-4)
    for u_raw, g in marg.groupby("U"):
        u = float(u_raw)  # ty: ignore[invalid-argument-type]
        sizes = sorted(g["size"].unique(), key=lambda s: param_counts(SIZES[s])["non_embedding"])
        levels = sorted(g["E"].unique())
        grid = np.full((len(sizes), len(levels)), np.nan)
        lab = [[""] * len(levels) for _ in sizes]
        for _, r in g.iterrows():
            i, j = sizes.index(r["size"]), levels.index(r["E"])
            grid[i, j] = r.margin
            lab[i][j] = f"{r.margin:+.4f}\n±{r.se:.4f}\n{r.verdict}"
        fig, ax = plt.subplots(figsize=(1.6 * len(levels) + 2, 1.2 * len(sizes) + 1.5))
        im = ax.imshow(grid, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(len(levels)), [str(x) for x in levels])
        ax.set_yticks(range(len(sizes)), sizes)
        for i in range(len(sizes)):
            for j in range(len(levels)):
                ax.text(j, i, lab[i][j], ha="center", va="center", fontsize=8)
        ax.set_xlabel("Compute Level E (MIR Epochs)")
        ax.set_ylabel("Model Size")
        ax.set_title(f"MIR Margin vs Stronger Control, U = {u / 1e6:g}M Tokens")
        fig.colorbar(im, ax=ax, label="Validation Loss Margin")
        fig.tight_layout()
        p = Path(out_dir) / f"margin_map_u{u / 1e6:g}M.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        out.append(p)
    return out


def full_report(runs_dir: str | Path, out_dir: str | Path, z: float = 2.0) -> str:
    df = to_frame(load_results(runs_dir))
    if df.empty:
        return "No Data Yet"
    parts = []
    nf = noise_floor(df, z)
    if not nf.empty:
        parts += ["## Noise Floor (Pilot)", fmt_markdown(nf)]
    mg = margins(df, "final", z)
    if not mg.empty:
        parts += [
            "## Margin Map",
            fmt_markdown(mg),
            "## Compute Accounting",
            fmt_markdown(compute_accounting(df)),
            "## Train-Minus-Validation Gap",
            fmt_markdown(overfit_table(df)),
        ]
        plot_margin_maps(mg, out_dir)
    ow = optimal_wd(df)
    if not ow.empty:
        parts += ["## Optimal Weight Decay", fmt_markdown(ow)]
    am = margins(df, "anchor", z)
    if not am.empty:
        parts += ["## Anchor Margins", fmt_markdown(am)]
        if not mg.empty:
            parts += [f"anchor check: {anchor_check(mg, am, z)}"]
    lc = df[df.stage == "lamcheck"]
    if not lc.empty:
        parts += [
            "## Lambda Check",
            fmt_markdown(lc.groupby(["size", "U", "E", "lam"], as_index=False).val.agg(["mean", "std", "count"])),
        ]
    text = "\n\n".join(parts) if parts else "No Data Yet"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "report.md").write_text(text)
    return text
