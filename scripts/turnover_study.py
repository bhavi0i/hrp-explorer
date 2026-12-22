"""Does HRP keep its drawdown advantage once trading costs and a turnover penalty are in?

Multi-asset universe (2007+), 252-day lookback, monthly rebalance, as in the main study. Steps:

1. Choose the penalty strength on 2008-2016 only (in-sample), for an L1 penalty (no-trade band) and
   an L2 penalty (partial rebalancing). Rule, fixed in advance: the weakest penalty that brings HRP's
   turnover down to inverse variance's. (Picking the strength that maximizes in-sample Sharpe instead
   drifts to "never rebalance", which is a bet on drift, not a turnover control; the table keeps it.)
2. Hold that choice fixed and compare HRP, penalized HRP, equal weight, inverse variance (with and
   without the same penalty) and 60/40 at 0, 10, 25 and 50 bp, over the full sample and over the
   out-of-sample years 2017-2026.
3. Test the drawdown gap with a paired stationary block bootstrap (mean block 63 days): max drawdown
   and 95% conditional drawdown at risk (the average of the worst 5% of drawdown days).

Writes results/tables/5x_*.csv, results/figures/50_turnover_penalty.png and
results/turnover_summary.json. Run from the project root:
    python scripts/turnover_study.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hrp import backtest as bt, data, portfolio as pf  # noqa: E402
from hrp.universe import CASH, UNIVERSES  # noqa: E402

TABLES, FIGURES = ROOT / "results" / "tables", ROOT / "results" / "figures"
UNIV = "Multi-asset (2007+)"
IS_END, OOS_START = "2016-12-31", "2017-01-01"
SELECT_COST = 25
COSTS = [0, 10, 25, 50]
L1_GRID = [0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16]
L2_GRID = [1, 3, 9, 19, 49]
TARGET_VOL = 0.10
B, BLOCK, SEED = 2000, 63, 7
DAYS = 252


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cdar(r: pd.Series | np.ndarray, q: float = 0.95) -> float:
    """Conditional drawdown at risk: mean of the worst (1-q) share of daily drawdowns."""
    w = np.cumprod(1 + np.asarray(r), axis=-1)
    dd = w / np.maximum.accumulate(w, axis=-1) - 1
    k = max(1, int(round((1 - q) * dd.shape[-1])))
    return np.sort(dd, axis=-1)[..., :k].mean(axis=-1)


def max_dd(r) -> np.ndarray:
    w = np.cumprod(1 + np.asarray(r), axis=-1)
    return (w / np.maximum.accumulate(w, axis=-1) - 1).min(axis=-1)


def summarize(res: bt.BacktestResult, cash: pd.Series, start=None, end=None) -> dict:
    r = res.returns.loc[start:end]
    sub = bt.BacktestResult(res.name, r, res.weights.loc[start:end], res.turnover.loc[start:end])
    m = bt.metrics(sub)
    ex = r - cash.reindex(r.index).fillna(0.0)
    return {"CAGR": m["CAGR"], "Volatility": m["Volatility"],
            "Excess Sharpe": ex.mean() / ex.std() * np.sqrt(DAYS),
            "Max drawdown": m["Max drawdown"], "CDaR 95%": float(cdar(r.values)),
            "Turnover / yr": m.get("Turnover / yr", 0.0),
            "Cost drag / yr": m.get("Turnover / yr", 0.0) * res.cost_bps / 1e4}


def run(R, name, alloc, cost, kind=None, s=0.0, target_vol=None):
    res = bt.run(R[UNIVERSES[UNIV]], alloc, name, lookback=252, freq="M", cost_bps=cost,
                 penalty=kind, penalty_strength=s, target_vol=target_vol, cash=R[CASH])
    res.cost_bps = cost
    return res


def stationary_indices(n, b, block, rng):
    idx = np.empty((b, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, b)
    new = rng.random((b, n)) < 1.0 / block
    starts = rng.integers(0, n, (b, n))
    for t in range(1, n):
        idx[:, t] = np.where(new[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def make_figure(sweep: pd.DataFrame, vm: pd.DataFrame):
    """Sharpe and drawdown against cost, and drawdown unlevered vs at matched risk."""
    plt.rcParams.update({"font.size": 9})
    log("4. figure")
    full = sweep[sweep.period == "Full 2008-2026"]
    names = ["HRP", "HRP + L1 band", "Equal weight", "Inverse variance", "60/40"]
    colors = {"HRP": "#0f766e", "HRP + L1 band": "#14b8a6", "Equal weight": "#c2410c",
              "Inverse variance": "#6d28d9", "60/40": "#64748b"}
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.85))
    for n in names:
        d = full[full.strategy == n]
        axes[0].plot(d.cost_bps, d["Excess Sharpe"], "o-", color=colors[n], label=n, lw=2)
        axes[1].plot(d.cost_bps, d["Max drawdown"] * 100, "o-", color=colors[n], lw=2)
    axes[0].set(title="Excess Sharpe", xlabel="Trading cost (bp)")
    axes[1].set(title="Max drawdown (%)", xlabel="Trading cost (bp)")
    four = ["HRP", "HRP + L1 band", "Equal weight", "Inverse variance"]
    x = np.arange(len(four))
    unlev = [full[(full.cost_bps == 10) & (full.strategy == n)]["Max drawdown"].iloc[0] * 100 for n in four]
    vmf = vm[(vm.cost_bps == 10) & (vm.period == "Full 2008-2026")]
    matched = [vmf[vmf.strategy == n]["Max drawdown"].iloc[0] * 100 for n in four]
    axes[2].bar(x - 0.2, unlev, 0.38, color=[colors[n] for n in four], label="Unlevered")
    axes[2].bar(x + 0.2, matched, 0.38, color=[colors[n] for n in four], alpha=0.45, hatch="//",
                edgecolor="white", label="Scaled to 10% vol")
    for xi, (u, m) in enumerate(zip(unlev, matched)):
        axes[2].text(xi - 0.2, u - 1, f"{u:.0f}", ha="center", va="top", fontsize=8)
        axes[2].text(xi + 0.2, m - 1, f"{m:.0f}", ha="center", va="top", fontsize=8)
    axes[2].set_xticks(x, ["HRP", "HRP +\nL1 band", "Equal\nweight", "Inverse\nvariance"], fontsize=8)
    axes[2].set(title="Max drawdown at 10 bp (%)\nsolid: unlevered · hatched: 10% vol", ylim=(-42, 0))
    h, lab = axes[0].get_legend_handles_labels()
    axes[1].legend(h, lab, frameon=False, fontsize=8, loc="center right")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "50_turnover_penalty.png", dpi=160)



def main():
    _, R, _ = data.load()
    cash = R[CASH]
    out = {}

    # 1. In-sample choice of penalty strength ------------------------------------------------
    log("1. choosing penalty strength on 2008-2016")
    rows = [{"kind": "none", "strength": 0.0,
             **summarize(run(R, "HRP", pf.hrp_weights, SELECT_COST), cash, None, IS_END)}]
    for kind, grid in [("l1", L1_GRID), ("l2", L2_GRID)]:
        for s in grid:
            res = run(R, "HRP", pf.hrp_weights, SELECT_COST, kind, s)
            rows.append({"kind": kind, "strength": s, **summarize(res, cash, None, IS_END)})
    res = run(R, "HRP", pf.hrp_weights, SELECT_COST, "l1", 10.0)   # never trades after the first month
    rows.append({"kind": "never rebalance", "strength": np.inf, **summarize(res, cash, None, IS_END)})
    sel = pd.DataFrame(rows)
    sel.round(4).to_csv(TABLES / "50_penalty_selection_in_sample.csv", index=False)
    ivp_is = summarize(run(R, "IVP", pf.ALLOCATORS["Inverse variance"], SELECT_COST), cash, None, IS_END)
    budget = ivp_is["Turnover / yr"]
    best = {k: float(sel[(sel.kind == k) & (sel["Turnover / yr"] <= budget)].strength.min())
            for k in ["l1", "l2"]}
    sharpe_max = {k: float(sel[sel.kind == k].sort_values("Excess Sharpe").iloc[-1].strength)
                  for k in ["l1", "l2"]}
    log(f"   turnover budget {budget:.3f}; chosen {best}; Sharpe-max would pick {sharpe_max}")
    out["turnover_budget"] = budget
    out["sharpe_max_choice"] = sharpe_max
    out["selection"] = sel.round(4).to_dict(orient="records")
    out["chosen"] = best

    # 2. Cost sweep with the penalty held fixed ----------------------------------------------
    log("2. cost sweep")
    specs = [("HRP", pf.hrp_weights, None, 0.0),
             ("HRP + L1 band", pf.hrp_weights, "l1", best["l1"]),
             ("HRP + L2 partial", pf.hrp_weights, "l2", best["l2"]),
             ("Equal weight", pf.ALLOCATORS["Equal weight"], None, 0.0),
             ("Inverse variance", pf.ALLOCATORS["Inverse variance"], None, 0.0),
             ("Inverse variance + L1 band", pf.ALLOCATORS["Inverse variance"], "l1", best["l1"]),
             ("HRP, never rebalanced", pf.hrp_weights, "l1", 10.0)]
    sixty = bt.static_mix(R, {"SPY": 0.6, "IEF": 0.4}, "60/40")
    sixty.cost_bps = 0
    rows, kept = [], {}
    for cost in COSTS:
        results = [run(R, n, f, cost, k, s) for n, f, k, s in specs]
        results = bt.align(results + [sixty])
        for r in results:
            r.cost_bps = 0 if r.name == "60/40" else cost
            for period, (a, b) in {"Full 2008-2026": (None, None),
                                   "Out of sample 2017-2026": (OOS_START, None)}.items():
                rows.append({"cost_bps": cost, "period": period, "strategy": r.name,
                             **summarize(r, cash, a, b)})
        kept[cost] = results
        log(f"   {cost} bp done")
    sweep = pd.DataFrame(rows)

    # 2b. Same comparison at matched risk: every strategy scaled ex ante to 10% volatility
    log("2b. vol-matched comparison")
    vm_rows, vm_kept = [], {}
    for cost in [10, 50]:
        results = bt.align([run(R, n, f, cost, k, s, TARGET_VOL) for n, f, k, s in specs[:5]])
        for r in results:
            r.cost_bps = cost
            for period, (a, b) in {"Full 2008-2026": (None, None),
                                   "Out of sample 2017-2026": (OOS_START, None)}.items():
                vm_rows.append({"cost_bps": cost, "period": period, "strategy": r.name,
                                "avg_leverage": float(r.leverage.mean()), **summarize(r, cash, a, b)})
        vm_kept[cost] = results
    vm = pd.DataFrame(vm_rows)
    vm.round(4).to_csv(TABLES / "53_turnover_vol_matched.csv", index=False)
    out["vol_matched"] = vm.round(4).to_dict(orient="records")
    sweep.round(4).to_csv(TABLES / "51_turnover_cost_sweep.csv", index=False)
    out["sweep"] = sweep.round(4).to_dict(orient="records")

    # 3. Paired block bootstrap of the drawdown gap ------------------------------------------
    log("3. drawdown bootstrap")
    rng = np.random.default_rng(SEED)
    rows = []
    for (cost, scale), runs in [((10, "unlevered"), kept[10]), ((50, "unlevered"), kept[50]),
                                ((10, "10% vol"), vm_kept[10]), ((50, "10% vol"), vm_kept[50])]:
        rets = pd.concat({r.name: r.returns for r in runs}, axis=1).dropna()
        bench = ["Equal weight", "Inverse variance"] + (["60/40"] if "60/40" in rets else [])
        for period, sub in {"Full 2008-2026": rets, "Out of sample 2017-2026": rets.loc[OOS_START:]}.items():
            idx = stationary_indices(len(sub), B, BLOCK, rng)
            for a in ["HRP", "HRP + L1 band"]:
                for b in bench:
                    x, y = sub[a].values, sub[b].values
                    for stat_name, f in [("Max drawdown", max_dd), ("CDaR 95%", cdar)]:
                        obs = float(f(x) - f(y))            # > 0: a has the smaller drawdown
                        boot = f(x[idx]) - f(y[idx])
                        lo, hi = np.percentile(boot, [2.5, 97.5])
                        rows.append({"cost_bps": cost, "risk": scale, "period": period, "strategy": a, "benchmark": b,
                                     "statistic": stat_name, "strategy_value": float(f(x)),
                                     "benchmark_value": float(f(y)), "gap": obs, "ci_low": lo,
                                     "ci_high": hi, "share_strategy_better": float((boot > 0).mean())})
    boot = pd.DataFrame(rows)
    boot.round(4).to_csv(TABLES / "52_drawdown_bootstrap.csv", index=False)
    out["bootstrap"] = boot.round(4).to_dict(orient="records")

    # 4. Figure
    make_figure(sweep, vm)

    (ROOT / "results" / "turnover_summary.json").write_text(json.dumps(out, indent=1, default=str))
    log("done")
    pd.set_option("display.width", 200)
    print(sel.round(3).to_string())
    print(sweep[sweep.cost_bps.isin([10, 50])].round(3).to_string())
    print(vm.round(3).to_string())
    print(boot.round(3).to_string())


if __name__ == "__main__":
    if "--figure-only" in sys.argv:
        make_figure(pd.read_csv(TABLES / "51_turnover_cost_sweep.csv"),
                    pd.read_csv(TABLES / "53_turnover_vol_matched.csv"))
    else:
        main()
