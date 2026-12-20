"""Are the Sharpe-ratio differences in the report statistically meaningful?

Reruns the headline walk-forward backtests (same settings as scripts/run_all.py and the dashboard's
200-stock view) and, for each universe:

* reports the Sharpe ratio both as in the report (return / volatility) and in excess of cash (SHY);
* bootstraps the difference in excess Sharpe between HRP and each benchmark with a stationary block
  bootstrap (Politis and Romano, 1994; mean block length 21 trading days, 2,000 resamples) and reports a
  95% confidence interval and a two-sided p-value.

Writes results/tables/40_sharpe_significance.csv. Run from the project root:
    .venv/bin/python paper/significance.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hrp import backtest as bt, data, portfolio as pf  # noqa: E402
from hrp.universe import CASH, UNIVERSES  # noqa: E402

DAYS = 252
B, BLOCK, SEED = 2000, 21, 439


def stationary_indices(n, b, block, rng):
    """Index matrix (b, n) for the stationary bootstrap with geometric block lengths."""
    idx = np.empty((b, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, b)
    new_block = rng.random((b, n)) < 1.0 / block
    starts = rng.integers(0, n, (b, n))
    for t in range(1, n):
        idx[:, t] = np.where(new_block[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def sharpe(x):
    """Annualized mean / volatility along the last axis."""
    return x.mean(axis=-1) / x.std(axis=-1, ddof=1) * np.sqrt(DAYS)


def compare(name, results, cash, rng, pairs):
    rets = pd.concat({r.name: r.returns for r in results}, axis=1).dropna()
    excess = rets.sub(cash.reindex(rets.index).fillna(0.0), axis=0)
    idx = stationary_indices(len(rets), B, BLOCK, rng)
    rows = []
    for a, b in pairs:
        d_obs = sharpe(excess[a].values) - sharpe(excess[b].values)
        boot = sharpe(excess[a].values[idx]) - sharpe(excess[b].values[idx])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        # Two-sided p-value from the bootstrap distribution centred on zero.
        p = np.mean(np.abs(boot - boot.mean()) >= abs(d_obs))
        rows.append({
            "universe": name, "strategy": a, "benchmark": b,
            "start": rets.index[0].date(), "end": rets.index[-1].date(),
            "sharpe": sharpe(rets[a].values), "sharpe_benchmark": sharpe(rets[b].values),
            "excess_sharpe": sharpe(excess[a].values), "excess_sharpe_benchmark": sharpe(excess[b].values),
            "diff_excess_sharpe": d_obs, "ci_low": lo, "ci_high": hi, "p_value": p,
        })
    return rows


def main():
    rng = np.random.default_rng(SEED)
    _, R, _ = data.load()
    cash = R[CASH]
    rows = []
    for uname in ["Equities only", "Multi-asset (2007+)"]:
        univ = UNIVERSES[uname]
        res = [bt.run(R[univ], pf.ALLOCATORS[n], n, lookback=252, freq="M", cost_bps=10)
               for n in ["HRP", "Equal weight", "Inverse variance", "Min variance"]]
        res.append(bt.static_mix(R, {"SPY": 0.6, "IEF": 0.4}, "60/40"))
        pairs = [("HRP", "Equal weight"), ("HRP", "Inverse variance"), ("HRP", "Min variance")]
        if uname.startswith("Multi"):
            pairs.append(("HRP", "60/40"))
        rows += compare(uname, bt.align(res), cash, rng, pairs)
        print("done", uname, flush=True)

    prices = pd.read_csv(ROOT / "data" / "stock_closing_prices.csv.gz", index_col="date", parse_dates=True)
    rets = prices.pct_change(fill_method=None).iloc[1:]
    start, end = str(rets.index[0].date()), str(rets.index[-1].date())
    res = [bt.run(rets, pf.ALLOCATORS[n], n, start=start, end=end, lookback=126, freq="Q", cost_bps=10)
           for n in ["HRP", "Equal weight", "Inverse variance"]]
    rows += compare("200 stocks", bt.align(res), cash, rng,
                    [("HRP", "Equal weight"), ("HRP", "Inverse variance")])

    out = pd.DataFrame(rows)
    path = ROOT / "results" / "tables" / "40_sharpe_significance.csv"
    out.round(4).to_csv(path, index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
