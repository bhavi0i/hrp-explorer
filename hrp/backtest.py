"""Walk-forward backtest and performance metrics (pipeline step 06).

No look-ahead: at each rebalance date t the allocator sees only returns in the
trailing window (t - lookback, t]. The new weights earn returns from t+1 until
the next rebalance. Between rebalances weights drift with prices (buy-and-hold),
so turnover at the next rebalance is measured against the drifted weights.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import portfolio as pf

TRADING_DAYS = 252
FREQ = {"W": "W-FRI", "M": "ME", "Q": "QE"}


@dataclass
class BacktestResult:
    name: str
    returns: pd.Series                  # daily net portfolio returns
    weights: pd.DataFrame               # target weights at each rebalance date
    turnover: pd.Series                 # one-way turnover at each rebalance
    clusters: dict = field(default_factory=dict)  # date -> cluster labels (HRP only)
    leverage: pd.Series = field(default_factory=pd.Series)  # exposure at each rebalance


def penalized_weights(target: pd.Series, current: pd.Series, kind: str | None = None,
                      strength: float = 0.0) -> pd.Series:
    """Move from the current (drifted) weights towards the target, paying a turnover penalty.

    Long-only, fully invested. Solves  min_w  1/2 ||w - target||^2 + penalty(w - current)
    subject to sum(w) = 1, w >= 0:

    * ``kind="l1"``: penalty = strength * ||w - current||_1. The penalty has the same shape as
      proportional trading costs, so small deviations are left alone (a no-trade band of width
      ``strength`` around each weight) and larger ones are traded back only to the band edge.
      Closed form: soft-thresholding with a budget multiplier found by bisection.
    * ``kind="l2"``: penalty = strength/2 * ||w - current||^2. Closed form: trade the fraction
      1 / (1 + strength) of the way from current to target (partial rebalancing).
    * ``None`` or ``strength == 0``: trade fully to the target.
    """
    names = target.index.union(current.index)
    t = target.reindex(names, fill_value=0.0).astype(float)
    if current.empty or not kind or strength <= 0:
        return t
    c = current.reindex(names, fill_value=0.0).astype(float)
    if kind == "l2":
        w = c + (t - c) / (1.0 + strength)
        return w / w.sum()
    if kind != "l1":
        raise ValueError(f"unknown penalty kind {kind!r}")
    d = (t - c).values

    def solve(nu):
        x = d + nu
        step = np.sign(x) * np.maximum(np.abs(x) - strength, 0.0)
        return np.maximum(c.values + step, 0.0)

    lo, hi = -1.0 - strength, 1.0 + strength      # sum(solve(nu)) is nondecreasing in nu
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if solve(mid).sum() < 1.0:
            lo = mid
        else:
            hi = mid
    w = solve(hi)
    return pd.Series(w / w.sum(), index=names)


def rebalance_dates(index: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """Last available trading day of each period."""
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby(pd.Grouper(freq=FREQ[freq])).last().dropna().values)


def run(returns: pd.DataFrame, allocator, name: str = "", lookback: int = 252,
        freq: str = "M", cost_bps: float = 10.0, cov_method: str = "sample",
        start: str | None = None, end: str | None = None,
        min_assets: int = 2, track_clusters: int = 0, linkage_method: str = "single",
        target_vol: float | None = None, max_leverage: float = 3.0,
        cash: pd.Series | None = None, penalty: str | None = None,
        penalty_strength: float = 0.0) -> BacktestResult:
    """Walk-forward backtest of one allocator on one universe.

    Parameters
    ----------
    returns : daily simple returns, columns = assets (may contain NaN before an
        asset's inception; an asset is eligible only once it has a full window).
    allocator : f(cov, corr) -> weights.
    cost_bps : proportional transaction cost per unit of one-way turnover.
    track_clusters : if > 0, store k-cluster labels at each rebalance.
    target_vol : if set (e.g. 0.10), scale exposure at each rebalance so the
        *ex-ante* (trailing-window) portfolio volatility equals this target,
        capped at ``max_leverage``. Borrowed money pays the ``cash`` return
        (we use SHY as a cash proxy). This lets strategies with very different
        natural risk levels be compared like-for-like without look-ahead.
    penalty, penalty_strength : turnover penalty applied when moving from the
        drifted weights to the allocator's target (see ``penalized_weights``).
        The stored weights are the ones actually held after trading.
    """
    rets = returns.loc[start:end] if (start or end) else returns
    full = returns  # for lookback windows that reach before `start`
    dates = rebalance_dates(rets.index, freq)
    dates = [d for d in dates if full.index.get_loc(d) >= lookback]

    port = pd.Series(np.nan, index=rets.index)
    w_hist, to_hist, cl_hist, lev_hist = {}, {}, {}, {}
    w_drift = pd.Series(dtype=float)

    for i, d in enumerate(dates):
        loc = full.index.get_loc(d)
        window = full.iloc[loc - lookback + 1: loc + 1]
        window = window.loc[:, window.notna().all() & (window.std() > 0)]
        if window.shape[1] < min_assets:
            continue
        cov, corr = pf.estimate(window, cov_method)
        if allocator is pf.hrp_weights:
            w = pf.hrp_weights(cov, corr, linkage_method)
        else:
            w = allocator(cov, corr)
        if track_clusters:
            cl_hist[d] = pf.cluster_labels(corr, track_clusters, linkage_method)
        if penalty and not w_drift.empty:
            w = penalized_weights(w, w_drift, penalty, penalty_strength)
            w = w[w > 0]

        lev = 1.0
        if target_vol:
            ex_ante = float(np.sqrt(w.values @ cov.loc[w.index, w.index].values @ w.values * TRADING_DAYS))
            lev = min(target_vol / ex_ante, max_leverage) if ex_ante > 0 else 1.0
        lev_hist[d] = lev

        # turnover vs drifted weights
        all_names = w.index.union(w_drift.index)
        turnover = 0.5 * (w.reindex(all_names, fill_value=0) - w_drift.reindex(all_names, fill_value=0)).abs().sum()
        if not w_hist:
            turnover = 1.0  # initial purchase of the whole portfolio
        w_hist[d], to_hist[d] = w, turnover

        # holding period (d, next_d]
        nxt = dates[i + 1] if i + 1 < len(dates) else rets.index[-1]
        hold = rets.loc[(rets.index > d) & (rets.index <= nxt), w.index.intersection(rets.columns)]
        hold = hold.reindex(columns=w.index).fillna(0.0)
        if hold.empty:
            continue
        growth = (1 + hold).cumprod()
        value = growth.mul(w, axis=1).sum(axis=1)
        pr = value.pct_change()
        pr.iloc[0] = value.iloc[0] - 1.0
        if lev != 1.0:
            fin = cash.reindex(pr.index).fillna(0.0) if cash is not None else 0.0
            pr = lev * pr - (lev - 1.0) * fin
        pr.iloc[0] -= lev * turnover * cost_bps / 1e4
        port.loc[pr.index] = pr.values
        w_drift = growth.iloc[-1].mul(w) / value.iloc[-1]

    weights = pd.DataFrame(w_hist).T.fillna(0.0)
    return BacktestResult(name or getattr(allocator, "__name__", "strategy"),
                          port.dropna(), weights, pd.Series(to_hist), cl_hist,
                          pd.Series(lev_hist))


def static_mix(returns: pd.DataFrame, mix: dict, name: str, freq: str = "M",
               start: str | None = None, end: str | None = None) -> BacktestResult:
    """Fixed-weight benchmark (e.g. SPY buy-and-hold, 60/40) rebalanced at `freq`."""
    w = pd.Series(mix, dtype=float)
    w /= w.sum()

    def alloc(cov, corr):
        return w.reindex(cov.index).fillna(0.0)

    sub = returns[list(mix)]
    return run(sub, alloc, name, lookback=5, freq=freq, cost_bps=0.0, start=start, end=end,
               min_assets=1)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def drawdown(r: pd.Series) -> pd.Series:
    wealth = (1 + r).cumprod()
    return wealth / wealth.cummax() - 1


def metrics(res: BacktestResult | pd.Series, rf: float = 0.0) -> dict:
    r = res.returns if isinstance(res, BacktestResult) else res
    r = r.dropna()
    n = len(r)
    if n < 2:
        return {}
    wealth = (1 + r).prod()
    years = n / TRADING_DAYS
    cagr = wealth ** (1 / years) - 1
    vol = r.std() * np.sqrt(TRADING_DAYS)
    downside = r[r < 0].std() * np.sqrt(TRADING_DAYS)
    dd = drawdown(r)
    var95 = r.quantile(0.05)
    out = {
        "CAGR": cagr,
        "Volatility": vol,
        "Sharpe": (r.mean() * TRADING_DAYS - rf) / vol if vol > 0 else np.nan,
        "Sortino": (r.mean() * TRADING_DAYS - rf) / downside if downside > 0 else np.nan,
        "Max drawdown": dd.min(),
        "Calmar": cagr / abs(dd.min()) if dd.min() < 0 else np.nan,
        "CVaR 95% (daily)": r[r <= var95].mean(),
        "Worst day": r.min(),
    }
    if isinstance(res, BacktestResult) and not res.weights.empty:
        W = res.weights
        per_year = len(W) / years if years > 0 else np.nan
        out.update({
            "Turnover / yr": res.turnover.iloc[1:].mean() * per_year if len(res.turnover) > 1 else 0.0,
            "Avg max weight": W.max(axis=1).mean(),
            "Effective N": (1.0 / (W ** 2).sum(axis=1)).mean(),
        })
    return out


def metrics_table(results: list[BacktestResult]) -> pd.DataFrame:
    return pd.DataFrame({r.name: metrics(r) for r in results}).T


def align(results: list[BacktestResult]) -> list[BacktestResult]:
    """Trim all results to their common date range for a fair comparison."""
    start = max(r.returns.index[0] for r in results)
    end = min(r.returns.index[-1] for r in results)
    return [BacktestResult(r.name, r.returns.loc[start:end], r.weights, r.turnover,
                           r.clusters, r.leverage) for r in results]


def adjusted_rand(a: pd.Series, b: pd.Series) -> float:
    """Adjusted Rand index between two clusterings of the same assets."""
    common = a.index.intersection(b.index)
    a, b = a[common], b[common]
    ct = pd.crosstab(a, b).values
    comb = lambda x: x * (x - 1) / 2
    sum_ij = comb(ct).sum()
    sum_a = comb(ct.sum(axis=1)).sum()
    sum_b = comb(ct.sum(axis=0)).sum()
    total = comb(len(common))
    expected = sum_a * sum_b / total if total else 0
    max_idx = 0.5 * (sum_a + sum_b)
    return float((sum_ij - expected) / (max_idx - expected)) if max_idx != expected else 1.0
