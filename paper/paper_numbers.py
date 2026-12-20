"""Every number the two papers quote, loaded from results/ or recomputed from cached data.

Nothing here is typed in by hand: rerunning scripts/run_all.py and then the paper builders keeps the
papers in step with the analysis.
"""

import json
import sys
from functools import lru_cache
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ieee import FONT, ROOT

sys.path.insert(0, str(ROOT))
from hrp import backtest as bt, portfolio as pf  # noqa: E402

TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
STRATS = ["HRP", "Equal weight", "Inverse variance"]
COLORS = {"HRP": "#136B65", "Equal weight": "#C0623A", "Inverse variance": "#8C9BA8"}


def _csv(name, **kw):
    return pd.read_csv(TABLES / f"{name}.csv", index_col=0, **kw)


@lru_cache(maxsize=1)
def load():
    s = json.loads((ROOT / "results" / "summary.json").read_text())
    stress = _csv("23_stress_scorecard")
    ma_stress = stress[stress.universe == "Multi-asset (2007+)"]
    ablation = _csv("33_universe_ablation")
    tail = _csv("05_tail_dependence_vs_SPY")
    yearly = _csv("06_yearly_corr_with_SPY")
    costs = _csv("32_sensitivity_costs")
    sens = _csv("30_sensitivity_lookback_freq")
    linkage = _csv("31_sensitivity_linkage_cov")
    crypto_abl = _csv("34_crypto_ablation")

    # 200-stock sample, same settings as the dashboard's default comparison.
    prices = pd.read_csv(ROOT / "data" / "stock_closing_prices.csv.gz", index_col="date", parse_dates=True)
    rets = prices.pct_change(fill_method=None).iloc[1:]
    runs = bt.align([bt.run(rets, pf.ALLOCATORS[n], n, start=str(rets.index[0].date()),
                            end=str(rets.index[-1].date()), lookback=126, freq="Q", cost_bps=10)
                     for n in STRATS])
    stocks200 = bt.metrics_table(runs)

    return SimpleNamespace(
        summary=s,
        gfc=s["gfc"],
        crypto=s["crypto"],
        stability=s["stability"],
        data=s["data"],
        eq=_csv("20_metrics_equities"),
        ma=_csv("20_metrics_multi-asset"),
        mac=_csv("20_metrics_multi-asset_crypto"),
        eq10=s["backtests"]["Equities only"]["metrics"],
        ma10=s["backtests"]["Multi-asset (2007+)"]["metrics"],
        class_w=s["backtests"]["Multi-asset (2007+)"]["avg_class_weights"]["HRP"],
        stress=lambda period, strat: ma_stress[(ma_stress.period == period)
                                              & (ma_stress.strategy == strat)].iloc[0],
        ablation=lambda uni, strat: ablation[(ablation.universe == uni)
                                            & (ablation.strategy == strat)].iloc[0],
        crypto_abl=lambda uni, strat: crypto_abl[(crypto_abl.universe == uni)
                                                & (crypto_abl.strategy == strat)].iloc[0],
        cost=lambda bps, strat: costs[(costs.cost_bps == bps) & (costs.strategy == strat)].iloc[0],
        sens=lambda lb, f, strat: sens[(sens.lookback == lb) & (sens.rebalance == f)
                                       & (sens.strategy == strat)].iloc[0],
        linkage=linkage,
        tail=tail,
        yearly=yearly,
        medians=pd.read_csv(TABLES / "02b_class_medians.csv", index_col=0),
        gfc_assets=_csv("13_gfc_asset_returns"),
        stocks200=stocks200,
        stocks200_runs=runs,
        stocks200_end={r.name: 100 * (1 + r.returns).prod() for r in runs},
        stocks200_span=runs[0].returns.index[[0, -1]],
        n_stocks=rets.shape[1],
    )


def sharpe_drawdown_figure(path):
    """Fig: Sharpe ratio and max drawdown for HRP, EW and IVP in the three universes."""
    N = load()
    plt.rcParams.update({"font.family": FONT, "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.6})
    groups = [("Stocks\n(18 assets)", N.eq), ("Multi-asset\n(29 assets)", N.ma),
              ("200 stocks\n(2013–18)", N.stocks200)]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75), dpi=300)
    w = 0.26
    for ax, col, title in [(axes[0], "Sharpe", "Sharpe ratio"), (axes[1], "Max drawdown", "Maximum drawdown")]:
        for i, (_, table) in enumerate(groups):
            for j, n in enumerate(STRATS):
                ax.bar(i + (j - 1) * w, table.loc[n, col], w * 0.92, color=COLORS[n],
                       label=n if i == 0 else None, zorder=2)
        ax.set_xticks(range(3), [g for g, _ in groups], fontsize=6)
        ax.set_title(title, fontsize=8, pad=3)
        ax.tick_params(axis="both", length=2, width=0.5, labelsize=6)
        ax.axhline(0, color="#1D2A35", lw=0.6, zorder=3)
        ax.grid(axis="y", color="#D5DCE1", lw=0.4, zorder=0)
    axes[0].set_ylim(0, 1.2)
    axes[1].set_ylim(-0.65, 0)
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False,
               fontsize=6.5, bbox_to_anchor=(0.5, 1.03), handlelength=1, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1.0)
    fig.savefig(path)
    plt.close(fig)
    return path


def significance():
    """Bootstrap results from paper/significance.py, keyed for lookups."""
    sig = pd.read_csv(TABLES / "40_sharpe_significance.csv")
    xs = {}
    for _, r in sig.iterrows():
        xs[(r.universe, r.strategy)] = r.excess_sharpe
        xs[(r.universe, r.benchmark)] = r.excess_sharpe_benchmark
    return sig, xs


# Reference categorical palette, slots 1-5 in fixed order (validated in the dataviz reference palette).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]


def corr_trend_figure(path):
    """Fig: calendar-year correlation with SPY for four candidate complements."""
    N = load()
    plt.rcParams.update({"font.family": FONT, "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.6})
    series = [("TLT", "Treasuries"), ("JPY", "Yen"), ("AUD", "Australian dollar"), ("BTC", "Bitcoin")]
    fig, ax = plt.subplots(figsize=(3.5, 2.0), dpi=300)
    y = N.yearly
    for (col, label), color in zip(series, SERIES):
        s = y[col].dropna()
        ax.plot(s.index, s.values, color=color, lw=1.4, label=label, zorder=3,
                marker="o", markersize=2.2)
    ax.axhline(0, color="#1D2A35", lw=0.6, zorder=2)
    ax.grid(axis="y", color="#D5DCE1", lw=0.4, zorder=0)
    ax.set_ylim(-0.8, 0.85)
    ax.set_xlim(2004.5, 2026.5)
    ax.set_xticks(range(2006, 2027, 4))
    ax.set_ylabel("correlation with SPY", fontsize=7)
    ax.tick_params(axis="both", length=2, width=0.5, labelsize=6.5)
    ax.legend(loc="upper center", ncol=4, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, 1.13),
              handlelength=1.2, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0, 1, 1))
    fig.savefig(path)
    plt.close(fig)
    return path
