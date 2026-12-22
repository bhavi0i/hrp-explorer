"""Build the v2 one-page brief: does a turnover penalty keep HRP's drawdown advantage once costs are in?

Reads the tables written by scripts/turnover_study.py (results/tables/50-53) and writes
docs/HRP_Explorer_v2_Turnover_Penalty.docx and .pdf. Run from the project root:
    python paper/build_brief_v2.py
"""

import json
from pathlib import Path

import pandas as pd

from ieee import layout, Paper, num, pct

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
SEL = pd.read_csv(T / "50_penalty_selection_in_sample.csv")
SW = pd.read_csv(T / "51_turnover_cost_sweep.csv")
BS = pd.read_csv(T / "52_drawdown_bootstrap.csv")
VM = pd.read_csv(T / "53_turnover_vol_matched.csv")
FULL, OOS = "Full 2008-2026", "Out of sample 2017-2026"
L1 = "HRP + L1 band"


def sw(strat, col, cost=10, period=FULL):
    return SW[(SW.strategy == strat) & (SW.cost_bps == cost) & (SW.period == period)][col].iloc[0]


def vm(strat, col, cost=10, period=FULL):
    return VM[(VM.strategy == strat) & (VM.cost_bps == cost) & (VM.period == period)][col].iloc[0]


def bs(strat, bench, risk="unlevered", cost=10, period=FULL, stat="Max drawdown"):
    return BS[(BS.strategy == strat) & (BS.benchmark == bench) & (BS.risk == risk) & (BS.cost_bps == cost)
              & (BS.period == period) & (BS.statistic == stat)].iloc[0]


kappa = json.loads((ROOT / "results" / "turnover_summary.json").read_text())["chosen"]["l1"]
never = SEL[SEL.kind == "never rebalance"].iloc[0]
pts = lambda x: f"{abs(x) * 100:.0f}"


def build(breaks):
    P = Paper(break_before=breaks)
    P.title_block("HRP Explorer v2: Does a Turnover Penalty Keep HRP’s Drawdown Edge?", None,
                  "Bhavisha Alwani", "Rutgers University · github.com/bhavi0i/hrp-explorer · hrp-explorer.streamlit.app", size=16)
    P.columns(1)

    P.heading("Question")
    P.text("HRP’s clearest first-version result was a smaller drawdown than equal weight (EW), but across "
           "asset classes it traded about four times as much as inverse variance (IVP). On the 29-asset "
           "universe, does a turnover penalty keep the drawdown advantage once trading costs are charged?")

    P.heading("Method")
    P.text("At each month end HRP computes its target weights as before, then trades from the drifted "
           "portfolio w₀ to the weights that solve  min ½‖w − w*‖² + κ‖w − w₀‖₁  (long-only, fully "
           "invested). The L1 penalty has the shape of a proportional trading cost, so it creates a "
           "no-trade band. I fixed the rule for choosing κ in advance and used only 2008–2016 data: the weakest "
           f"penalty that brings HRP’s turnover down to IVP’s. That gives κ = {pct(kappa)}. An L2 penalty "
           "(partial rebalancing) is a robustness check. I then charge 0, 10, 25 and 50 bp, report the "
           "out-of-sample years 2017–2026 separately, and test the drawdown gap with a paired stationary block "
           "bootstrap (2,000 resamples, 63-day mean blocks). Finally, I scale every strategy to the same "
           "10% ex-ante volatility, so drawdowns are compared at equal risk.")

    P.heading("Results")
    names = [("HRP", "HRP"), (L1, f"HRP + L1 band (κ = {pct(kappa)})"), ("HRP + L2 partial", "HRP + L2 partial"),
             ("Equal weight", "Equal weight"), ("Inverse variance", "Inverse variance"), ("60/40", "60/40")]
    rows = [["Strategy (2008–2026)", "Sharpe 10 bp", "Sharpe 50 bp", "Max DD", "Max DD, 10% vol", "Turnover"]]
    for k, label in names:
        matched = pct(vm(k, "Max drawdown"), 1) if k in set(VM.strategy) else "—"
        rows.append([label, num(sw(k, "Excess Sharpe")), num(sw(k, "Excess Sharpe", 50)),
                     pct(sw(k, "Max drawdown"), 1), matched, num(sw(k, "Turnover / yr"))])
    P.table("Multi-asset universe, monthly rebalance; Sharpe in excess of cash; drawdown and turnover at 10 bp",
            rows, [2.0, 0.8, 0.8, 0.75, 1.15, 0.7], numbered=False)

    b_ew = bs(L1, "Equal weight")
    b_ew_oos = bs(L1, "Equal weight", period=OOS)
    b_vm = bs(L1, "Equal weight", risk="10% vol")
    P.bullets([
        [("The penalty keeps the drawdown and makes costs nearly irrelevant. ", "b"),
         f"Turnover falls from {num(sw('HRP', 'Turnover / yr'))} to {num(sw(L1, 'Turnover / yr'))} a year, "
         f"about {pct(1 - sw(L1, 'Turnover / yr') / sw('HRP', 'Turnover / yr'))} less and below IVP’s "
         f"{num(sw('Inverse variance', 'Turnover / yr'))}. Max drawdown is unchanged "
         f"({pct(sw(L1, 'Max drawdown'), 1)} against {pct(sw('HRP', 'Max drawdown'), 1)}). From 0 to 50 bp, "
         f"plain HRP’s Sharpe falls from {num(sw('HRP', 'Excess Sharpe', 0))} to "
         f"{num(sw('HRP', 'Excess Sharpe', 50))}, but the penalized version only moves from "
         f"{num(sw(L1, 'Excess Sharpe', 0))} to {num(sw(L1, 'Excess Sharpe', 50))}. The out-of-sample years "
         f"agree: Sharpe {num(sw(L1, 'Excess Sharpe', period=OOS))} against "
         f"{num(sw('HRP', 'Excess Sharpe', period=OOS))}, drawdown {pct(sw(L1, 'Max drawdown', period=OOS), 1)} "
         f"against {pct(sw('HRP', 'Max drawdown', period=OOS), 1)}."],
        [("Against equal weight, the drawdown gap survives costs. ", "b"),
         f"Penalized HRP’s worst drawdown is {pts(b_ew.gap)} points smaller than EW’s. It is smaller in "
         f"{pct(b_ew.share_strategy_better)} of bootstrap resamples (95% interval {100 * b_ew.ci_low:.1f} to "
         f"{100 * b_ew.ci_high:.1f} points) at 10 bp, and the result is the same at 50 bp. In 2017–2026 alone, "
         f"the gap is {pts(b_ew_oos.gap)} points and not significant ({pct(b_ew_oos.share_strategy_better)} "
         "of resamples)."],
        [("But the drawdown advantage is mostly a risk-level effect. ", "b"),
         f"HRP runs at {pct(sw('HRP', 'Volatility'), 1)} volatility, against "
         f"{pct(sw('Equal weight', 'Volatility'), 1)} for EW. Scaled to 10% volatility, the drawdowns are "
         f"{pct(vm(L1, 'Max drawdown'), 1)} against {pct(vm('Equal weight', 'Max drawdown'), 1)}, HRP is "
         f"ahead in only {pct(b_vm.share_strategy_better)} of resamples, and EW has the higher Sharpe "
         f"({num(vm('Equal weight', 'Excess Sharpe'))} against {num(vm(L1, 'Excess Sharpe'))}). HRP’s "
         "drawdowns are smaller because it holds less risk, not because it diversifies better."],
        [("Caveats. ", "b"),
         f"Most of the Sharpe gain appears even at 0 bp, so it comes from trading less, not from saving "
         f"costs. Choosing κ to maximize in-sample Sharpe instead leads to never rebalancing (Sharpe "
         f"{num(never['Excess Sharpe'])} in 2008–2016), which is a bet on drift, so I fixed the turnover rule "
         f"beforehand. IVP with the same band does better still ({num(sw('Inverse variance + L1 band', 'Excess Sharpe'))}) "
         "but almost stops trading. One crisis, 2008, drives the full-sample drawdowns."]])

    P.figure(ROOT / "results" / "figures" / "50_turnover_penalty.png",
             "Left and middle: excess Sharpe and max drawdown as trading costs rise. Right: max drawdown at "
             "10 bp, unlevered and with every strategy scaled to 10% volatility.", width=5.2)

    P.heading("What I Would Test Next")
    P.bullets([
        [("Compare at equal risk. ", "b"),
         "Make the matched-risk test the default and see whether a regime-aware covariance (reacting when the "
         "stock–bond correlation turns positive, as in 2022) gives HRP an edge there."],
        [("Choose the band in real time ", "b"),
         "on a rolling window, with asset-specific costs (the dashboard now has the band under Advanced "
         "settings), and ", ("add crises before 2007 ", "b"),
         "so the drawdown test does not rest on 2008 alone."]])
    return P


pdf, moved = layout(build, ROOT / "docs" / "HRP_Explorer_v2_Turnover_Penalty.docx")
print(pdf, "tables moved to next column:", moved or "none")
