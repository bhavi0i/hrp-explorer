"""Build a one-page brief on the HRP project for an industry contact.

Answers three questions: the method, backtest results against the two benchmarks (equal weight and
inverse variance) and what I would change next. Writes paper/HRP_Explorer_Bhavisha_Alwani.docx and .pdf, using the
same numbers module as the report. Run from the project root:
    .venv/bin/python paper/build_brief.py
"""

from pathlib import Path

from ieee import layout, Paper, num, pct
from paper_numbers import load, significance

OUT = Path(__file__).resolve().parent
N = load()
SIG, XS = significance()
eq, ma, s200 = N.eq, N.ma, N.stocks200
EQ, MA, S2 = "Equities only", "Multi-asset (2007+)", "200 stocks"
first, last = N.stocks200_span
gfc = lambda strat: N.stress("2008 GFC (peak-trough)", strat)["return"]


def sig(uni, bench):
    return SIG[(SIG.universe == uni) & (SIG.benchmark == bench)].iloc[0]


def p(uni, bench):
    v = sig(uni, bench).p_value
    return "p < 0.01" if v < 0.01 else f"p = {v:.2f}"


q, m = N.sens(252, "Q", "HRP"), N.sens(252, "M", "HRP")


def build(breaks):
    P = Paper(break_before=breaks)
    P.title_block("HRP Explorer: Hierarchical Risk Parity Across Asset Classes", None,
                  "Bhavisha Alwani", "Rutgers University · Personal research project", size=20)
    P.columns(1)

    P.heading("Method")
    P.text("Hierarchical Risk Parity (HRP) avoids inverting the covariance matrix, which is what makes "
           "mean-variance weights so unstable. It turns correlations into distances, d = √((1−ρ)/2), "
           "clusters the assets into a tree, and splits capital from the top down so that riskier branches "
           "get less weight. I compare it with the two simple benchmarks: equal weight (EW) and inverse "
           "variance (IVP), which weights each asset by 1/variance and ignores correlation.")
    P.text("The backtest is walk-forward. At each month end every strategy sees only the past 252 trading "
           "days, trades are charged 10 bp, and a unit test checks that future data cannot leak into past "
           "weights. I ran three universes: 18 US stocks and equity ETFs (2006–2026), 29 assets across "
           "stocks, bonds, commodities and currencies (2006–2026), and 200 S&P 500 stocks "
           f"({first:%b %Y}–{last:%b %Y}). A stationary block bootstrap (2,000 resamples) tests whether the "
           "Sharpe differences are statistically significant.")

    P.heading("Results")

    def row(t, uni, k, label):
        return [label, num(t.loc[k, "Sharpe"]), pct(t.loc[k, "Volatility"], 1),
                pct(t.loc[k, "Max drawdown"]), num(t.loc[k, "Turnover / yr"])]

    rows = [["Strategy", "Sharpe", "Vol", "Max DD", "Turnover"]]
    for name, t, uni in [("Stocks and equity ETFs (18)", eq, EQ), ("Multi-asset (29)", ma, MA),
                         (f"200 stocks", s200, S2)]:
        rows.append([name, "", "", "", ""])
        rows += [row(t, uni, "HRP", "HRP"), row(t, uni, "Equal weight", "Equal weight"),
                 row(t, uni, "Inverse variance", "Inverse variance")]
    P.table("Walk-forward results after 10 bp costs", rows, [2.2, 0.8, 0.8, 0.8, 0.8],
            bold_rows=(1, 5, 9), numbered=False)
    P.text(("Stocks. ", "b"),
           f"HRP had the best Sharpe ratio ({num(eq.loc['HRP', 'Sharpe'])} against "
           f"{num(eq.loc['Equal weight', 'Sharpe'])} for EW and {num(eq.loc['Inverse variance', 'Sharpe'])} "
           f"for IVP) and a much smaller drawdown than EW ({pct(eq.loc['HRP', 'Max drawdown'])} against "
           f"{pct(eq.loc['Equal weight', 'Max drawdown'])}). The Sharpe edge is not statistically "
           f"significant, though ({p(EQ, 'Equal weight')} against EW, {p(EQ, 'Inverse variance')} against "
           "IVP). The drawdown reduction is the result I trust most.")
    P.text(("Across asset classes. ", "b"),
           f"HRP put about {pct(N.class_w['Bond'] + N.class_w['FX'])} of capital in bonds and currencies "
           f"and ran at {pct(ma.loc['HRP', 'Volatility'], 1)} volatility. Its Sharpe "
           f"({num(ma.loc['HRP', 'Sharpe'])}) trailed EW ({num(ma.loc['Equal weight', 'Sharpe'])}) and "
           f"essentially tied IVP ({num(ma.loc['Inverse variance', 'Sharpe'])}, {p(MA, 'Inverse variance')}), "
           f"while trading about {num(ma.loc['HRP', 'Turnover / yr'] / ma.loc['Inverse variance', 'Turnover / yr'], 0)}× "
           "as much as IVP. When correlations across asset classes are already low, the tree adds little "
           "beyond inverse variance.")
    P.text(("2008 and 200 stocks. ", "b"),
           f"From the October 2007 peak to the March 2009 trough, HRP lost {pct(-gfc('HRP'), 1)}, against "
           f"{pct(-gfc('Equal weight'), 1)} for EW and {pct(-gfc('Inverse variance'), 1)} for IVP. In the calm "
           f"2013–2018 market, the 200-stock HRP portfolio was slightly less volatile but grew $100 to "
           f"${N.stocks200_end['HRP']:.0f}, against ${N.stocks200_end['Equal weight']:.0f} for EW "
           f"({p(S2, 'Equal weight')}).")

    P.heading("What I Would Change Next")
    P.bullets([
        [("Cut turnover. ", "b"),
         f"HRP’s tree reshuffles every month, and trading costs erode its edge: across asset classes IVP is "
         "already ahead at our 10 bp cost. "
         f"Quarterly rebalancing kept the Sharpe ({num(q.Sharpe)} vs {num(m.Sharpe)}) at half the turnover; "
         "next I would add no-trade bands and smooth the weights over time."],
        [("Make the covariance regime-aware. ", "b"),
         "HRP depends on bonds offsetting stocks. That held from 2007 to 2020 and broke in 2022, when "
         "HRP lost more than EW at equal risk. I would test shrinkage (Ledoit–Wolf already helped) and an "
         "estimate that reacts when the stock–bond correlation turns positive."],
        [("Use better return data. ", "b"),
         "Add currency carry and dividends, and use a survivorship-free stock universe that includes "
         "delisted names and a crash period."],
        [("Test what matters to a portfolio manager. ", "b"),
         "Extend the significance tests to drawdowns and tail losses, and try HRP on a concentrated "
         "portfolio with a fixed set of core holdings."]])
    return P


pdf, moved = layout(build, OUT.parent / "docs" / "HRP_Explorer_Bhavisha_Alwani.docx")
print(pdf, "tables moved to next column:", moved or "none")
