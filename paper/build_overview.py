"""Build the one-page overview (IEEE conference style).

Writes docs/HRP_Explorer_One_Page_Overview.docx and .pdf, using the same numbers module as the research
paper so the two always agree. Run from the project root:
    .venv/bin/python paper/build_summary.py
"""

from pathlib import Path

from ieee import layout, CENTER, COL_W, JUSTIFY, Paper, num, pct
from paper_numbers import load, sharpe_drawdown_figure, significance

OUT = Path(__file__).resolve().parent
N = load()
SIG, XS = significance()
g = N.gfc
eq, ma, s200 = N.eq, N.ma, N.stocks200
gfc = lambda strat, col="return": N.stress("2008 GFC (peak-trough)", strat)[col]
y22 = lambda strat: N.stress("2022 inflation / rates", strat)["max_dd"]
first, last = N.stocks200_span
MA = "Multi-asset (2007+)"
eq_ew = SIG[(SIG.universe == "Equities only") & (SIG.benchmark == "Equal weight")].iloc[0]

def build(breaks):
    P = Paper(break_before=breaks)
    P.title_block("HRP Explorer: Hierarchical Risk Parity Across Asset Classes", "One-Page Overview",
                  "Bhavisha Alwani", "Rutgers University", size=20)
    P.columns(2)

    P.abstract(
        "We wanted to see whether Hierarchical Risk Parity (HRP) still beats simple portfolios when the mix "
        "holds more than just stocks. We used 43 assets in seven categories (stocks, ETFs, REITs, bonds, "
        "commodities, currencies and crypto) from 2005 to 2026, plus a 200-stock sample from 2013 to 2018. "
        "HRP had smaller drawdowns when looking at stocks alone, but its Sharpe ratio gains were not "
        "statistically significant. Across all asset classes, HRP became a low-volatility mix of bonds and "
        "currencies that performed worse than simple mixes. Most of the 2008 “outliers” vanished once "
        "returns were scaled by recent volatility.")

    P.heading("I. Data and Method")
    P.text("We matched closing prices from Yahoo Finance [5] to the NYSE calendar, filled a 10-day gap in "
           "EUR/JPY just before Lehman and corrected a few bad FX ticks. We treated the short-Treasury ETF SHY "
           "as cash because it originally captured 80% of HRP’s weight. The 200-stock sample [6] adds 188 "
           "randomly chosen S&P 500 tickers to our 12 core stocks. HRP [1] groups assets by the distance "
           "√((1−ρ)/2) and then splits money down the resulting tree using inverse cluster variance. "
           "We back-tested HRP against equal weight (EW), inverse variance, minimum variance, 60/40 and the "
           "S&P 500. Each monthly rebalance used only the previous 252 days, and every trade cost 10 basis "
           "points. We used a block bootstrap [4] to test whether the Sharpe differences were significant.")

    P.heading("II. Results")
    P.text(("Equities. ", "b"),
           f"Looking at 18 stocks and equity ETFs from 2006 to 2026, HRP’s largest drawdown was "
           f"{pct(eq.loc['HRP', 'Max drawdown'])} versus {pct(eq.loc['Equal weight', 'Max drawdown'])} for "
           f"equal weight. HRP’s Sharpe ratio was {num(eq.loc['HRP', 'Sharpe'])} compared to "
           f"{num(eq.loc['Equal weight', 'Sharpe'])} for equal weight, but the difference was not significant "
           f"(p = {eq_ew.p_value:.2f}; Fig. 1).")
    P.text(("Multi-asset. ", "b"),
           f"About {pct(N.class_w['Bond'])} of HRP’s money went into bonds and {pct(N.class_w['FX'])} into "
           f"currencies, which earn no carry in our data. HRP’s Sharpe ratio was {num(ma.loc['HRP', 'Sharpe'])} "
           f"versus {num(ma.loc['Equal weight', 'Sharpe'])} for equal weight and {num(ma.loc['60/40', 'Sharpe'])} "
           f"for 60/40. In excess of cash, it was {num(XS[(MA, 'HRP')])} versus {num(XS[(MA, 'Equal weight')])}. "
           f"Removing currencies raised the Sharpe to {num(N.ablation('No FX', 'HRP').Sharpe)}. When we scaled "
           f"to 10% volatility, HRP lost {pct(-y22('HRP (10% vol)'))} in 2022, a year when stocks and bonds "
           f"fell together, while equal weight lost {pct(-y22('Equal weight (10% vol)'))}.")
    P.text(("200 stocks. ", "b"),
           f"Between {first:%B %Y} and {last:%B %Y}, HRP had lower volatility "
           f"({pct(s200.loc['HRP', 'Volatility'], 1)} versus {pct(s200.loc['Equal weight', 'Volatility'], 1)}) "
           f"and a smaller drawdown. However, $100 grew to ${N.stocks200_end['HRP']:.0f} with HRP, while it "
           f"grew to ${N.stocks200_end['Equal weight']:.0f} with equal weight. In a calm market, there was "
           "little risk for HRP to avoid.")
    P.text(("Complementary assets. ", "b"),
           "Only Treasuries, the yen and the dollar consistently rose during crashes. Treasuries rose on "
           f"{pct(N.tail.loc['TLT', 'hit_rate_worst_1pct'])} of the S&P 500’s worst 1% of days, while gold rose "
           f"on only {pct(N.tail.loc['GLD', 'hit_rate_worst_1pct'])} [2]. The Treasury–stock correlation moved "
           f"from {num(N.yearly.loc[2020, 'TLT'])} in 2020 to {num(N.yearly.loc[2022, 'TLT'], sign=True)} in "
           f"2022. In equal-weight portfolios, crypto made up {pct(N.crypto['crypto_weight_mean_Equal weight'], 1)} "
           f"of capital but contributed {pct(N.crypto['crypto_risk_contribution_mean']['Equal weight'], 1)} of risk.")

    fig = sharpe_drawdown_figure(OUT / "fig_sharpe_drawdown.png")
    P.figure(fig, f"Sharpe ratio and maximum drawdown. Stock and multi-asset runs cover 2006–2026; the "
                  f"200-stock run covers {first:%b %Y}–{last:%b %Y}.")

    P.heading("III. The 2008 Crisis")
    P.text(f"With full-sample z-scores, {pct(g['static_outliers_share_2008_2009'])} of all 3σ asset-days "
           "occurred in 2008–09. When we scaled each return by its EWMA volatility (λ = 0.94), that dropped "
           f"to {pct(g['ewma_outliers_share_2008_2009'], 1)}, and only "
           f"{pct(g['static_2008_flags_still_flagged_after_ewma'], 1)} of 2008’s flags remained. Most of "
           "those days were ordinary for such a volatile year, not true surprises. The biggest surprise came "
           "on 27 February 2007, 19 months before Lehman. Equity correlations jumped from "
           f"{num(g['avg_corr_equities']['pre'])} to {num(g['avg_corr_equities']['acute'])}, and the "
           f"absorption ratio [3] rose from {pct(g['absorption_multi']['pre'])} to "
           f"{pct(g['absorption_multi']['acute'])}. The Australian dollar joined the stock cluster while the "
           "yen rallied (Table I).")
    rows = [["Strategy", "Return", "Max drawdown"]] + [
        [lab, pct(gfc(k), 1), pct(gfc(k, "max_dd"), 1)]
        for k, lab in [("HRP", "HRP (unlevered)"), ("Equal weight", "Equal weight"),
                       ("60/40", "60/40"), ("SPY", "S&P 500 (SPY)")]]
    P.table("2008 crisis, S&P 500 peak to trough (Oct 2007–Mar 2009)", rows, [1.45, 0.75, 0.95])

    P.heading("IV. Dashboard and Limitations")
    P.text("Our Streamlit dashboard reruns every comparison on any subset of assets, including the 200-stock "
           "sample, and produces a plain-language report. One script reproduces all results, and 14 unit "
           "tests cover the method. The results have survivorship bias, currency returns exclude carry, and "
           "200-stock returns exclude dividends. We have not yet run the usability study. The full report "
           "contains every test and figure.")

    P.references([
        "M. López de Prado, “Building diversified portfolios that outperform out of sample,” "
        "J. Portfolio Management, vol. 42, no. 4, pp. 59–69, 2016.",
        "D. G. Baur and B. M. Lucey, “Is gold a hedge or a safe haven? An analysis of stocks, bonds and "
        "gold,” Financial Review, vol. 45, no. 2, pp. 217–229, 2010.",
        "M. Kritzman, Y. Li, S. Page and R. Rigobon, “Principal components as a measure of systemic "
        "risk,” J. Portfolio Management, vol. 37, no. 4, pp. 112–126, 2011.",
        "D. N. Politis and J. P. Romano, “The stationary bootstrap,” J. American Statistical "
        "Association, vol. 89, no. 428, pp. 1303–1313, 1994.",
        "R. Aroussi, “yfinance: Yahoo! Finance market data downloader.” [Online]. Available: "
        "https://github.com/ranaroussi/yfinance",
        "C. Nugent, “S&P 500 stock data,” Kaggle, 2018. [Online]. Available: "
        "https://www.kaggle.com/datasets/camnugent/sandp500",
    ])

    return P


pdf, moved = layout(build, OUT.parent / "docs" / "HRP_Explorer_One_Page_Overview.docx")
print(pdf, "tables moved to next column:", moved or "none")
