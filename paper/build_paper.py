"""Build the research paper (IEEE conference format).

Writes docs/HRP_Explorer_Research_Paper.docx and .pdf. The prose is the authors' edited wording, with every
number checked against results/ (scripts/run_all.py) and results/tables/40_sharpe_significance.csv
(paper/significance.py). Tables and figures are generated from those files through paper/paper_numbers.py.

Run from the project root:  .venv/bin/python paper/build_report.py
"""

from pathlib import Path

from ieee import layout, Paper, num, pct
from paper_numbers import FIGURES, corr_trend_figure, load, sharpe_drawdown_figure, significance

OUT = Path(__file__).resolve().parent
N = load()
SIG, XS = significance()
eq, ma, s200 = N.eq, N.ma, N.stocks200
gfc = lambda strat, col="return": N.stress("2008 GFC (peak-trough)", strat)[col]
tail = N.tail
first, last = N.stocks200_span
EQ, MA, S2 = "Equities only", "Multi-asset (2007+)", "200 stocks"


def build(breaks):
    P = Paper(break_before=breaks)
    P.title_block("HRP Explorer: Hierarchical Risk Parity Across Asset Classes",
                  "Research Paper", "Bhavisha Alwani", "Rutgers University", size=20)
    P.columns(2)

    # ======================================================================== abstract
    P.abstract(
        "Hierarchical Risk Parity (HRP) builds a portfolio by putting correlated assets in a tree instead of "
        "inverting a covariance matrix. We asked if HRP still beats simple allocations when the portfolio "
        "includes more than just stocks. We used 43 assets in seven classes (stocks, equity ETFs, REITs, "
        "bonds, commodities, currencies and crypto) between 2005 and 2026 and a 200-stock sample from 2013 "
        "to 2018. In walk-forward backtests with costs, HRP had smaller drawdowns among stocks (−43% versus "
        "−60% for equal weight), but its higher Sharpe ratio was not statistically significant. Across asset "
        "classes HRP became a low-volatility bond-and-currency portfolio that trailed equal weight and 60/40. "
        "We also found that most of the 2008 “outliers” look like ordinary days once returns are scaled "
        "by recent volatility, and that only Treasuries, the yen and the dollar consistently rose when stocks "
        "crashed. A dashboard lets readers rerun every comparison.",
        "portfolio optimization, hierarchical clustering, risk parity, financial crisis, outlier detection")

    # ======================================================================== I. Introduction
    P.heading("I. Introduction")
    P.text("Mean-variance optimization [1] is known to be unstable. Small errors in the estimated covariance "
           "matrix can lead to concentrated weights, and simply holding every asset in equal amounts is hard "
           "to beat out of sample [2]. HRP [3] gets around this by never inverting the matrix. HRP groups "
           "assets by correlation, places similar assets next to each other and then splits capital from the "
           "top of the tree down, giving each group less weight the riskier it is. In a first pilot we reproduced "
           "HRP on four US stocks. For this report we widened that pilot to many asset classes and asked four "
           "questions:")
    P.bullets([[("RQ1 ", "b"), "Do correlation clusters stay stable over time and through a crisis?"],
               [("RQ2 ", "b"), "How does HRP divide capital within and across clusters and asset classes?"],
               [("RQ3 ", "b"), "Does HRP beat equal weight, inverse variance, minimum variance and 60/40 "
                               "out of sample, after costs, and is the difference significant?"],
               [("RQ4 ", "b"), "Which assets complement equities, and what did the 2008 crisis look like "
                               "once its outliers are put in context?"]])
    P.text("The project adds four things to that pilot: a cleaned dataset of 43 assets over 22 years with every "
           "repair documented, walk-forward backtests on three universes with bootstrap significance tests, a "
           "look at the 2008 outliers using volatility-adjusted scores and an open dashboard. Table I shows "
           "how the pilot was extended and where each extension is covered.")
    P.table("Extensions to the pilot",
            [["Extension", "What we added", "Section"],
             ["Crypto", "6 coins on the NYSE calendar; a 2018+ crypto universe", "III, V-E"],
             ["Forex", "6 currencies and the dollar index, one quote convention", "III, V-B"],
             ["Complementary assets", "Crash-day tail betas, yearly and rolling correlations", "V-B"],
             ["Wider portfolio", "4 → 43 assets in 7 classes; 200 stocks; ablation", "III, V-D"],
             ["2008 outliers", "Volatility-adjusted outliers, regimes, clusters, strategies", "V-C"]],
            [1.0, 1.9, 0.6], align=["l", "l", "c"])

    # ======================================================================== II. Related work
    P.heading("II. Related Work")
    P.text("López de Prado [3] introduced HRP and showed on simulated data that HRP had lower out-of-sample "
           "variance than the critical-line algorithm. We use equal weight as our main benchmark because "
           "DeMiguel et al. [2] found that none of 14 optimized models consistently beat the 1/N portfolio. "
           "Equal risk contribution portfolios [4] are the usual risk-parity alternative, and HRP aims for a "
           "similar result without solving an optimization. Baur and Lucey [5] separate a hedge, which is "
           "uncorrelated with stocks on average, from a safe haven, which gains on crash days; we run their "
           "regression on every asset. The absorption ratio [6] measures how tightly markets move together. We "
           "also borrow standard tools: Ledoit–Wolf shrinkage [7] for covariance estimates, RiskMetrics EWMA "
           "[8] for the volatility forecasts in our outlier test, the adjusted Rand index [9] for cluster "
           "change and the stationary bootstrap [10] for confidence intervals on autocorrelated returns.")

    # ======================================================================== III. Data
    P.heading("III. Data")
    P.text("Daily adjusted closes for 43 assets come from Yahoo Finance [11], 5,516 NYSE trading days from "
           "3 Jan 2005 to 4 Dec 2026 (Table II). The VIX is kept as a stress indicator but is not traded. "
           "Short-term Treasuries (SHY) are the cash and financing rate, not a risky asset.")
    P.table("Asset universe",
            [["Class", "Assets", "From"],
             ["Single stocks", "MSFT, IBM, SBUX, AAPL, JPM, BAC, C, GS, XOM, JNJ, PG, WMT", "2005"],
             ["Equity ETFs", "SPY, QQQ, IWM, EFA, EEM, XLF, XLU", "2005"],
             ["Real estate", "VNQ", "2005"],
             ["Bonds", "TLT, IEF, TIP, LQD, HYG", "2005–07"],
             ["Commodities", "GLD, SLV, USO, DBC", "2005–06"],
             ["Currencies", "EUR, GBP, AUD, JPY, CHF, CAD, dollar index", "2005–06"],
             ["Crypto", "BTC, ETH, XRP, ADA, DOGE, SOL", "2014–20"]],
            [0.8, 2.1, 0.6], align=["l", "l", "c"])
    P.text(("Cleaning. ", "b"),
           "Every asset is aligned to NYSE days using the last price on or before each date, so crypto weekend "
           "moves fold into Monday. Yen, franc and Canadian dollar quotes are inverted so that a positive "
           "return always means the foreign currency gained. Three problems would have changed the results. "
           "EUR and JPY are missing for 10 days in August 2008, just before Lehman, which removed both from "
           "every crisis window; we fill them by log-linear interpolation. Seven FX spikes that reversed the "
           "next day are repaired with a robust MAD rule. SHY, with 1.5% volatility, took about 80% of HRP’s "
           "weight in a first run, so we moved it out of the risky universe.")
    P.text(("200-stock sample. ", "b"),
           "To test HRP on a wider equity universe we use the Kaggle S&P 500 dataset [12], which contains our "
           "12 single stocks plus 188 additional stocks chosen at random from tickers with complete "
           "closing prices between February 2013 and February 2018, making 200 stocks in total. The dataset "
           "represents price returns only, excluding dividends, and the time span does not contain a major "
           "market crash, so we consider it a robustness check.")

    # ======================================================================== IV. Methods
    P.heading("IV. Methods")
    P.text(("HRP. ", "b"),
           "HRP turns each correlation ρ into a distance d = √((1−ρ)/2) and builds a tree using "
           "single-linkage clustering; we test average, complete and Ward linkage as alternatives. HRP then "
           "reorders the covariance matrix to follow the tree’s leaves and splits capital from the top down. "
           "At each split, HRP gives the two halves weights that are inversely proportional to the variance of "
           "each half’s own inverse-variance sub-portfolio.")
    P.text(("Benchmarks. ", "b"),
           "Benchmarks include equal weight (EW), inverse variance (IVP), long-only minimum variance (MV), a "
           "static 60/40 mix of SPY and IEF and buy-and-hold SPY.")
    P.text(("Walk-forward backtest. ", "b"),
           "At each month end the allocator sees only the trailing 252 trading days and new weights apply from "
           "the next day. Weights drift with prices between rebalances, trades cost 10 basis points of one-way "
           "turnover and an asset becomes eligible once it has a full window. A unit test confirms that "
           "changing future returns cannot change past weights. The 200-stock test uses 126 days and quarterly "
           "rebalancing, the dashboard’s defaults.")
    P.text(("Metrics. ", "b"),
           "Following the dashboard, we call annualized mean return divided by annualized volatility the "
           "“Sharpe” ratio. That version ignores the cash rate, which flatters low-volatility portfolios, so "
           "we also report the excess Sharpe ratio over SHY. Maximum drawdown is the largest fall from a "
           "previous peak and turnover is the yearly sum of one-way trades as a fraction of the portfolio.")
    P.text(("Significance. ", "b"),
           "For each universe we bootstrap the difference in excess Sharpe between HRP and each benchmark and "
           "report a 95% interval and a two-sided p-value. We use a stationary block bootstrap [10] (mean block "
           "21 days, 2,000 resamples) because resampling single days would break up the volatility clustering "
           "in daily returns.")
    P.text(("Equal-risk comparison. ", "b"),
           "Risk-based portfolios run at about 5% volatility and EW at about 11%, so we also scale every "
           "strategy to 10% ex-ante volatility (at most 3× leverage, financed at SHY).")
    P.text(("Outliers and tails. ", "b"),
           "The static z-score from the pilot divides each return by its full-sample standard deviation. The "
           "volatility-adjusted z-score divides by the previous day’s EWMA forecast (λ = 0.94) [8], so it "
           "only flags moves that were surprising given recent conditions. Tail beta follows [5]: rᵢ = a + "
           "b·r_SPY + c·r_SPY·1[SPY in its worst 5%], with tail beta b + c. A safe haven has a negative tail "
           "beta and a positive mean return on SPY’s worst 1% of days.")
    P.text(("Regimes and stability. ", "b"),
           "We track average pairwise correlation and the absorption ratio [6] on 63-day windows and the "
           "adjusted Rand index (ARI) [9] between consecutive monthly six-cluster cuts of the tree.")

    # ======================================================================== V. Results
    P.heading("V. Results")
    P.subheading("A. Every asset class is fat-tailed")
    P.text("Median annual volatility ranges from 7.6% for bonds and 9.3% for currencies to 21.8% for equity "
           "ETFs and 116% for crypto, 4–5× the volatility of equities. Every class has more 3σ days than a "
           "Normal model predicts (4.6× for currencies, 6.1× for equity ETFs) and Student-t fits to SPY, the "
           "banks and BTC have only 2–2.5 degrees of freedom. Risk-based methods allocate mostly by "
           "volatility, so these gaps explain much of what follows.")

    P.subheading("B. Complementary assets (RQ4)")

    def trow(a, label, role):
        t = tail.loc[a]
        return [label, num(t.corr_all), num(t.beta_tail), pct(t.mean_on_worst_1pct, 1, sign=True),
                pct(t.hit_rate_worst_1pct), role]

    P.table("Behaviour on the S&P 500’s worst 1% of days",
            [["Asset", "ρ", "Tail β", "Mean", "Up", "Role"],
             trow("TLT", "Long Treasuries", "safe haven"), trow("JPY", "Yen", "safe haven"),
             trow("DXY", "Dollar index", "safe haven"), trow("GLD", "Gold", "diversifier"),
             trow("AUD", "Aus. dollar", "risk-on"), trow("HYG", "High yield", "equity-like"),
             trow("BTC", "Bitcoin", "amplifier"), trow("ETH", "Ether", "amplifier")],
            [0.9, 0.45, 0.45, 0.5, 0.4, 0.8], align=["l", "c", "c", "c", "c", "l"])
    P.text("Only Treasuries, the yen and the dollar were safe havens (Table III): long Treasuries rose on 77% "
           "of the worst days. Gold rose on only 52%, so gold diversifies but does not reliably protect. "
           "High-yield bonds behave like stocks. Crypto looks like a diversifier on average but is not one "
           "when it matters: bitcoin’s correlation with SPY is only 0.23, yet its beta on crash days is 1.19.")
    fig_trend = corr_trend_figure(OUT / "fig_corr_trend.png")
    P.figure(fig_trend, "Calendar-year correlation with SPY. The yen and Treasuries hedged stocks in "
                        "2007–10; Treasuries stopped hedging in 2022; bitcoin became a risk asset after 2020.")
    P.text("These relationships change over time (Fig. 1). The Treasury–stock correlation was between −0.2 "
           "and −0.7 every year from 2007 to 2020. It weakened to −0.14 in 2021 and turned positive in 2022 "
           "(+0.08), when stocks and bonds fell together. The yen only hedged equities in the crisis years "
           "(−0.62 in 2007), and the Australian dollar was a risk asset then (+0.71 in 2008). Bitcoin went "
           "from about zero before 2020 to +0.56 in 2022, although the number moves around a lot from year "
           "to year.")

    P.subheading("C. The 2008 crisis in depth (RQ1, RQ4)")
    P.text(("Outlier counts. ", "b"),
           "With the pilot’s static z-score, 2008 has 898 asset-days beyond 3σ and 2008–09 hold 46% of all "
           "flags in 22 years (Fig. 2). With the volatility-adjusted score, 2008 has 145 flags, similar to "
           "2007, 2018 or 2020, and 2008–09 hold 7.9%. Only 13.5% of 2008’s static flags are still flagged, "
           "so most of them were ordinary days for a market that was already in crisis. Tails are still fat "
           "after the adjustment (100–180 flags a year where about 25 would be expected), so high volatility "
           "explains when extreme days happen but not how large they are.")
    P.columns(1)
    P.figure(FIGURES / "09_outliers_by_year.png",
             "Asset-days beyond 3σ per year. Left: static z-score (pilot). Right: volatility-adjusted "
             "EWMA z-score. Colors show asset classes.", width=5.7)
    P.columns(2)
    P.text(("Biggest surprises. ", "b"),
           "Ranked by how many assets broke 3σ on the volatility-adjusted score, the biggest surprise of "
           "2005–2009 occurred on 27 February 2007 (24 assets, VIX 18), 19 months before Lehman. The next "
           "surprises were the failed TARP vote and the Lehman bankruptcy (12 assets each) and the October "
           "2008 bank recapitalization (11 assets). Half of the largest static-outlier days were rallies driven "
           "by policy announcements. On each of those days, Treasuries and the yen moved in the opposite "
           "direction to stocks.")
    P.text(("Across asset classes. ", "b"),
           "From the S&P 500 peak on 9 October 2007 to its trough on 9 March 2009, Citigroup lost 97.7%, SPY "
           "lost 54.8% and oil lost 52.8%. Over the same period, long Treasuries gained 24.9%, gold gained "
           "24.9% and the yen gained 18.6%. Walmart was the only stock in the sample that rose.")
    P.text(("Correlations. ", "b"),
           "The average correlation among equities rose from 0.41 before the crisis to 0.66 between September "
           "and December 2008, and the absorption ratio rose from 31% to 48%. Across the whole universe, the "
           "average correlation stayed near 0.3 because bonds, gold, the yen and the dollar moved against "
           "stocks. Diversification broke down within equities but remained intact across asset classes.")
    P.text(("Cluster changes (RQ1). ", "b"),
           "Before the crisis the tree split into bonds and the yen, equities, and other currencies with "
           "commodities. During the crisis the Australian dollar, which had a correlation of +0.72 with SPY, "
           "moved into the equity cluster as the carry trade unwound. The yen, with a correlation of −0.55, "
           "stayed with Treasuries (Fig. 3). Single-linkage clusters were the least stable during the crisis "
           "(ARI 0.71 compared with 0.91 in calm 2013–2019), while average-linkage clusters stayed at 0.87.")
    P.columns(1)
    P.figure(FIGURES / "15_gfc_dendrograms.png",
             "Average-linkage trees before (Oct 2006–Oct 2007), during (Oct 2007–Mar 2009) and after "
             "(Mar 2009–Dec 2010) the crisis. Labels are colored by asset class.", width=6.2)
    P.columns(2)
    P.text(("Effect of outliers on HRP. ", "b"),
           "When we re-estimated HRP’s 2008 weights using returns winsorized at ±3σ, the weights changed by "
           "only 5.3% (one-way). Because HRP never inverts the full covariance matrix, a few extreme days have "
           "little effect on the weights.")
    P.text(("Strategies through the crisis. ", "b"),
           "Unlevered HRP lost 8.2% over the crisis, compared with 32.2% for equal weight and 54.8% for the "
           "S&P 500 (Table IV, Fig. 4). HRP cut stocks from 23% of capital at the end of September 2008 to 8% "
           "a month later, using only the trailing window. When both portfolios are scaled to 10% volatility, "
           "the advantage disappears: HRP’s maximum drawdown was −32% compared with −23% for equal weight, "
           "because HRP’s leveraged bond-and-currency book was hit by the AUD and GBP crash.")
    rows = [["Strategy", "Return", "Max DD"]]
    for k, lab in [("HRP", "HRP"), ("Inverse variance", "Inverse variance"), ("Min variance", "Min variance"),
                   ("Equal weight", "Equal weight"), ("60/40", "60/40"), ("SPY", "S&P 500 (SPY)"),
                   ("HRP (10% vol)", "HRP, 10% volatility"), ("Equal weight (10% vol)", "Equal weight, 10% volatility")]:
        rows.append([lab, pct(gfc(k), 1), pct(gfc(k, "max_dd"), 1)])
    P.table("Multi-asset portfolios, Oct 2007–Mar 2009", rows, [1.7, 0.7, 0.7])
    P.columns(1)
    P.figure(FIGURES / "24_gfc_strategies.png",
             "Growth of $1 from October 2007 for each strategy (left) and HRP’s weights by asset class "
             "(right). Shading marks the crisis.", width=6.4)
    P.columns(2)

    P.subheading("D. Walk-forward performance (RQ2, RQ3)")
    P.text("Table V lists the Sharpe ratio, which is the mean return divided by volatility, the excess Sharpe "
           "over cash (Exc.), volatility, maximum drawdown (MDD) and yearly turnover.")

    def mrow(t, uni, k):
        return [k, num(t.loc[k, "Sharpe"]), num(XS[(uni, k)]), pct(t.loc[k, "Volatility"], 1),
                pct(t.loc[k, "Max drawdown"]), num(t.loc[k, "Turnover / yr"])]

    P.text(("Equities. ", "b"),
           "In the 18-asset equity universe, HRP’s maximum drawdown was −43% compared with −60% for equal "
           "weight, and HRP had the highest Sharpe ratio (0.73 compared with 0.63; Table V, Fig. 5). However, "
           "the Sharpe difference is not significant. The excess-Sharpe difference is +0.07, with a 95% "
           "confidence interval of −0.04 to +0.19 (p = 0.21; Table VI). Even 20 years of daily data are not "
           "enough to separate Sharpe ratios that close together.")
    P.text(("Multi-asset. ", "b"),
           "On average, 44% of HRP’s capital sits in bonds and 36% in currencies, whose spot returns are close "
           "to zero without carry. HRP’s excess Sharpe is 0.24 against 0.53 for EW and 0.57 for 60/40. These "
           "gaps are borderline significant (p = 0.07 and p = 0.07). Removing currencies lifts HRP’s Sharpe "
           "to 0.87, the best in the ablation; removing bonds cuts it to 0.42. At equal volatility, 2022 was "
           "HRP’s worst year. HRP lost 29% against 17% for EW, because bonds and foreign currencies fell "
           "together against a rising dollar.")
    P.text(("200 stocks. ", "b"),
           "HRP had lower volatility (11.4% against 12.7%) and a smaller drawdown, but $100 grew to $161 "
           "against $175 for EW. The Sharpe difference (−0.06, p = 0.51) is well within noise. In a calm, "
           "rising market there was not much risk for HRP to avoid.")
    rows = [["Strategy", "Sharpe", "Exc.", "Vol", "MDD", "Turn."],
            ["Equities only (18 assets), 2006–2026", "", "", "", "", ""]]
    rows += [mrow(eq, EQ, k) for k in ["HRP", "Equal weight", "Inverse variance", "Min variance"]]
    rows += [["Multi-asset (29 assets), 2006–2026", "", "", "", "", ""]]
    rows += [mrow(ma, MA, k) for k in ["HRP", "Equal weight", "Inverse variance", "Min variance", "60/40"]]
    rows += [[f"200 stocks, {first:%b %Y}–{last:%b %Y}", "", "", "", "", ""]]
    rows += [mrow(s200, S2, k) for k in ["HRP", "Equal weight", "Inverse variance"]]
    P.table("Walk-forward results after 10 bp costs", rows, [1.2, 0.5, 0.42, 0.48, 0.45, 0.45],
            bold_rows=(1, 6, 12))
    fig = sharpe_drawdown_figure(OUT / "fig_sharpe_drawdown.png")
    P.figure(fig, "Sharpe ratio and maximum drawdown for HRP, equal weight and inverse variance in the "
                  "three universes.")
    rows = [["Universe", "Benchmark", "Δ", "95% CI", "p"]]
    for _, r in SIG.iterrows():
        rows.append([{"Equities only": "Equities", "Multi-asset (2007+)": "Multi-asset",
                      "200 stocks": "200 stocks"}[r.universe], r.benchmark,
                     num(r.diff_excess_sharpe, sign=True), f"[{num(r.ci_low)}, {num(r.ci_high)}]",
                     "<0.01" if r.p_value < 0.01 else f"{r.p_value:.2f}"])
    P.table("HRP minus benchmark, excess Sharpe ratio (block bootstrap)", rows,
            [0.72, 0.92, 0.46, 0.9, 0.5], align=["l", "l", "c", "c", "c"])
    P.text("Table VI reports Δ, the difference in excess Sharpe, for every pair. Only one difference is "
           "significant at 5%: HRP beats minimum variance in the multi-asset universe, where minimum variance "
           "piles into a handful of bonds. None of the other gaps in Table V is large enough to rule out "
           "chance.")

    P.subheading("E. Crypto (RQ2)")
    P.text("Under equal weight, crypto is 8.7% of capital but 37.5% of portfolio risk. HRP puts the coins in "
           "their own branch of the tree and gives them 0.4% of capital and 1.1% of risk. The six coins behave "
           "almost like one risk factor (average correlation 0.54 since 2021). Crypto lifted EW’s Sharpe from "
           "0.88 to 1.00 in 2018–2026, almost entirely because of one bull run. For HRP the change was only "
           "+0.02.")

    P.subheading("F. Sensitivity and cluster stability (RQ1)")
    P.text("Weekly rebalancing hurts every method: with a 63-day window HRP turns over 6.4× a year and HRP’s "
           "Sharpe falls to 0.49. Quarterly rebalancing matches or beats monthly at about half the turnover. "
           "Longer windows did not raise HRP’s Sharpe, but they made HRP’s clusters steadier, with the "
           "month-to-month ARI rising from 0.69 with 63 days to 0.89 with 252. Single linkage beats average, "
           "complete and Ward, and Ledoit–Wolf shrinkage helps every linkage. HRP is also the method most "
           "sensitive to costs. HRP’s Sharpe falls from 0.67 at zero cost to 0.53 at 50 basis points, and "
           "inverse variance overtakes HRP from 10 basis points on.")

    # ======================================================================== VI. Dashboard
    P.heading("VI. Interactive Dashboard")
    P.text("We built a Streamlit dashboard so that every comparison in this report can be rerun. Users choose "
           "assets and a date range, compare strategies with or without volatility matching, inspect the 2008 "
           "timeline, outliers and clusters, and rank complementary assets. A 200-stock view runs the same "
           "comparison on any subset of the sample and produces a plain-language report and downloadable "
           "allocations. We designed a usability study (four tasks, 5–8 participants, measuring accuracy, time "
           "and a clarity rating per view) but have not yet run it.")

    # ======================================================================== VII. Discussion
    P.heading("VII. Discussion")
    P.text("A few lessons came out of this project. Correlation measured over all days overstates how well "
           "crypto, gold, high yield and the Australian dollar diversify a stock portfolio. Crash-day tail beta "
           "and hit rate did a better job of picking out the assets that actually protected investors.")
    P.text("The 900 or so 2008 outliers were not data errors. They came from a period of high volatility, and a "
           "volatility-adjusted rule separates the few genuine breaks from the rest. Deleting them would have "
           "thrown away the most informative part of the sample.")
    P.text("HRP manages risk well but has no view on returns. HRP lowered volatility and crisis losses in every "
           "universe, but it cannot tell which low-risk assets are worth holding, so across asset classes the "
           "choice of universe mattered more than the clustering. Finally, every risk-based method we tested "
           "relies on bonds offsetting stocks. That held from 2007 to 2020 but failed in 2022, and it is "
           "probably the biggest risk for anyone using HRP across asset classes.")

    # ======================================================================== VIII. Limitations
    P.heading("VIII. Threats to Validity and Future Work")
    P.text("Our results have several limits. Every stock and coin we chose survived to 2026, and the 200-stock "
           "sample only includes tickers with complete data, so both samples carry survivorship bias. Currency "
           "returns are spot only, without carry, the 200-stock returns leave out dividends and we assume "
           "leverage costs the SHY rate with no extra spread. Crypto, FX and some ETF prices close at different "
           "times from the NYSE, which pushes daily correlations toward zero.")
    P.text("We also tested many windows, linkages and estimators. The main settings were fixed in the pilot, "
           "but each extra setting gave us another chance to find a lucky result. Also, history is only one "
           "path, and we have not yet carried out the usability study. With more time, we would add FX carry. We would also try a covariance estimate that reacts when the "
           "stock–bond correlation changes. Additionally, we would extend the significance tests to cover "
           "drawdowns. Finally, we would run the user study.")

    # ======================================================================== IX. Conclusion
    P.heading("IX. Conclusion")
    P.bullets([
        [("RQ1. ", "b"), "Clusters stay fairly stable when a 252-day window is used (ARI 0.89). However, "
         "single linkage changed during the 2008 crisis, when the Australian dollar moved with the stocks."],
        [("RQ2. ", "b"), "Across asset classes, HRP places about 80% of capital in bonds and currencies. HRP "
         "also assigns about 1% of portfolio risk to crypto, compared with 38% when weights are equal."],
        [("RQ3. ", "b"), "HRP consistently reduced volatility and drawdowns. However, none of HRP’s Sharpe "
         "gains over equal weight were statistically significant, and across asset classes HRP performed "
         "worse."],
        [("RQ4. ", "b"), "Only Treasuries, the yen and the dollar shielded investors during crashes. The "
         "Treasury hedge stopped working in 2022. Most of the 2008 outliers were ordinary days in a year of "
         "very high volatility."]])

    P.references([
        "H. Markowitz, “Portfolio selection,” J. Finance, vol. 7, no. 1, pp. 77–91, 1952.",
        "V. DeMiguel, L. Garlappi and R. Uppal, “Optimal versus naive diversification: How inefficient is "
        "the 1/N portfolio strategy?” Rev. Financial Studies, vol. 22, no. 5, pp. 1915–1953, 2009.",
        "M. López de Prado, “Building diversified portfolios that outperform out of sample,” "
        "J. Portfolio Management, vol. 42, no. 4, pp. 59–69, 2016.",
        "S. Maillard, T. Roncalli and J. Teïletche, “The properties of equally weighted risk "
        "contribution portfolios,” J. Portfolio Management, vol. 36, no. 4, pp. 60–70, 2010.",
        "D. G. Baur and B. M. Lucey, “Is gold a hedge or a safe haven? An analysis of stocks, bonds and "
        "gold,” Financial Review, vol. 45, no. 2, pp. 217–229, 2010.",
        "M. Kritzman, Y. Li, S. Page and R. Rigobon, “Principal components as a measure of systemic "
        "risk,” J. Portfolio Management, vol. 37, no. 4, pp. 112–126, 2011.",
        "O. Ledoit and M. Wolf, “A well-conditioned estimator for large-dimensional covariance "
        "matrices,” J. Multivariate Analysis, vol. 88, no. 2, pp. 365–411, 2004.",
        "J.P. Morgan/Reuters, RiskMetrics—Technical Document, 4th ed., New York, 1996.",
        "L. Hubert and P. Arabie, “Comparing partitions,” J. Classification, vol. 2, pp. 193–218, 1985.",
        "D. N. Politis and J. P. Romano, “The stationary bootstrap,” J. American Statistical "
        "Association, vol. 89, no. 428, pp. 1303–1313, 1994.",
        "R. Aroussi, “yfinance: Yahoo! Finance market data downloader.” [Online]. Available: "
        "https://github.com/ranaroussi/yfinance",
        "C. Nugent, “S&P 500 stock data,” Kaggle, 2018. [Online]. Available: "
        "https://www.kaggle.com/datasets/camnugent/sandp500",
    ])

    return P


pdf, moved = layout(build, OUT.parent / "docs" / "HRP_Explorer_Research_Paper.docx")
print(pdf, "tables moved to next column:", moved or "none")
