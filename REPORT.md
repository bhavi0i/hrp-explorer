# Hierarchical Risk Parity Across Asset Classes

**Bhavisha Alwani**

All numbers below come from `python scripts/run_all.py`. Figures are in `results/figures/`, tables in `results/tables/`, and the
numbers quoted in the text are in `results/summary.json`. Data run from 3 Jan 2005 to 4 Dec 2026.

---

## 0. Key findings

1. **Hedges are regime-dependent.** Over 2005–2026, long Treasuries (TLT, IEF) and the Japanese yen were the only consistent
   *safe havens*. They rose on 77 % and 75 % of the S&P 500's worst 1 % of days. The stock–bond hedge weakened in 2021 and flipped in 2022. SPY–TLT
   correlation went from −0.48 in 2020 to +0.08 in 2022 and has stayed positive since. The yen hedged equities only in 2007–2010
   (correlation −0.6 in 2007–08) and has been close to zero since 2011.
2. **Crypto diversifies in calm markets but not in crashes.** Bitcoin's full-sample correlation with SPY is only 0.23. Its beta on
   the market's worst 5 % of days, however, is 1.19, and Ether's is 1.74. BTC–SPY correlation rose from about 0 before 2020 to
   between 0.15 and 0.56 since, peaking in 2022. In an equal-weight portfolio, crypto is 9 % of capital but **37.5 % of risk**. HRP gives it 0.4 % of capital
   and about 1 % of risk.
3. **Most of 2008's "outliers" were ordinary days in a high-volatility regime.** With a static (full-sample) z-score, 46 % of all
   |z| > 3 asset-days in 22 years fall in 2008–09. Scaling each return by the prior day's EWMA volatility forecast drops that
   share to 7.9 %, and only **13.5 %** of 2008's static flags survive the adjustment. 2008 then looks like 2007, 2018 or 2020.
   The largest *surprise* of the period came on 27 Feb 2007, when 24 assets broke 3σ at once with the VIX at 18. That was 19
   months before Lehman.
4. **In 2008, correlations rose but did not "go to 1".** Average correlation among equities rose from 0.41 before the crisis to
   0.66 in Sep–Dec 2008. Across the full multi-asset universe it stayed around 0.3, because bonds, gold, the yen and the dollar
   moved *against* equities. Clusters changed in a telling way. AUD joined the equity cluster (AUD–SPY correlation 0.72, the
   carry-trade unwind), while the yen stayed in the Treasury cluster (JPY–SPY −0.55). Oil joined equities only in the
   2009–10 recovery.
5. **Unlevered, HRP limits the damage of a crisis, but much of that comes from simply running at lower risk.** From the 2007
   peak to the 2009 trough, multi-asset HRP lost 8 % (max drawdown −15 %). Equal weight lost 32 %, 60/40 lost 32 % and the
   S&P 500 lost 55 %. HRP automatically cut stocks from 23 % to 8 % of capital in October 2008. At matched 10 % volatility
   the picture is mixed. In the GFC HRP drew down more than equal weight (−32 % vs −23 %), in COVID-2020 less (−27 % vs
   −33 %), and in 2022 more (−29 % vs −17 %).
6. **Whether HRP wins depends on the universe.** It beats equal weight, inverse-variance and min-variance on Sharpe and
   drawdown in **equities-only** universes (Sharpe 0.73 vs 0.63; max drawdown −43 % vs −60 %), where correlations are high and
   the clustering has structure to exploit. The drawdown cut is large, but the Sharpe gap is not statistically
   significant (block bootstrap p = 0.21, section 4.4). In the **cross-asset** universe it does not beat equal weight or 60/40 on Sharpe.
   Low-volatility FX (zero expected return without carry) and bonds absorb about 80 % of capital. The 2022 bond–equity
   correlation flip then hit it at full force: at 10 % volatility, HRP drew down 29 % in 2022 vs 17 % for equal weight.
7. **Design choices matter.** HRP's single-linkage tree has 4× the turnover of inverse variance (1.3× vs 0.3× per year). Costs
   therefore erode its edge, and weekly rebalancing is clearly worse. Clusters are stable month-to-month with a 252-day window
   (adjusted Rand index 0.89) but much less so with 63 days (0.69). Single-linkage clusters were noticeably less stable during
   the GFC (0.71 vs 0.91 in calm 2013–19).

---

## 1. Scope

The project started as a 4-stock HRP pilot and grew into a multi-asset study:

| Extension | What it adds | Section |
|---|---|---|
| Crypto | 6 coins (BTC, ETH, SOL, XRP, ADA, DOGE) on the NYSE calendar and a dedicated multi-asset + crypto universe (2018+). | 2, 4.2, 4.5 |
| Forex | EUR, GBP, AUD, JPY, CHF, CAD and the dollar index, with one quote convention ("USD value of the foreign currency"). | 2, 4.2, 4.3 |
| Complementary assets | Tail-dependence and safe-haven tests, calendar-year and rolling correlations, a ranking of complement stability, and cluster co-membership over 20 years. | 4.2, 4.6 |
| A more diverse portfolio | From 4 US stocks to 43 assets in 7 classes, with 4 nested universes, plus an ablation study of what each class adds. | 2, 4.4, 4.6 |
| The 2008 outliers | Static vs volatility-adjusted outliers, an event-annotated ranking of the worst days, Normal vs Student-t tails, correlation regimes and absorption ratio, dendrograms before, during and after, robustness of HRP to outliers, and strategy behaviour in the crisis. | 4.3 |

The original pilot reproduces exactly on the new pipeline. Full-window HRP weights for MSFT/IBM/SBUX/AAPL (Jan 2007–Mar 2016) are
23.9 / **38.3** / 18.9 / 18.9 %.

---

## 2. Data

**Source.** Yahoo Finance adjusted closes via `yfinance`, cached in `data/prices_raw.csv`, plus VIX as a stress indicator
(not traded).

| Class | Assets | History |
|---|---|---|
| Equity (single stocks) | MSFT, IBM, SBUX, AAPL (pilot); JPM, BAC, C, GS (banks, the 2008 epicentre); XOM; JNJ, PG, WMT (defensives) | 2005– |
| Equity ETF | SPY, QQQ, IWM, EFA (developed ex-US), EEM (emerging), XLF (financials), XLU (utilities) | 2005– |
| Real estate | VNQ | 2005– |
| Bonds | TLT (20y+), IEF (7–10y), TIP (inflation-linked), LQD (IG corporate), HYG (high yield, 2007–); SHY = cash | 2005– |
| Commodities | GLD, SLV, USO (oil futures), DBC (broad basket) | 2005–06– |
| FX | EUR, GBP, AUD, JPY, CHF, CAD, DXY | 2005– (AUD 2006–) |
| Crypto | BTC (2014–), ETH, XRP, ADA, DOGE (2017–), SOL (2020–) | 2014– |

**Size.** 5,516 NYSE trading days × 43 assets. That is about 237,000 price entries, or about 1.9 MB as float64, well above the
original estimate of 20–30 tickers × 1,250 days.

### 2.1 Cleaning decisions and the problems we found

| Issue | Decision |
|---|---|
| Mixed calendars. Crypto trades 7 days a week and FX observes different holidays. | Align every asset to NYSE trading days using the last price on or before each date. Crypto's weekend move is folded into Monday, which matches how a portfolio marked to market on NYSE days would see it. Gaps of up to 3 days are forward-filled. |
| FX quotes point both ways (`JPY=X` is yen per dollar, `EURUSD=X` is dollars per euro). | Invert JPY, CHF and CAD so that a positive return always means the foreign currency gained against the USD. |
| **EUR and JPY are missing from 6 to 25 Aug 2008** (10 days, right before Lehman). | Without a fix, both currencies drop out of *every* estimation window that covers the crisis. We first noticed this as the yen missing from the crisis dendrogram. Filled by log-linear interpolation and logged in `summary.json`. |
| FX bad ticks: a spike immediately reversed the next day (EUR ×4, JPY ×2, CHF ×1, all 2008–09). | Detected with a robust MAD rule plus the reversal condition. The spike-and-reversal is replaced by a 0 return followed by the true two-day return. |
| SHY (1–3y Treasuries, 1.5 % volatility) behaves like cash. | In a first run it took about 80 % of HRP and IVP weight. It is now excluded from risky universes and used as the cash and financing rate. |
| ETF closing prints are not synchronous with the index. | SPY's Yahoo close shows +14.5 % on 13 Oct 2008, while the S&P 500 index rose 11.6 %. ETFs then traded until 4:15 pm. This is real data, not an error, but it shows how asynchronous closes distort correlations, a known limitation of daily closes. |

---

## 3. Methods

**HRP** (`hrp/portfolio.py`). The steps follow López de Prado (2016):

1. Compute the correlation distance d = √((1−ρ)/2).
2. Run agglomerative clustering, using single linkage as in the paper and testing average, complete and Ward.
3. Quasi-diagonalise the covariance matrix by dendrogram leaf order.
4. Bisect recursively. Each half is weighted in inverse proportion to the variance of its own inverse-variance sub-portfolio.

**Benchmarks.** Equal weight (EW), inverse variance (IVP) and long-only minimum variance (the Markowitz optimiser HRP was designed
to beat), plus static 60/40 SPY/IEF and SPY buy-and-hold.

**Walk-forward backtest** (`hrp/backtest.py`):

* At the last trading day of each month the allocator sees only the trailing 252 days. The weights apply from the next day.
* Weights drift with prices between rebalances.
* Costs are 10 bp per unit of one-way turnover.
* An asset becomes eligible once it has a full window.
* A unit test confirms that changing future returns does not change past weights.

**Volatility-matched comparison.** Risk-based portfolios run at about 5 % volatility and EW at about 11 %, so raw returns are not
comparable. Each strategy is therefore also run at 10 % *ex-ante* volatility, using the trailing covariance at each rebalance,
capped at 3× leverage. The borrowed amount pays SHY's return.

**Outlier definitions** (`hrp/analysis.py`):

* *Static z* is the return minus the full-sample mean, divided by the full-sample SD. This was the pilot’s method.
* *EWMA z* is the return divided by yesterday's RiskMetrics volatility forecast (λ = 0.94), so it flags *surprises* given
  recent conditions.

**Tail dependence** follows Baur and Lucey (2010). It uses the regression rᵢ = a + b·r_SPY + c·(r_SPY·1[SPY in worst 5 %]),
with tail beta = b + c. Assets are classified as follows:

* *Safe haven*: tail beta < 0 and a positive mean return on SPY's worst 1 % of days.
* *Hedge*: correlation < 0.
* *Diversifier*: 0 ≤ ρ < 0.3.
* *Amplifier*: tail beta > 1.

**Regimes and stability.**

* Average pairwise correlation and the *absorption ratio*, the share of variance explained by PC1, on 63-day windows.
* The adjusted Rand index (ARI) between consecutive monthly 6-cluster cuts of the tree.

---

## 4. Results

### 4.1 Every asset class is fat-tailed

![vol and tails](results/figures/02_vol_and_tails.png)

| Class (median) | Annual volatility | Excess kurtosis | \|z\|>3 days vs Normal |
|---|---|---|---|
| Bonds | 7.6 % | 9.0 | 4.6× |
| FX | 9.3 % | 6.9 | 4.6× |
| Equity ETFs | 21.8 % | 14.4 | 6.1× |
| Commodities | 26.4 % | 7.6 | 5.2× |
| Single stocks | 29.2 % | 12.2 | 5.8× |
| Crypto | 115.7 % | 24.2 | 5.6× |

Crypto is 4–5× as volatile as equities (about 5× equity ETFs and 4× single stocks) and 12× as volatile as FX. That gap drives almost every allocation result below.
A fitted Student-t has 2–2.5 degrees of freedom for SPY, banks and BTC, and it predicts the empirical frequency of 3σ days
(about 1.7 %) far better than the Normal (0.27 %). See `11_normal_vs_t.csv`.

### 4.2 Cross-asset structure and complementary assets

![corr and dendrogram](results/figures/03_corr_dendrogram_crypto.png)

Since 2018 the single-linkage tree separates four blocks:

* *FX*: JPY, AUD, EUR and CHF, which split off first.
* *Crypto*: BTC and ETH (average within-crypto correlation 0.54 across six coins).
* *Metals*: gold and silver.
* *Equities and credit*: one large branch. Treasuries (TLT, IEF) hang off it through LQD, an example of single linkage's
  "chaining", in which one intermediate asset links two otherwise unrelated groups. XOM and oil form their own small energy
  pair.

![tail beta](results/figures/05_tail_beta.png)

**Who protects you when stocks crash?** Results on SPY's worst 1 % of days:

| Asset | ρ with SPY | Tail beta | Mean return | Share of days up | Role |
|---|---|---|---|---|---|
| TLT | −0.30 | −0.27 | +1.2 % | 77 % | safe haven |
| JPY | −0.16 | −0.14 | +0.7 % | 75 % | safe haven |
| IEF | −0.28 | −0.13 | +0.6 % | 77 % | safe haven |
| DXY (USD) | −0.18 | −0.07 | +0.4 % | 70 % | safe haven |
| GLD | 0.07 | 0.03 | +0.2 % | 52 % | diversifier, not a haven |
| CHF | 0.01 | 0.00 | 0.0 % | 39 % | diversifier |
| AUD | 0.30 | 0.25 | −1.5 % | 23 % | risk-on currency |
| HYG | 0.68 | 0.42 | −2.5 % | 0 % | equity-like ("bond" in name only) |
| BTC | 0.23 | **1.19** | −5.8 % | 32 % | amplifier |
| ETH | 0.31 | **1.74** | −8.5 % | 22 % | amplifier |
| C / BAC | 0.65 / 0.66 | 1.78 / 1.70 | −9.4 / −9.2 % | ≈0 % | amplifiers |

Three findings stand out. Gold is a *diversifier* on average but not a reliable crash hedge (it rose on only half of the worst
days). High-yield bonds behave like equities. Crypto looks uncorrelated in normal times and then falls harder than stocks in a
crash, which is the worst combination for a diversifier.

![yearly corr](results/figures/06_yearly_corr_with_spy.png)

**Trends in complementarity (calendar-year correlation with SPY):**

* **Stock–bond hedge.** TLT ran −0.2 to −0.7 every year from 2007 to 2020. It then went to −0.14 in 2021, +0.08 in 2022 and
  +0.06 to +0.15 for 2023–26. The 2022 inflation shock removed the most important diversifier in a 60/40 or risk-parity
  portfolio. Over 2022, SPY fell 24 % *and* TLT fell 31 %.
* **Yen.** It was strongly negative in the crisis years (2007 −0.62, 2008 −0.57, 2009–10 −0.3 to −0.4) and has been about 0
  since 2011.
* **AUD.** It was a risk-on currency through the crisis (+0.55 to +0.74 in 2007–10) and has been about 0 since 2011. Both
  FX relationships are crisis-era phenomena.
* **Bitcoin.** It went from about 0 (2015–19) to 0.43 (2020), 0.56 (2022) and about 0.4–0.5 (2024–26). As institutions
  adopted it, it moved closer to a high-beta tech asset.
* **Gold.** It drifts between −0.35 and +0.40 with no stable sign. The steadiest relationship it has is with the dollar (mean
  rolling ρ = −0.45, negative 99 % of the time).

![rolling pairs](results/figures/07_rolling_corr_pairs.png)

**Most reliable complements** are ranked by mean + ½·SD of the 6-month rolling correlation (`08_best_complements_*.csv`):

* **For SPY:** IEF and TLT (mean −0.26, negative 78–79 % of the time), then DXY, TIP and JPY.
* **For BTC:** the major currencies (DXY, AUD, CAD, GBP, JPY) and TLT, all with mean |ρ| < 0.1. BTC has *no* reliable negative
  partner.
* **For GLD:** the dollar (−0.45).
* **For TLT:** the banks (JPM, BAC, XLF ≈ −0.31). Bank stocks gain when rates rise, and Treasury prices fall.

### 4.3 The 2008 Global Financial Crisis in depth

#### a) Outliers: static vs volatility-adjusted

![outliers by year](results/figures/09_outliers_by_year.png)

With static z-scores (the pilot’s method), 2008 has **898** asset-days beyond 3σ and 2009 has 462, which is 46 % of all flags
over 22 years. That mostly shows that 2008 *had higher volatility*. With the volatility-adjusted EWMA z-score, 2008 has **145**
flags. That is similar to 2007 (135), 2017 (134), 2018 (158) and 2020 (184), and 2008–09 hold only 7.9 % of all flags. Only
**13.5 %** of the static 2008 flags are still outliers once you condition on the volatility of the preceding days. The other
86.5 % were "normal" days for a market already in crisis.

Tails stay fat even after the adjustment. Across 37 non-crypto assets we would expect about 25 flagged asset-days per year under
a Normal model, and we see 100–180. Volatility clustering explains the *timing* of extreme days but not their *size*.

**The most extreme days of the crisis, static z**, ranked by the number of assets (out of 37) beyond 3σ:

| Date | Assets | SPY | XLF | TLT | JPY | VIX | Event |
|---|---|---|---|---|---|---|---|
| 2008-12-01 | 28 | −8.9 % | −16.7 % | +3.8 % | +2.5 % | 68.5 | NBER declares recession |
| 2008-10-13 | 28 | +14.5 % | +7.8 % | −1.3 % | −1.2 % | 55.0 | Coordinated bank recapitalisation |
| 2008-11-20 | 26 | −7.4 % | −10.7 % | +5.2 % | +2.1 % | 80.9 | S&P closes at 2008 low |
| 2008-09-29 | 26 | −7.8 % | −13.2 % | +2.9 % | +2.1 % | 46.7 | House rejects TARP |
| 2008-10-28 | 24 | +11.7 % | +15.7 % | −1.5 % | −5.1 % | 67.0 | Fed rate-cut hopes |
| 2008-10-15 | 24 | −9.8 % | −10.9 % | +1.0 % | +2.3 % | 69.2 | Worst day since 1987 |
| 2008-12-16 | 23 | +4.7 % | +11.2 % | +2.5 % | +2.1 % | 52.4 | Fed cuts to 0–0.25 % |
| 2008-11-24 | 23 | +6.9 % | +15.2 % | −1.6 % | −1.0 % | 64.7 | Citigroup rescue |

Two patterns stand out. **Half of the biggest days were rallies**, mostly policy-driven: bailouts, rate cuts and
recapitalisations. On every one of these days **TLT and the yen moved opposite to equities**. Flight-to-quality was systematic,
not occasional.

**The most surprising days, EWMA z:**

| Date | Assets | SPY | VIX | Event | Notes |
|---|---|---|---|---|---|
| **2007-02-27** | **24** | −3.9 % | 18.3 | Shanghai sell-off and subprime lender warnings | The biggest *surprise* of 2005–2009. It hit a calm market, and equities, Treasuries, gold and the yen all moved at once. |
| 2008-09-29 | 12 | −7.8 % | 46.7 | TARP rejected | Equities, credit (LQD, HYG) and oil |
| 2008-09-15 | 12 | −4.8 % | 31.7 | Lehman bankruptcy | Banks, Treasuries, HYG, AUD down and JPY up (carry unwind) |
| 2008-10-13 | 11 | +14.5 % | 55.0 | Bank recapitalisation | |
| 2009-01-20 | 5 | −5.3 % | 56.7 | Bank-nationalisation fears | Only banks and GBP were surprised. |

Before Lehman (Jan 2007–Aug 2008), the most-flagged assets on the volatility-adjusted measure were JPM, XLF, HYG, the yen and
AUD (8–9 surprises each), alongside WMT, IBM and PG. Bank, credit and carry-currency markets were throwing surprises well before
the equity panic, but the counts are small, so we treat this as suggestive rather than conclusive.

#### b) The crisis across asset classes

![GFC timeline](results/figures/12_gfc_timeline.png)
![GFC returns](results/figures/13_gfc_returns.png)

Returns from the S&P 500 peak to its trough (9 Oct 2007–9 Mar 2009):

* **Banks:** Citigroup −97.6 %, BAC −92.1 %, XLF −81.4 %.
* **Equities:** SPY −54.8 %, EFA −59.8 %, EEM −58.5 %.
* **Oil:** −52.8 %. It first rallied 91 % to its 14 July 2008 peak.
* **Currencies:** AUD −29 % and GBP −32 %.
* **Winners:** TLT +24.9 %, GLD +24.9 %, IEF +19.8 %, JPY +18.6 %, DXY +13.1 %.
* **Defensive stocks:** Walmart was the only stock in the sample that rose (+7.3 %).

Citigroup's single-stock tail shows what ±3σ misses. Its excess kurtosis is 50. Its worst day was −39 % (27 Feb 2009, the
government stake conversion). Between 3 and 21 Nov 2008 it fell 73 %, then rose 58 % on 24 Nov 2008 on the rescue.

#### c) Did correlations go to 1?

![absorption ratio](results/figures/14_absorption_ratio.png)

| | Pre (2005–Oct 07) | Crisis (Oct 07–Mar 09) | Acute (Sep–Dec 08) | Recovery (Mar 09–Dec 10) |
|---|---|---|---|---|
| Average correlation, equities | 0.41 | 0.56 | **0.66** | 0.55 |
| Absorption ratio, multi-asset | 31 % | 43 % | **48 %** | 45 % |

Within equities, yes: diversification among stocks largely disappeared. **Across asset classes, no.** The whole-universe average
correlation fell to almost 0 in mid-2008, as oil and commodities rallied while stocks fell. It then jumped to about 0.33 in
Q4 2008, still far from 1. Equity–bond correlation became *more* negative in the crisis (−0.14 before, −0.21 during).
Diversification across asset classes is what survived.

The absorption ratio peaked in July 2010 at 57 % (Flash Crash plus euro crisis), not in 2008. Correlations "lock up" most in
the policy-driven risk-on/risk-off markets that *follow* a crisis.

#### d) How clusters changed

![GFC dendrograms](results/figures/15_gfc_dendrograms.png)

* **Pre-crisis:** a clean three-way split. The yen and bonds form one cluster. Equities form another. FX (EUR, CHF, AUD),
  gold, silver and oil form a third.
* **Crisis:** **AUD leaves the FX block and moves *into* the equity cluster** (next to XOM and EM equities), behaving as a risk
  asset funded by the carry trade. The yen stays with Treasuries. LQD (investment-grade credit) breaks away from Treasuries,
  because credit spreads blew out. FX correlation with SPY during the crisis was AUD +0.72, CAD +0.58, GBP +0.40, EUR +0.32,
  CHF −0.02 and JPY **−0.55**. The currency block split along the funding-vs-investment line.
* **Recovery:** oil and AUD both sit inside the equity cluster with EM/developed ETFs (the 2009–10 "risk-on trade"). Gold,
  silver, EUR and CHF form the remaining non-equity block.

#### e) Are HRP's 2008 weights driven by the outliers?

HRP weights were estimated on calendar 2008 three ways: sample covariance, winsorised at ±3σ, and Ledoit–Wolf shrinkage. Clipping
the extreme days changed weights by only **5.3 %** (one-way). The class mix barely moved (bonds 56.5 % → 56.3 %, FX 29.2 % →
29.0 %). Shrinkage moved more weight into FX (39 %). HRP is **robust to individual outlier days** because it uses only the
*ranking* of distances, the diagonal variances and the within-cluster inverse-variance weights. It never inverts the full
covariance matrix.

#### f) Strategies through the crisis

![GFC strategies](results/figures/24_gfc_strategies.png)

| Multi-asset universe, Oct 2007–Mar 2009 | Return | Max drawdown |
|---|---|---|
| HRP | **−8.2 %** | **−15.2 %** |
| Inverse variance | −11.0 % | −17.2 % |
| Min variance | −7.0 % | −12.8 % |
| Equal weight | −32.2 % | −36.6 % |
| 60/40 | −32.3 % | −32.6 % |
| SPY | −54.8 % | −55.2 % |
| HRP at 10 % volatility | −23.7 % | −32.4 % |
| EW at 10 % volatility | −18.2 % | −23.2 % |

Unlevered, HRP held about 19 % of its capital in stocks through mid-2008, and **cut stocks (single names plus ETFs) from
23 % at end-September to 8 % at end-October 2008** as trailing volatility rose. This happened automatically, with no signal: the trailing window "saw" the crisis
and rotated into Treasuries. At matched volatility the advantage disappears. HRP's leveraged bond and FX book was hit in Q4 2008
by the AUD/GBP crash and by funding costs.

### 4.4 Walk-forward performance (research question 3)

252-day lookback, monthly rebalance, 10 bp costs. *Italic* rows are scaled to 10 % ex-ante volatility.

**Equities only** (18 stocks and ETFs, Feb 2006–Dec 2026):

| | CAGR | Vol | Sharpe | Max DD | Calmar | Turnover/yr |
|---|---|---|---|---|---|---|
| **HRP** | 11.2 % | 16.3 % | **0.73** | **−43.1 %** | 0.26 | 0.91 |
| Equal weight | 11.6 % | 20.7 % | 0.63 | −59.7 % | 0.19 | 0.23 |
| Inverse variance | 10.6 % | 17.0 % | 0.68 | −45.2 % | 0.24 | 0.34 |
| Min variance | 9.4 % | 14.0 % | 0.71 | −34.3 % | 0.27 | 0.99 |
| SPY | 10.7 % | 19.2 % | 0.63 | −55.2 % | 0.19 | – |
| *HRP 10 %* | 8.5 % | 12.0 % | **0.74** | −29.5 % | 0.29 | |
| *EW 10 %* | 7.7 % | 11.5 % | 0.70 | −27.0 % | 0.29 | |

**Multi-asset** (29 assets without crypto, Feb 2006–Dec 2026):

| | CAGR | Vol | Sharpe | Max DD | Calmar | Turnover/yr | Effective N |
|---|---|---|---|---|---|---|---|
| HRP | 3.0 % | 4.7 % | 0.64 | −16.5 % | 0.18 | 1.31 | 10.0 |
| Equal weight | 7.7 % | 11.2 % | 0.72 | −36.6 % | 0.21 | 0.22 | 28.8 |
| Inverse variance | 3.2 % | 4.9 % | 0.65 | −17.2 % | 0.18 | 0.32 | 11.7 |
| Min variance | 2.0 % | 4.2 % | 0.49 | −17.2 % | 0.12 | 1.10 | 4.7 |
| 60/40 | 8.0 % | 10.8 % | **0.76** | −32.6 % | 0.25 | 0.11 | – |
| *HRP 10 %* | 3.2 % | 10.5 % | 0.35 | −32.4 % | 0.10 | | |
| *EW 10 %* | 6.7 % | 11.6 % | 0.62 | −33.5 % | 0.20 | | |

**Multi-asset + crypto** (22 assets, Feb 2018–Dec 2026): HRP Sharpe 0.47 and max drawdown −20 %. EW Sharpe 1.00 and max drawdown
−25 %. 60/40 Sharpe 0.77. SPY Sharpe 0.74 and max drawdown −34 %.

![backtest](results/figures/21_multiasset_backtest.png)

**Statistical significance.** The Sharpe ratio above is mean return over volatility, with no cash rate subtracted.
`paper/significance.py` recomputes it in excess of SHY and bootstraps the HRP-minus-benchmark difference with a stationary
block bootstrap (mean block 21 days, 2,000 resamples; `40_sharpe_significance.csv`):

| Universe | HRP vs | Δ excess Sharpe | 95 % CI | p |
|---|---|---|---|---|
| Equities | Equal weight | +0.07 | [−0.04, 0.19] | 0.21 |
| Multi-asset | Equal weight | −0.29 | [−0.62, 0.03] | 0.07 |
| Multi-asset | 60/40 | −0.34 | [−0.68, 0.03] | 0.07 |
| Multi-asset | Min variance | +0.22 | [0.05, 0.38] | < 0.01 |
| 200 stocks | Equal weight | −0.06 | [−0.24, 0.11] | 0.51 |

Only HRP's lead over minimum variance in the multi-asset universe is significant at 5 %. HRP's edge among equities is a
drawdown result, not a reliable Sharpe result.

**Interpretation.**

* **Among equities, HRP does what the paper claims.** It has the best Sharpe in the 18-asset equity universe and avoids 16
  points of EW's drawdown with less turnover than min variance. At matched volatility it still edges EW (0.74 vs 0.70). In the
  smaller 15-equity subset used in the ablation, though, EW at 10 % volatility is slightly ahead (0.76 vs 0.73), so the edge
  is modest.
* **Across asset classes, HRP becomes a low-volatility bond-and-FX portfolio.** Average weights are 44 % bonds, 36 % FX and only
  15 % equities (`21_multiasset_class_weights.png`). That allocation is "correct" by HRP's own logic, but FX spot has no expected
  return: AUD earned 0.1 %/yr over 20 years, EUR −0.6 %/yr and JPY −1.5 %/yr. The strategy's return is therefore low,
  and leverage at the cash rate cannot fix it. Dropping FX lifts HRP's Sharpe from 0.64 to **0.87**, the best in the ablation
  (section 4.6).
* **2022 is HRP's worst stress period.** At 10 % volatility, HRP lost 29 % (EW −17 %, 60/40 −21 %), because its two big blocks
  fell together: bonds (TLT −31 %) and foreign currencies against a dollar that rose 18 %. In every other stress test (2008, 2011,
  2015–16, 2018 Q4, 2020), unlevered HRP and min variance have the two smallest drawdowns. See `23_stress_scorecard.csv`.
* **HRP vs inverse variance.** The difference is small in multi-asset (0.64 vs 0.65) and favours HRP in equities (0.73 vs 0.68).
  The clustering step adds value when there is correlation *structure* to exploit inside a class. Across classes,
  correlations are already low, and HRP ≈ IVP but with 4× the turnover.

### 4.5 Allocation within and across clusters (research question 2); crypto

![crypto](results/figures/25_crypto.png)

* HRP places BTC and ETH in their own branch of the tree. At each bisection, the half that contains crypto is compared with
  neighbours that have a tiny fraction of its variance (crypto's volatility is about 7–10× that of bonds and FX). Weight
  inside that half is then inverse-variance. Crypto therefore receives on average **0.4 % of capital and 1.1 % of risk**. EW gives crypto 8.7 % of capital and **37.5 % of
  portfolio risk**.
* That concentration paid off in this sample. BTC's arithmetic mean return was 59 %/yr, and EW's Sharpe with crypto is 1.00 vs 0.88
  without it. But almost all of the gain came from one risk factor, during the period when crypto had its strongest bull run.
  For HRP and IVP, adding crypto changes Sharpe by only +0.02 to +0.03.
* At the last rebalance, HRP's risk budget in the crypto universe was bonds 38 %, FX 39 %, equity and REITs 20 %, crypto 2 % and
  commodities 1 %.

### 4.6 Sensitivity and cluster stability (research questions 1 and 4)

![sensitivity](results/figures/30_sensitivity.png)

**Lookback × rebalance** (multi-asset, 2009–2026):

* Weekly rebalancing hurts every method. HRP turnover reaches 6.4× per year with a 63-day lookback, and its Sharpe falls to 0.49.
* Quarterly rebalancing is as good as or better than monthly, at half the turnover.
* Longer lookbacks help inverse variance most (Sharpe 0.83 at 504 days, quarterly).

**Linkage × covariance estimator** (multi-asset, full period):

| | sample | Ledoit–Wolf | winsorised |
|---|---|---|---|
| single | 0.64 | **0.66** | 0.63 |
| average | 0.59 | 0.61 | 0.60 |
| complete | 0.57 | 0.62 | 0.54 |
| ward | 0.56 | 0.59 | 0.57 |

Single linkage, the paper's choice, is best here. Ledoit–Wolf shrinkage helps every linkage and cuts turnover by 7–17 %.

**Transaction costs.** Sharpe falls from 0 to 50 bp as follows:

* HRP: 0.67 → 0.53
* IVP: 0.66 → 0.62
* EW: 0.72 → 0.71
* Min variance: 0.52 → 0.38

IVP is already ahead of HRP at our 10 bp base cost (0.65 vs 0.64), and the gap widens as costs rise. Rankings are cost-sensitive because HRP's tree reshuffles from month to month.

**Universe ablation** (Sharpe; HRP / EW / IVP):

| | HRP | EW | IVP |
|---|---|---|---|
| All classes | 0.64 | 0.72 | 0.65 |
| No FX | **0.87** | 0.75 | 0.86 |
| No commodities | 0.59 | 0.72 | 0.63 |
| No bonds | 0.42 | 0.67 | 0.46 |
| Equities only | 0.73 | 0.70 | 0.70 |

Bonds are the most valuable complement for risk-based allocation: removing them cuts HRP's Sharpe by a third. Spot FX is a
drag. Commodities help modestly.

![stability](results/figures/36_cluster_stability.png)

**Cluster stability** (adjusted Rand index between consecutive monthly 6-cluster cuts):

| Lookback / linkage | All months | GFC | Calm 2013–19 |
|---|---|---|---|
| 63 days, single | 0.69 | 0.63 | 0.70 |
| 252 days, single | 0.89 | **0.71** | 0.91 |
| 252 days, average | 0.90 | 0.87 | 0.90 |
| 504 days, single | 0.94 | 0.91 | 0.95 |

Short windows produce unstable clusters, as expected. **Single linkage is the most fragile in a crisis.** Its
chaining behaviour lets one changing correlation re-route a whole branch. Average linkage keeps clusters intact through 2008.

![co-clustering](results/figures/35_coclustering.png)

Some pairs shared a cluster in 100 % of months over 20 years: GLD–SLV, TLT–IEF–TIP, SPY–EFA–EEM, JPM–BAC and USO–DBC. These are
the "permanent" building blocks. Utilities and REITs (XLU–VNQ) shared a cluster in 98 % of months, the most stable
cross-sector pair.

### 4.7 Turnover penalty and trading costs

*Question:* on the multi-asset universe, does a turnover penalty keep HRP's drawdown advantage once
trading costs are charged? (`python scripts/turnover_study.py`; tables `50`–`53`, figure `50_turnover_penalty.png`.)

*Method.* At each rebalance HRP trades from the drifted weights w₀ towards its target w* by solving
min ½‖w − w*‖² + κ‖w − w₀‖₁ (long-only, fully invested; `hrp.backtest.penalized_weights`). The L1 penalty has
the shape of a proportional cost, so it acts as a no-trade band. κ is chosen on 2008–2016 only, with a rule
fixed in advance: the weakest penalty that brings HRP's turnover down to inverse variance's (0.33 a year),
which gives **κ = 4%**. An L2 penalty (partial rebalancing, strength 9) is the robustness check. Costs run
from 0 to 50 bp, 2017–2026 is reported as an out-of-sample period, drawdown gaps are tested with a paired
stationary block bootstrap (2,000 resamples, 63-day blocks), and a matched-risk version scales every
strategy to 10% ex-ante volatility.

| 2008–2026, 10 bp | Excess Sharpe | Sharpe at 50 bp | Max DD | Max DD at 10% vol | Turnover / yr |
|---|---|---|---|---|---|
| HRP | 0.24 | 0.12 | −16.5% | −32.4% | 1.31 |
| HRP + L1 band (κ = 4%) | 0.39 | 0.37 | −16.3% | −32.4% | 0.19 |
| HRP + L2 partial | 0.31 | 0.29 | −16.2% | −30.3% | 0.18 |
| Equal weight | 0.53 | 0.52 | −36.6% | −33.5% | 0.22 |
| Inverse variance | 0.27 | 0.23 | −17.2% | −34.0% | 0.32 |
| 60/40 | 0.57 | 0.57 | −32.6% | — | 0.11 |

* **The penalty keeps the drawdown and makes costs nearly irrelevant.** Turnover falls 85% with the same
  max drawdown. From 0 to 50 bp, plain HRP's excess Sharpe falls from 0.27 to 0.12, while the penalized
  version only moves from 0.40 to 0.37. Out of sample (2017–2026) the ordering holds: 0.54 against 0.33,
  with drawdowns of −15.9% and −16.5%.
* **Against equal weight the drawdown gap survives costs:** 20 points, smaller in 98% of bootstrap resamples
  (95% interval 0.3 to 25.1 points), at both 10 and 50 bp. Out of sample, the gap is 7 points (88% of
  resamples, not significant).
* **The drawdown advantage is mostly a risk-level effect.** Scaled to 10% volatility, the drawdowns are
  −32.4% for HRP and −33.5% for EW, HRP is ahead in only 22% of resamples, and EW's Sharpe is higher (0.44
  against 0.29). HRP's drawdowns are smaller because it holds less risk, not because it diversifies better.
* **Caveats.** Most of the Sharpe gain appears even at 0 bp, so it comes from trading less, not from saving
  costs. Choosing κ to maximize in-sample Sharpe leads to never rebalancing (Sharpe 0.53 in 2008–2016),
  which is a bet on drift; that is why the turnover rule was fixed in advance. Inverse variance with the same
  band reaches 0.50 but almost stops trading. The full-sample drawdowns rest on one crisis, 2008.

---

## 5. Discussion: what we learned

1. **Diversification has to be measured in the tails.** Correlation computed on all days overstates how much crypto, gold,
   high yield and AUD diversify. Tail beta and the hit rate on crash days are the right tools for choosing complements.
2. **The 2008 "outliers" are mostly a volatility-regime story.** A static ±3σ rule flags hundreds of crisis days, while a
   volatility-adjusted rule flags the genuine regime *breaks*: Feb 2007, Lehman, TARP and the October recapitalisation.
   Treating outliers as data errors would remove the most important information in the sample. HRP needs no such treatment,
   because its weights barely move when the outliers are winsorised.
3. **HRP is a risk allocator, not a return forecaster.** It reliably delivered lower volatility and smaller crisis drawdowns. It
   does not decide which low-risk assets are *worth* holding. In a cross-asset universe the universe definition (excluding
   cash-like SHY and zero-carry spot FX) matters more than the clustering algorithm.
4. **Stock–bond correlation is the key state variable.** HRP and every other risk-based method rely on bonds offsetting
   equities. From 2007 to 2020 that held, and HRP shone. In 2022 it failed, and HRP's leveraged version had its worst year.

## 6. Limitations

* **Survivorship bias.** All 12 single stocks survived, including C and BAC, and the crypto coins were chosen in 2026 with
  hindsight. Lehman, Bear Stearns, AIG (pre-split) and failed coins are absent.
* **FX is spot only.** Carry (an interest differential of roughly 6 %/yr between AUD and JPY in 2007) is ignored. That understates
  AUD's return and the true cost of the 2008 carry unwind.
* **Asynchronous closes.** Crypto (24/7), FX (5 pm New York) and ETF closing prints (4:15 pm in 2008) differ from the NYSE close,
  and this biases daily correlations toward 0.
* **Data repairs.** The Aug 2008 EUR/JPY interpolation and 7 FX bad-tick repairs are documented but change those days' returns.
* **Futures roll.** USO and DBC carry futures roll costs, so they are not spot commodities.
* **Backtest.** Volatility targeting assumes borrowing at SHY with no margin constraints. Costs are a flat 10 bp. Only one path
  of history is tested (no block bootstrap).

## 7. Usability evaluation protocol (dashboard)

The project plan included a user study. The dashboard (`streamlit run app.py`) is built to support it, but we have **not yet
run it with participants**. Protocol (5–8 participants, about 15 minutes each):

1. *Correlated pair.* "Find the pair of assets most correlated with SPY in 2008." Measure correctness, time and clicks.
2. *Cluster.* "Which cluster does AUD join during the crisis window?" Use the window slider and the k-cluster table.
3. *Risk comparison.* "Which strategy had the smallest drawdown in 2022 at 10 % volatility?" Use the vol-target toggle and the
   drawdown chart.
4. *Complement.* "Name an asset that rose on most of SPY's worst days." Use the complementary-assets tab.

Record task accuracy, completion time and clicks, plus a 1–5 clarity rating per view. Compare against a static-figure baseline
(this report).

## 8. Reproducibility

```bash
pip install -r requirements.txt
python scripts/run_all.py   # about 12 min, most of it the sensitivity grid
python scripts/turnover_study.py   # turnover penalty and costs, about 8 min
python -m pytest tests -q   # 25 tests
streamlit run app.py
```

## References

* López de Prado, M. (2016). Building Diversified Portfolios that Outperform Out-of-Sample. *Journal of Portfolio Management*
  42(4), 59–69. https://doi.org/10.3905/jpm.2016.42.4.059
* Baur, D. G., & Lucey, B. M. (2010). Is Gold a Hedge or a Safe Haven? *Financial Review* 45(2), 217–229.
* Kritzman, M., Li, Y., Page, S., & Rigobon, R. (2011). Principal Components as a Measure of Systemic Risk. *Journal of
  Portfolio Management* 37(4), 112–126. (Absorption ratio.)
* Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of
  Multivariate Analysis* 88(2), 365–411.
* J.P. Morgan/Reuters (1996). *RiskMetrics Technical Document* (EWMA volatility, λ = 0.94).
* Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification* 2, 193–218. (Adjusted Rand index.)
* Yahoo Finance via `yfinance`, https://pypi.org/project/yfinance/
