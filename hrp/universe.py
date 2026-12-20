"""Asset universe definitions.

Every asset is tagged with an asset class so that results (clusters, weights,
risk contributions) can be summarised by class. The universe grew from a
4-stock pilot to include crypto, forex, commodities and bonds, so that HRP has
genuinely *different* risk sources to cluster, and so we can look for
complementary (hedging) relationships.

FX convention
-------------
All currency series are expressed as "USD value of one unit of the foreign
currency", i.e. the return a US investor earns by holding that currency
(spot only, no interest carry). Yahoo quotes some pairs the other way round
(e.g. ``JPY=X`` is yen per dollar), so those are flagged ``invert=True`` and
the loader uses 1/price.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Asset:
    ticker: str          # Yahoo Finance symbol
    name: str            # column name used everywhere in the project
    asset_class: str     # Equity, Equity ETF, Bond, Commodity, FX, Crypto, Real Estate
    description: str
    invert: bool = False  # True for FX pairs quoted as foreign-per-USD


ASSETS: list[Asset] = [
    # --- Original pilot stocks -------------------------------------------
    Asset("MSFT", "MSFT", "Equity", "Microsoft (tech)"),
    Asset("IBM", "IBM", "Equity", "IBM (tech)"),
    Asset("SBUX", "SBUX", "Equity", "Starbucks (consumer discretionary)"),
    Asset("AAPL", "AAPL", "Equity", "Apple (tech)"),
    # --- more single stocks: financials were the 2008 epicentre -----------
    Asset("JPM", "JPM", "Equity", "JPMorgan Chase (bank)"),
    Asset("BAC", "BAC", "Equity", "Bank of America (bank)"),
    Asset("C", "C", "Equity", "Citigroup (bank)"),
    Asset("GS", "GS", "Equity", "Goldman Sachs (investment bank)"),
    Asset("XOM", "XOM", "Equity", "Exxon Mobil (energy)"),
    Asset("JNJ", "JNJ", "Equity", "Johnson & Johnson (healthcare, defensive)"),
    Asset("PG", "PG", "Equity", "Procter & Gamble (staples, defensive)"),
    Asset("WMT", "WMT", "Equity", "Walmart (staples, defensive)"),
    # --- broad / sector / international equity ETFs ------------------------
    Asset("SPY", "SPY", "Equity ETF", "S&P 500"),
    Asset("QQQ", "QQQ", "Equity ETF", "Nasdaq 100"),
    Asset("IWM", "IWM", "Equity ETF", "Russell 2000 small caps"),
    Asset("EFA", "EFA", "Equity ETF", "Developed ex-US equities"),
    Asset("EEM", "EEM", "Equity ETF", "Emerging-market equities"),
    Asset("XLF", "XLF", "Equity ETF", "US financials sector"),
    Asset("XLU", "XLU", "Equity ETF", "US utilities sector"),
    # --- real estate --------------------------------------------------------
    Asset("VNQ", "VNQ", "Real Estate", "US REITs"),
    # --- bonds ----------------------------------------------------------------
    Asset("TLT", "TLT", "Bond", "20+ yr US Treasuries"),
    Asset("IEF", "IEF", "Bond", "7-10 yr US Treasuries"),
    Asset("SHY", "SHY", "Bond", "1-3 yr US Treasuries"),
    Asset("TIP", "TIP", "Bond", "US inflation-linked Treasuries"),
    Asset("LQD", "LQD", "Bond", "US investment-grade corporates"),
    Asset("HYG", "HYG", "Bond", "US high-yield corporates"),
    # --- commodities ------------------------------------------------------------
    Asset("GLD", "GLD", "Commodity", "Gold"),
    Asset("SLV", "SLV", "Commodity", "Silver"),
    Asset("USO", "USO", "Commodity", "WTI crude oil futures"),
    Asset("DBC", "DBC", "Commodity", "Broad commodity futures basket"),
    # --- foreign exchange (USD value of 1 unit of foreign currency) ------------
    Asset("EURUSD=X", "EUR", "FX", "Euro"),
    Asset("GBPUSD=X", "GBP", "FX", "British pound"),
    Asset("AUDUSD=X", "AUD", "FX", "Australian dollar (risk-on / carry)"),
    Asset("JPY=X", "JPY", "FX", "Japanese yen (safe haven)", invert=True),
    Asset("CHF=X", "CHF", "FX", "Swiss franc (safe haven)", invert=True),
    Asset("CAD=X", "CAD", "FX", "Canadian dollar (commodity currency)", invert=True),
    Asset("DX-Y.NYB", "DXY", "FX", "US dollar index (USD vs basket)"),
    # --- crypto (history starts 2014+) -------------------------------------------
    Asset("BTC-USD", "BTC", "Crypto", "Bitcoin"),
    Asset("ETH-USD", "ETH", "Crypto", "Ether"),
    Asset("SOL-USD", "SOL", "Crypto", "Solana"),
    Asset("XRP-USD", "XRP", "Crypto", "XRP"),
    Asset("ADA-USD", "ADA", "Crypto", "Cardano"),
    Asset("DOGE-USD", "DOGE", "Crypto", "Dogecoin"),
]

# SHY (1-3y Treasuries, ~1.5% vol) behaves like cash. Left in a risk-based
# universe it absorbs most of the weight, so it is used only as the cash /
# financing rate and excluded from the risky universes below.
CASH = "SHY"

# Not investable: used only as a market-stress indicator.
INDICATORS = {"^VIX": "VIX"}

BY_NAME = {a.name: a for a in ASSETS}
ASSET_CLASS = {a.name: a.asset_class for a in ASSETS}

# Categorical palette (fixed order, validated for colour-vision deficiency on
# adjacent pairs; see dataviz reference palette). Colour follows the class.
CLASS_COLORS = {
    "Equity": "#257de0",
    "Equity ETF": "#f47230",
    "Real Estate": "#00b894",
    "Bond": "#f2a600",
    "Commodity": "#ee7fac",
    "FX": "#008a17",
    "Crypto": "#6a4ce2",
}
STRATEGY_COLORS = {
    "HRP": "#257de0",
    "Equal weight": "#f47230",
    "Inverse variance": "#00b894",
    "Min variance": "#f2a600",
    "60/40": "#ee7fac",
    "SPY": "#008a17",
}

# Pre-defined universes used throughout the analysis --------------------------
PILOT = ["MSFT", "IBM", "SBUX", "AAPL"]
EQUITY_ONLY = [a.name for a in ASSETS if a.asset_class in ("Equity", "Equity ETF")]
# Assets with history back to 2007 -> usable for the 2008 crisis study.
MULTI_ASSET_2007 = [
    "MSFT", "IBM", "SBUX", "AAPL", "JPM", "BAC", "XOM", "JNJ", "PG", "WMT",
    "SPY", "EFA", "EEM", "XLU", "VNQ",
    "TLT", "IEF", "TIP", "LQD",
    "GLD", "SLV", "USO", "DBC",
    "EUR", "GBP", "AUD", "JPY", "CHF", "CAD",
]
# A compact, cross-asset universe that includes crypto (starts late 2017 once ETH exists).
MULTI_ASSET_CRYPTO = [
    "AAPL", "MSFT", "JPM", "XOM", "JNJ", "SPY", "QQQ", "EEM", "VNQ",
    "TLT", "IEF", "LQD", "HYG",
    "GLD", "SLV", "USO",
    "EUR", "JPY", "CHF", "AUD",
    "BTC", "ETH",
]

UNIVERSES = {
    "Pilot (4 stocks)": PILOT,
    "Equities only": [a for a in EQUITY_ONLY if a not in ("SPY",)],
    "Multi-asset (2007+)": MULTI_ASSET_2007,
    "Multi-asset + crypto (2017+)": MULTI_ASSET_CRYPTO,
}

# Key dates for the 2008 Global Financial Crisis (GFC) deep dive -------------
GFC_EVENTS = {
    "2007-02-27": "Shanghai sell-off / subprime lender warnings",
    "2007-08-09": "BNP Paribas freezes funds (credit crunch begins)",
    "2007-10-09": "S&P 500 pre-crisis peak",
    "2008-03-14": "Bear Stearns rescue (JPM / Fed)",
    "2008-03-18": "Fed cuts 75bp; banks rally",
    "2008-07-15": "SEC short-sale ban on financials; banks surge",
    "2008-09-07": "Fannie Mae / Freddie Mac conservatorship",
    "2008-09-15": "Lehman Brothers bankruptcy",
    "2008-09-16": "AIG bailout",
    "2008-09-19": "Treasury money-market guarantee / short ban",
    "2008-09-29": "House rejects TARP (S&P -8.8%)",
    "2008-10-10": "Global capitulation week; G7 meeting",
    "2008-10-13": "Coordinated bank recapitalisation (S&P +11.6%)",
    "2008-10-15": "Worst day since 1987 after retail-sales data",
    "2008-10-28": "Fed rate-cut hopes (S&P +10.8%)",
    "2008-11-20": "S&P closes at 2008 low",
    "2008-11-24": "Citigroup rescue package",
    "2008-12-16": "Fed cuts to 0-0.25% (ZIRP)",
    "2009-01-20": "Bank stocks collapse on nationalisation fears",
    "2009-02-10": "Geithner bank plan disappoints",
    "2009-03-09": "S&P 500 bear-market bottom",
    "2009-03-10": "Citi says it is profitable; bank rally begins",
    "2009-03-23": "PPIP toxic-asset plan (S&P +7.1%)",
    "2009-05-07": "Bank stress-test results",
}

GFC_PRE = ("2005-01-01", "2007-10-08")      # calm period before the peak
GFC_CRISIS = ("2007-10-09", "2009-03-09")   # peak-to-trough of the S&P 500
GFC_ACUTE = ("2008-09-01", "2008-12-31")    # Lehman / TARP / capitulation
GFC_POST = ("2009-03-10", "2010-12-31")     # recovery

OTHER_STRESS = {
    "2011 euro / US downgrade": ("2011-07-22", "2011-10-03"),
    "2015-16 China / oil": ("2015-08-10", "2016-02-11"),
    "2018 Q4 sell-off": ("2018-09-20", "2018-12-24"),
    "2020 COVID crash": ("2020-02-19", "2020-03-23"),
    "2022 inflation / rates": ("2022-01-03", "2022-10-12"),
}
