"""Data ingest, caching, validation and alignment (pipeline steps 01-03).

Design notes
------------
* Prices are downloaded once from Yahoo Finance (``yfinance``) and cached to
  ``data/prices_raw.csv`` so the analysis is reproducible offline and we do not
  hit Yahoo's rate limits on every run.
* Different asset classes trade on different calendars: crypto trades 7 days a
  week, FX trades ~24/5 and observes different holidays than the NYSE. Mixing
  calendars naively creates fake zero returns and biases correlations toward 0.
  We therefore align *everything to the NYSE trading calendar* (the dates on
  which SPY trades). For a crypto asset the return from Friday to Monday then
  contains the whole weekend's move, which is exactly what a portfolio that is
  marked to market on NYSE days would experience.
* Small gaps (<= 3 trading days, e.g. a currency-market holiday) are forward
  filled on the *price* level, which turns them into a zero return followed by
  the catch-up return. Larger gaps are left as NaN and reported.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .universe import ASSETS, INDICATORS

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "prices_raw.csv"
PRICES_PATH = DATA_DIR / "prices.csv"
RETURNS_PATH = DATA_DIR / "returns.csv"
VIX_PATH = DATA_DIR / "vix.csv"

START = "2005-01-01"
MAX_FFILL = 3
INTERPOLATED: dict = {}


def download(start: str = START, end: str | None = None) -> pd.DataFrame:
    """Download adjusted closes for the whole universe and cache to CSV."""
    import yfinance as yf

    tickers = [a.ticker for a in ASSETS] + list(INDICATORS)
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, threads=True)["Close"]
    raw.index = pd.to_datetime(raw.index).tz_localize(None).normalize()
    raw = raw.sort_index()
    DATA_DIR.mkdir(exist_ok=True)
    raw.to_csv(RAW_PATH)
    return raw


def load_raw(refresh: bool = False) -> pd.DataFrame:
    if refresh or not RAW_PATH.exists():
        return download()
    return pd.read_csv(RAW_PATH, index_col=0, parse_dates=True)


def clean_prices(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Rename, invert FX quotes, align to NYSE calendar, fill short gaps.

    Returns (prices, vix).
    """
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()
    calendar = raw["SPY"].dropna().index  # NYSE trading days

    out = {}
    for a in ASSETS:
        if a.ticker not in raw:
            continue
        s = raw[a.ticker].astype(float)
        # Yahoo occasionally returns non-positive / absurd FX ticks; drop them.
        s = s.where(s > 0)
        if a.invert:
            s = 1.0 / s
        # Align to NYSE dates: take the last available price on or before each
        # NYSE date (handles crypto weekends and FX holiday mismatches).
        s = s.dropna()
        s = s.reindex(s.index.union(calendar)).ffill(limit=MAX_FFILL).reindex(calendar)
        # Do not invent data before an asset's first real observation.
        first = raw[a.ticker].first_valid_index()
        s[s.index < first] = np.nan
        # Longer *interior* gaps (Yahoo drops EUR and JPY for 6-25 Aug 2008,
        # right before Lehman) are filled by log-linear interpolation so the
        # asset is not excluded from every 2008-09 estimation window. The
        # filled dates are recorded in INTERPOLATED for the coverage report.
        gap = s.isna() & (s.index > first) & (s.index < s.last_valid_index())
        if gap.any():
            INTERPOLATED[a.name] = list(s.index[gap].date)
            s = np.exp(np.log(s).interpolate(method="time", limit_area="inside"))
        out[a.name] = s

    prices = pd.DataFrame(out, index=calendar)
    vix = raw[list(INDICATORS)[0]].reindex(calendar).ffill(limit=MAX_FFILL).rename("VIX")
    return prices, vix


def flag_bad_ticks(returns: pd.DataFrame, z: float = 12.0) -> pd.DataFrame:
    """Detect isolated data errors (spike then immediate reversal).

    A real crash is not reversed the next day; a bad tick is. We flag days where
    |r_t| is huge relative to a robust (MAD) scale AND r_{t+1} has the opposite
    sign and similar size. Used for FX series, where Yahoo has known glitches.
    """
    flags = pd.DataFrame(False, index=returns.index, columns=returns.columns)
    for c in returns:
        r = returns[c]
        mad = (r - r.median()).abs().median() * 1.4826
        if not np.isfinite(mad) or mad == 0:
            continue
        big = (r.abs() / mad) > z
        reverse = (np.sign(r) == -np.sign(r.shift(-1))) & (
            (r.shift(-1).abs() / r.abs().replace(0, np.nan)) > 0.6)
        flags[c] = big & reverse
    return flags


def compute_returns(prices: pd.DataFrame, fix_bad_ticks: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simple daily returns P(t)/P(t-1) - 1, with bad-tick repair for FX."""
    rets = prices.pct_change(fill_method=None)
    rets = rets.iloc[1:]
    flags = flag_bad_ticks(rets)
    fx_cols = [a.name for a in ASSETS if a.asset_class == "FX" and a.name in rets]
    flags.loc[:, [c for c in flags if c not in fx_cols]] = False
    if fix_bad_ticks and flags.values.any():
        # Repair: a spike-and-reverse pair becomes two ~zero returns whose
        # product equals the true two-day move.
        for c in fx_cols:
            for d in flags.index[flags[c]]:
                i = rets.index.get_loc(d)
                if i + 1 < len(rets):
                    two_day = (1 + rets.iloc[i][c]) * (1 + rets.iloc[i + 1][c]) - 1
                    rets.iloc[i, rets.columns.get_loc(c)] = 0.0
                    rets.iloc[i + 1, rets.columns.get_loc(c)] = two_day
    return rets, flags


def coverage_report(prices: pd.DataFrame) -> pd.DataFrame:
    """Per-asset coverage table (validation step 02)."""
    rows = []
    for c in prices:
        s = prices[c]
        first, last = s.first_valid_index(), s.last_valid_index()
        span = s.loc[first:last]
        a = next(x for x in ASSETS if x.name == c)
        rows.append({
            "asset": c, "class": a.asset_class, "ticker": a.ticker,
            "first": first.date() if first is not None else None,
            "last": last.date() if last is not None else None,
            "valid": int(span.notna().sum()),
            "missing_inside_span": int(span.isna().sum()),
            "interpolated_days": len(INTERPOLATED.get(c, [])),
        })
    return pd.DataFrame(rows).set_index("asset")


def build(refresh: bool = False) -> dict:
    """Full ingest pipeline. Writes data/prices.csv and data/returns.csv."""
    raw = load_raw(refresh)
    prices, vix = clean_prices(raw)
    rets, flags = compute_returns(prices)
    prices.to_csv(PRICES_PATH)
    rets.to_csv(RETURNS_PATH)
    vix.to_csv(VIX_PATH)
    return {"prices": prices, "returns": rets, "vix": vix,
            "bad_ticks": flags, "coverage": coverage_report(prices)}


def load(refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Convenience loader: (prices, returns, vix), building caches if needed."""
    if refresh or not (PRICES_PATH.exists() and RETURNS_PATH.exists()):
        b = build(refresh)
        return b["prices"], b["returns"], b["vix"]
    prices = pd.read_csv(PRICES_PATH, index_col=0, parse_dates=True)
    rets = pd.read_csv(RETURNS_PATH, index_col=0, parse_dates=True)
    vix = pd.read_csv(VIX_PATH, index_col=0, parse_dates=True).iloc[:, 0]
    return prices, rets, vix
