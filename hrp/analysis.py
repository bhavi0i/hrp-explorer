"""Exploratory and diagnostic analysis.

* Descriptive statistics and fat-tail diagnostics.
* Outlier detection with *static* and *volatility-adjusted* (EWMA) z-scores -
  the original pilot used static z-scores, which mostly re-discover that 2008 was
  a high-volatility year. Conditioning on recent volatility separates genuine
  surprises from "normal days in a volatile regime".
* Complementarity / hedging: correlations conditioned on equity-market stress,
  tail betas, and how those relationships trend over time.
* Regime analysis: average correlation and the absorption ratio (share of
  variance explained by the first principal component) through time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .universe import ASSET_CLASS, GFC_EVENTS

TD = 252


# --------------------------------------------------------------------------
# Descriptive statistics
# --------------------------------------------------------------------------
def describe(returns: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for c in returns:
        r = returns[c].dropna()
        z = (r - r.mean()) / r.std()
        n3 = int((z.abs() > 3).sum())
        rows[c] = {
            "class": ASSET_CLASS.get(c, ""),
            "start": r.index[0].date(),
            "days": len(r),
            "ann_return": r.mean() * TD,
            "ann_vol": r.std() * np.sqrt(TD),
            "sharpe(rf=0)": r.mean() / r.std() * np.sqrt(TD),
            "skew": stats.skew(r),
            "excess_kurtosis": stats.kurtosis(r),
            "days_|z|>3": n3,
            "normal_expected": 2 * stats.norm.sf(3) * len(r),
            "tail_ratio": n3 / (2 * stats.norm.sf(3) * len(r)),
            "worst_day": r.min(),
            "worst_date": r.idxmin().date(),
            "best_day": r.max(),
            "best_date": r.idxmax().date(),
        }
    return pd.DataFrame(rows).T


def static_z(returns: pd.DataFrame) -> pd.DataFrame:
    """Z-score using each asset's full-sample mean and SD (as in the original pilot)."""
    return (returns - returns.mean()) / returns.std()


def ewma_z(returns: pd.DataFrame, lam: float = 0.94, warmup: int = 60) -> pd.DataFrame:
    """Z-score relative to *yesterday's* RiskMetrics EWMA volatility.

    sigma_t^2 = lam * sigma_{t-1}^2 + (1 - lam) * r_{t-1}^2. Using the forecast
    made before day t means the z-score is a genuine 'surprise' measure.
    """
    var = (returns ** 2).ewm(alpha=1 - lam, adjust=False, min_periods=warmup).mean()
    sigma_pred = np.sqrt(var.shift(1))
    return returns / sigma_pred


def outlier_counts_by_year(z: pd.DataFrame, thresh: float = 3.0) -> pd.DataFrame:
    flagged = (z.abs() > thresh)
    by_class = flagged.T.groupby(lambda c: ASSET_CLASS.get(c, "Other")).sum().T
    return by_class.groupby(by_class.index.year).sum()


def outlier_days(returns: pd.DataFrame, z: pd.DataFrame, vix: pd.Series | None,
                 start: str, end: str, thresh: float = 3.0, top: int = 25) -> pd.DataFrame:
    """Days in [start, end] ranked by how many assets were > thresh SDs."""
    zz = z.loc[start:end]
    rr = returns.loc[start:end]
    flagged = zz.abs() > thresh
    df = pd.DataFrame({
        "n_flagged": flagged.sum(axis=1),
        "share_flagged": flagged.sum(axis=1) / zz.notna().sum(axis=1),
        "SPY": rr.get("SPY"),
        "XLF": rr.get("XLF"),
        "TLT": rr.get("TLT"),
        "GLD": rr.get("GLD"),
        "JPY": rr.get("JPY"),
    })
    if vix is not None:
        df["VIX"] = vix.reindex(df.index)
    df["assets"] = flagged.apply(lambda row: ", ".join(row.index[row]), axis=1)
    df["event"] = [GFC_EVENTS.get(str(d.date()), "") for d in df.index]
    return df.sort_values("n_flagged", ascending=False).head(top)


def normal_vs_t_fit(r: pd.Series) -> dict:
    """Compare the probability of a >3 SD day under Normal vs fitted Student-t."""
    r = r.dropna()
    df, loc, scale = stats.t.fit(r)
    sd = r.std()
    p_norm = 2 * stats.norm.sf(3)
    p_t = stats.t.sf(3 * sd, df, loc, scale) + stats.t.cdf(-3 * sd, df, loc, scale)
    p_emp = float(((r - r.mean()).abs() > 3 * sd).mean())
    return {"t_dof": df, "p_normal": p_norm, "p_student_t": p_t, "p_empirical": p_emp}


# --------------------------------------------------------------------------
# Complementarity / hedging
# --------------------------------------------------------------------------
def tail_dependence(returns: pd.DataFrame, market: str = "SPY", q: float = 0.05) -> pd.DataFrame:
    """How each asset behaves when the equity market has its worst days.

    For each asset i, using only dates where both exist:
      * corr_all   - unconditional correlation with the market
      * corr_tail  - correlation on the market's worst q of days
      * beta_normal / beta_tail - from r_i = a + b r_m + c (r_m * D_tail)
        where D_tail = 1 on the market's worst q days (Baur & Lucey, 2010 style);
        beta_tail = b + c. Negative beta_tail -> asset rises when stocks crash.
      * mean_on_worst_1pct - average return on the market's worst 1% days
      * hit_rate_worst_1pct - share of those days on which the asset was up
    Role:
      * 'safe haven' - beta_tail < 0 and mean on worst days > 0
      * 'hedge'      - corr_all < 0 (offsets equities on average)
      * 'diversifier'- 0 <= corr_all < 0.3
      * 'amplifier'  - beta_tail > 1.0 (falls more than the market in a crash)
      * otherwise 'equity-like'
    """
    m = returns[market]
    rows = {}
    for c in returns:
        if c == market:
            continue
        df = pd.concat([returns[c], m], axis=1, keys=["a", "m"]).dropna()
        if len(df) < 250:
            continue
        thr = df["m"].quantile(q)
        thr1 = df["m"].quantile(0.01)
        tail = df["m"] <= thr
        X = np.column_stack([np.ones(len(df)), df["m"], df["m"] * tail])
        coef, *_ = np.linalg.lstsq(X, df["a"].values, rcond=None)
        worst = df[df["m"] <= thr1]
        corr_all = df["a"].corr(df["m"])
        beta_tail = coef[1] + coef[2]
        mean_w = worst["a"].mean()
        if beta_tail < 0 and mean_w > 0:
            role = "safe haven"
        elif corr_all < 0:
            role = "hedge"
        elif beta_tail > 1.0:
            role = "amplifier"
        elif corr_all < 0.3:
            role = "diversifier"
        else:
            role = "equity-like"
        rows[c] = {
            "class": ASSET_CLASS.get(c, ""),
            "corr_all": corr_all,
            "corr_calm": df.loc[~tail, "a"].corr(df.loc[~tail, "m"]),
            "corr_tail": df.loc[tail, "a"].corr(df.loc[tail, "m"]),
            "beta_normal": coef[1],
            "beta_tail": beta_tail,
            "mean_on_worst_1pct": mean_w,
            "hit_rate_worst_1pct": (worst["a"] > 0).mean(),
            "role": role,
        }
    return pd.DataFrame(rows).T.sort_values("beta_tail")


def yearly_correlation(returns: pd.DataFrame, ref: str = "SPY", min_obs: int = 120) -> pd.DataFrame:
    """Calendar-year correlation of every asset with `ref` (years x assets)."""
    out = {}
    for y, g in returns.groupby(returns.index.year):
        g = g.loc[:, g.notna().sum() >= min_obs]
        if ref not in g:
            continue
        out[y] = g.corr()[ref].drop(ref)
    return pd.DataFrame(out).T


def rolling_corr(returns: pd.DataFrame, a: str, b: str, window: int = 126) -> pd.Series:
    df = returns[[a, b]].dropna()
    return df[a].rolling(window).corr(df[b])


def best_complements(returns: pd.DataFrame, asset: str, n: int = 5, window: int = 126) -> pd.DataFrame:
    """Rank partners for `asset` by low *and stable* correlation.

    score = mean rolling correlation + 0.5 * std of rolling correlation; a
    partner whose correlation is low but swings wildly is a less reliable
    complement than one that is consistently low.
    """
    rows = {}
    for c in returns:
        if c == asset:
            continue
        rc = rolling_corr(returns, asset, c, window).dropna()
        if len(rc) < 250:
            continue
        rows[c] = {"class": ASSET_CLASS.get(c, ""), "mean_rolling_corr": rc.mean(),
                   "sd_rolling_corr": rc.std(), "share_negative": (rc < 0).mean(),
                   "score": rc.mean() + 0.5 * rc.std()}
    return pd.DataFrame(rows).T.sort_values("score").head(n)


# --------------------------------------------------------------------------
# Regimes
# --------------------------------------------------------------------------
def rolling_avg_corr_and_absorption(returns: pd.DataFrame, window: int = 63,
                                    step: int = 5) -> pd.DataFrame:
    """Average pairwise correlation and absorption ratio (PC1 share) over time."""
    out = {}
    idx = returns.index
    for i in range(window, len(idx), step):
        w = returns.iloc[i - window:i].dropna(axis=1)
        if w.shape[1] < 3:
            continue
        c = w.corr().values
        n = c.shape[0]
        avg = (c.sum() - n) / (n * (n - 1))
        eig = np.linalg.eigvalsh(c)
        out[idx[i - 1]] = {"avg_corr": avg, "absorption_pc1": eig[-1] / eig.sum()}
    return pd.DataFrame(out).T


def period_drawdown(prices: pd.DataFrame, start: str, end: str) -> pd.Series:
    """Max drawdown of each asset inside [start, end]."""
    p = prices.loc[start:end]
    return (p / p.cummax() - 1).min()


def period_return(returns: pd.DataFrame, start: str, end: str) -> pd.Series:
    return (1 + returns.loc[start:end]).prod() - 1


def class_average_corr(corr: pd.DataFrame) -> pd.DataFrame:
    """Average correlation between and within asset classes."""
    cls = pd.Series({c: ASSET_CLASS.get(c, "Other") for c in corr.index})
    classes = list(dict.fromkeys(cls.values))
    out = pd.DataFrame(index=classes, columns=classes, dtype=float)
    for a in classes:
        for b in classes:
            ia, ib = cls.index[cls == a], cls.index[cls == b]
            block = corr.loc[ia, ib].values
            if a == b:
                if len(ia) < 2:
                    out.loc[a, b] = np.nan
                    continue
                mask = ~np.eye(len(ia), dtype=bool)
                out.loc[a, b] = block[mask].mean()
            else:
                out.loc[a, b] = block.mean()
    return out
