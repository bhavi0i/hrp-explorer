"""Hierarchical Risk Parity and benchmark allocators (pipeline steps 04-05).

Reference: M. López de Prado (2016), "Building Diversified Portfolios that
Outperform Out-of-Sample", Journal of Portfolio Management 42(4).

HRP in three stages
-------------------
1. **Tree clustering** - turn the correlation matrix into a distance matrix
   ``d_ij = sqrt((1 - rho_ij) / 2)`` (0 for perfectly correlated assets, 1 for
   perfectly anti-correlated ones) and run agglomerative clustering.
2. **Quasi-diagonalisation** - reorder assets by the dendrogram's leaf order so
   that similar assets sit next to each other and the covariance matrix becomes
   (approximately) block-diagonal.
3. **Recursive bisection** - starting with weight 1, repeatedly split the
   ordered list in two halves. Each half's risk is estimated as the variance of
   an inverse-variance portfolio inside that half; weight is split between the
   two halves in inverse proportion to that risk.

Every allocator here has the signature ``f(cov, corr) -> pd.Series`` of
long-only weights that sum to 1, so the backtester can treat them uniformly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform


# --------------------------------------------------------------------------
# Estimation helpers
# --------------------------------------------------------------------------
def correlation_distance(corr: pd.DataFrame) -> pd.DataFrame:
    """d = sqrt((1 - rho) / 2), a proper metric on correlation."""
    d = np.sqrt(np.clip((1.0 - corr.values) / 2.0, 0.0, 1.0))
    np.fill_diagonal(d, 0.0)
    return pd.DataFrame(d, index=corr.index, columns=corr.columns)


def ledoit_wolf(returns: pd.DataFrame) -> pd.DataFrame:
    """Ledoit-Wolf (2004) shrinkage of the sample covariance toward a scaled identity.

    Used as a robustness check: shrinkage dampens the influence of a few extreme
    days (e.g. Oct 2008) on the covariance estimate.
    """
    X = returns.values - returns.values.mean(axis=0)
    n, p = X.shape
    S = X.T @ X / n
    mu = np.trace(S) / p
    F = mu * np.eye(p)
    d2 = np.sum((S - F) ** 2) / p
    b2_bar = sum(np.sum((np.outer(x, x) - S) ** 2) for x in X) / (n ** 2 * p)
    b2 = min(b2_bar, d2)
    shrink = b2 / d2 if d2 > 0 else 0.0
    cov = shrink * F + (1 - shrink) * S
    cov *= n / (n - 1)
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def estimate(returns: pd.DataFrame, method: str = "sample") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (covariance, correlation) from a window of returns."""
    if method == "ledoit_wolf":
        cov = ledoit_wolf(returns)
    elif method == "winsorized":
        # Clip each asset at +/-3 of its own window SD before estimating.
        m, s = returns.mean(), returns.std()
        cov = returns.clip(m - 3 * s, m + 3 * s, axis=1).cov()
    else:
        cov = returns.cov()
    sd = np.sqrt(np.diag(cov.values))
    corr = pd.DataFrame(cov.values / np.outer(sd, sd), index=cov.index, columns=cov.columns)
    return cov, corr


# --------------------------------------------------------------------------
# HRP
# --------------------------------------------------------------------------
def tree(corr: pd.DataFrame, method: str = "single") -> np.ndarray:
    """Hierarchical clustering linkage matrix on correlation distance."""
    dist = correlation_distance(corr)
    condensed = squareform(dist.values, checks=False)
    return linkage(condensed, method=method, optimal_ordering=False)


def quasi_diag_order(link: np.ndarray, labels) -> list:
    """Leaf order of the dendrogram -> list of asset labels."""
    return [labels[i] for i in leaves_list(link)]


def _cluster_var(cov: pd.DataFrame, items: list) -> float:
    """Variance of the inverse-variance portfolio inside a cluster."""
    sub = cov.loc[items, items].values
    ivp = 1.0 / np.diag(sub)
    ivp /= ivp.sum()
    return float(ivp @ sub @ ivp)


def recursive_bisection(cov: pd.DataFrame, order: list) -> pd.Series:
    w = pd.Series(1.0, index=order)
    clusters = [order]
    while clusters:
        nxt = []
        for c in clusters:
            if len(c) <= 1:
                continue
            half = len(c) // 2
            left, right = c[:half], c[half:]
            v_l, v_r = _cluster_var(cov, left), _cluster_var(cov, right)
            alpha = 1.0 - v_l / (v_l + v_r)      # lower variance -> more weight
            w[left] *= alpha
            w[right] *= 1.0 - alpha
            nxt += [left, right]
        clusters = nxt
    return w


def hrp_weights(cov: pd.DataFrame, corr: pd.DataFrame, linkage_method: str = "single") -> pd.Series:
    link = tree(corr, linkage_method)
    order = quasi_diag_order(link, list(corr.index))
    w = recursive_bisection(cov, order)
    return (w / w.sum()).reindex(cov.index)


def cluster_labels(corr: pd.DataFrame, k: int = 5, linkage_method: str = "single") -> pd.Series:
    """Cut the HRP tree into k flat clusters (used for stability analysis)."""
    link = tree(corr, linkage_method)
    lab = fcluster(link, t=k, criterion="maxclust")
    return pd.Series(lab, index=corr.index)


# --------------------------------------------------------------------------
# Benchmarks
# --------------------------------------------------------------------------
def equal_weights(cov: pd.DataFrame, corr=None) -> pd.Series:
    n = len(cov)
    return pd.Series(1.0 / n, index=cov.index)


def inverse_variance_weights(cov: pd.DataFrame, corr=None) -> pd.Series:
    iv = 1.0 / np.diag(cov.values)
    return pd.Series(iv / iv.sum(), index=cov.index)


def min_variance_weights(cov: pd.DataFrame, corr=None) -> pd.Series:
    """Long-only minimum-variance portfolio (the 'Markowitz' benchmark).

    This is the optimiser HRP was designed to beat out-of-sample: it uses the
    full inverse covariance, so estimation error in correlations can create
    concentrated, unstable weights.
    """
    n = len(cov)
    C = cov.values * 1e4  # rescale for numerical conditioning
    x0 = np.full(n, 1.0 / n)
    res = minimize(lambda w: w @ C @ w, x0, jac=lambda w: 2 * C @ w,
                   bounds=[(0.0, 1.0)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                   method="SLSQP", options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(res.x, 0, None)
    return pd.Series(w / w.sum(), index=cov.index)


ALLOCATORS = {
    "HRP": hrp_weights,
    "Equal weight": equal_weights,
    "Inverse variance": inverse_variance_weights,
    "Min variance": min_variance_weights,
}


def risk_contributions(w: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Fraction of portfolio variance contributed by each asset (sums to 1)."""
    w = w.reindex(cov.index).fillna(0.0)
    mrc = cov.values @ w.values
    rc = w.values * mrc
    return pd.Series(rc / rc.sum(), index=cov.index)
