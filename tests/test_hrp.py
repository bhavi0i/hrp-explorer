"""Unit tests for the allocators and backtester. Run: python -m pytest tests -q"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hrp import backtest as bt  # noqa: E402
from hrp import portfolio as pf  # noqa: E402


def make_returns(n=600, seed=0):
    """Two correlated blocks + one independent low-vol asset."""
    rng = np.random.default_rng(seed)
    f1, f2 = rng.normal(0, 0.01, n), rng.normal(0, 0.01, n)
    data = {
        "A1": f1 + rng.normal(0, 0.003, n),
        "A2": f1 + rng.normal(0, 0.003, n),
        "A3": f1 + rng.normal(0, 0.003, n),
        "B1": 2 * f2 + rng.normal(0, 0.003, n),
        "B2": 2 * f2 + rng.normal(0, 0.003, n),
        "C": rng.normal(0, 0.004, n),
    }
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame(data, index=idx)


@pytest.mark.parametrize("name", list(pf.ALLOCATORS))
def test_weights_long_only_and_sum_to_one(name):
    cov, corr = pf.estimate(make_returns())
    w = pf.ALLOCATORS[name](cov, corr)
    assert w.index.equals(cov.index)
    assert (w >= -1e-12).all()
    assert w.sum() == pytest.approx(1.0)


def test_hrp_two_assets_equals_inverse_variance():
    # With two assets, HRP's single bisection is exactly inverse-variance.
    r = make_returns()[["A1", "C"]]
    cov, corr = pf.estimate(r)
    assert np.allclose(pf.hrp_weights(cov, corr), pf.inverse_variance_weights(cov))


def test_hrp_clusters_correlated_blocks():
    cov, corr = pf.estimate(make_returns())
    labels = pf.cluster_labels(corr, k=3, linkage_method="average")
    assert labels["A1"] == labels["A2"] == labels["A3"]
    assert labels["B1"] == labels["B2"]
    assert labels["A1"] != labels["B1"] != labels["C"]


def test_hrp_reproduces_pilot_order_of_magnitude():
    # Uncorrelated assets: HRP should be close to inverse variance.
    rng = np.random.default_rng(1)
    r = pd.DataFrame(rng.normal(0, [0.01, 0.02, 0.03, 0.04], (5000, 4)), columns=list("wxyz"))
    cov, corr = pf.estimate(r)
    assert np.allclose(pf.hrp_weights(cov, corr), pf.inverse_variance_weights(cov), atol=0.02)


def test_distance_metric_bounds():
    corr = pd.DataFrame([[1, -1, 0], [-1, 1, 0.5], [0, 0.5, 1]], index=list("abc"), columns=list("abc"))
    d = pf.correlation_distance(corr)
    assert d.loc["a", "b"] == pytest.approx(1.0)
    assert d.loc["a", "c"] == pytest.approx(np.sqrt(0.5))
    assert (np.diag(d) == 0).all()


def test_risk_contributions_sum_to_one():
    cov, corr = pf.estimate(make_returns())
    rc = pf.risk_contributions(pf.hrp_weights(cov, corr), cov)
    assert rc.sum() == pytest.approx(1.0)


def test_backtest_no_lookahead():
    """Changing returns *after* a rebalance date must not change that date's weights."""
    r = make_returns(800)
    res1 = bt.run(r, pf.hrp_weights, "HRP", lookback=200, freq="M", cost_bps=0)
    r2 = r.copy()
    cut = res1.weights.index[2]
    r2.loc[r2.index > cut] *= 5.0
    res2 = bt.run(r2, pf.hrp_weights, "HRP", lookback=200, freq="M", cost_bps=0)
    pd.testing.assert_series_equal(res1.weights.loc[cut], res2.weights.loc[cut])


def test_static_buy_and_hold_matches_asset():
    r = make_returns(400)
    res = bt.static_mix(r, {"A1": 1.0}, "A1 only")
    assert np.allclose(res.returns.values, r["A1"].loc[res.returns.index].values)


def test_costs_reduce_returns():
    r = make_returns(800)
    a = bt.run(r, pf.hrp_weights, "a", lookback=200, cost_bps=0)
    b = bt.run(r, pf.hrp_weights, "b", lookback=200, cost_bps=50)
    assert (1 + b.returns).prod() < (1 + a.returns).prod()


def test_vol_target_scales_risk():
    r = make_returns(1500)
    lo = bt.run(r, pf.hrp_weights, "lo", lookback=250, target_vol=0.05, cost_bps=0)
    hi = bt.run(r, pf.hrp_weights, "hi", lookback=250, target_vol=0.15, cost_bps=0)
    ratio = hi.returns.std() / lo.returns.std()
    assert 2.0 < ratio < 4.0


def test_adjusted_rand():
    a = pd.Series([1, 1, 2, 2, 3], index=list("abcde"))
    assert bt.adjusted_rand(a, a) == pytest.approx(1.0)
    b = pd.Series([5, 5, 7, 7, 9], index=list("abcde"))  # relabelled
    assert bt.adjusted_rand(a, b) == pytest.approx(1.0)


# --------------------------------------------------------------------------
# Turnover penalty
# --------------------------------------------------------------------------
TARGET = pd.Series([0.5, 0.3, 0.2], index=["a", "b", "c"])
CURRENT = pd.Series([0.4, 0.35, 0.25], index=["a", "b", "c"])


def _turnover(w, c):
    names = w.index.union(c.index)
    return 0.5 * (w.reindex(names, fill_value=0) - c.reindex(names, fill_value=0)).abs().sum()


@pytest.mark.parametrize("kind,strength", [("l1", 0.0), ("l1", 0.01), ("l1", 0.05), ("l1", 1.0),
                                           ("l2", 0.5), ("l2", 4.0)])
def test_penalized_weights_feasible(kind, strength):
    w = bt.penalized_weights(TARGET, CURRENT, kind, strength)
    assert w.sum() == pytest.approx(1.0)
    assert (w >= -1e-12).all()


def test_penalty_zero_trades_to_target_and_large_l1_freezes():
    assert bt.penalized_weights(TARGET, CURRENT, "l1", 0.0).equals(TARGET.astype(float))
    frozen = bt.penalized_weights(TARGET, CURRENT, "l1", 1.0)
    assert np.allclose(frozen.values, CURRENT.values)


def test_penalty_turnover_falls_as_strength_rises():
    for kind, grid in [("l1", [0.0, 0.01, 0.02, 0.05]), ("l2", [0.0, 0.5, 2.0, 8.0])]:
        t = [_turnover(bt.penalized_weights(TARGET, CURRENT, kind, s), CURRENT) for s in grid]
        assert all(a >= b - 1e-12 for a, b in zip(t, t[1:])), (kind, t)
        assert t[-1] < t[0]


def test_l2_penalty_is_partial_rebalance():
    w = bt.penalized_weights(TARGET, CURRENT, "l2", 1.0)     # half way
    assert np.allclose(w.values, (0.5 * (TARGET + CURRENT)).values)


def test_penalty_handles_assets_leaving_and_entering():
    cur = pd.Series([0.6, 0.4], index=["a", "old"])
    tgt = pd.Series([0.5, 0.5], index=["a", "new"])
    w = bt.penalized_weights(tgt, cur, "l1", 0.01)
    assert set(w.index) == {"a", "new", "old"}
    assert w.sum() == pytest.approx(1.0)
    assert w["new"] > 0


def test_backtest_penalty_cuts_turnover_and_keeps_no_lookahead():
    R = make_returns(900)
    base = bt.run(R, pf.hrp_weights, "HRP", lookback=126, freq="M", cost_bps=10)
    pen = bt.run(R, pf.hrp_weights, "HRP", lookback=126, freq="M", cost_bps=10,
                 penalty="l1", penalty_strength=0.02)
    assert pen.turnover.iloc[1:].mean() < base.turnover.iloc[1:].mean()
    assert pen.returns.index.equals(base.returns.index)
    # Changing returns after a date must not change penalized returns before it.
    R2 = R.copy()
    R2.iloc[700:] *= -3
    pen2 = bt.run(R2, pf.hrp_weights, "HRP", lookback=126, freq="M", cost_bps=10,
                  penalty="l1", penalty_strength=0.02)
    cut = R.index[699]
    pd.testing.assert_series_equal(pen.returns.loc[:cut], pen2.returns.loc[:cut])
