"""Reproduce every table and figure in REPORT.md.

Usage:
    python scripts/run_all.py            # uses cached data in data/
    python scripts/run_all.py --refresh  # re-download from Yahoo Finance

Outputs go to results/figures/*.png, results/tables/*.csv and
results/summary.json (key numbers quoted in the report).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hrp import analysis as an  # noqa: E402
from hrp import backtest as bt  # noqa: E402
from hrp import data  # noqa: E402
from hrp import plots as pl  # noqa: E402
from hrp import portfolio as pf  # noqa: E402
from hrp.universe import (ASSET_CLASS, CASH, CLASS_COLORS, GFC_ACUTE, GFC_CRISIS,  # noqa: E402
                          GFC_EVENTS, GFC_POST, GFC_PRE, MULTI_ASSET_2007,
                          MULTI_ASSET_CRYPTO, OTHER_STRESS, PILOT, UNIVERSES)

plt = pl.plt
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
SUMMARY: dict = {}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tab(df: pd.DataFrame, name: str, round_=4):
    df.round(round_).to_csv(TAB / f"{name}.csv")
    return df


# =============================================================================
# 1. Data validation & EDA
# =============================================================================
def section_data(P, R, V):
    log("1. data & EDA")
    data.clean_prices(data.load_raw())  # populates data.INTERPOLATED
    cov = data.coverage_report(P)
    tab(cov, "01_coverage")
    desc = an.describe(R)
    tab(desc, "02_descriptive_stats")
    _, flags = data.compute_returns(P, fix_bad_ticks=False)
    bad = [(d.date().isoformat(), c) for c in flags for d in flags.index[flags[c]]]
    SUMMARY["data"] = {"n_assets": P.shape[1], "first_date": str(P.index[0].date()),
                       "last_date": str(P.index[-1].date()), "n_days": len(P),
                       "bad_ticks_repaired": bad,
                       "interpolated": {k: [str(x) for x in v] for k, v in data.INTERPOLATED.items()}}

    # Pilot check: the original 4-stock numbers reproduce on the new pipeline.
    pr = R[PILOT].loc["2007-01-04":"2016-03-01"]
    cv, cr = pf.estimate(pr)
    SUMMARY["pilot_hrp_weights_2007_2016"] = pf.hrp_weights(cv, cr).round(4).to_dict()

    # Fig 1: coverage timeline
    fig, ax = plt.subplots(figsize=(9, 8))
    for i, c in enumerate(P.columns[::-1]):
        s = P[c].dropna()
        ax.barh(i, (s.index[-1] - s.index[0]).days, left=s.index[0], height=0.7,
                color=pl.class_color(c))
    ax.set_yticks(range(P.shape[1]), P.columns[::-1], fontsize=7)
    ax.set_title("Data coverage by asset (NYSE trading days, 2005-2026)")
    pl.class_legend(ax, loc="lower left", fontsize=7)
    ax.grid(axis="y", visible=False)
    pl.save(fig, FIG / "01_coverage.png")

    # Fig 2: risk & tails by asset
    d = desc.sort_values("ann_vol")
    fig, axes = plt.subplots(1, 2, figsize=(11, 8), sharey=True)
    y = np.arange(len(d))
    cols = [pl.class_color(c) for c in d.index]
    axes[0].barh(y, d["ann_vol"].astype(float), color=cols, height=0.7)
    axes[0].set_yticks(y, d.index, fontsize=7)
    axes[0].set_title("Annualised volatility")
    pl.pct_axis(axes[0], "x")
    axes[1].barh(y, d["tail_ratio"].astype(float), color=cols, height=0.7)
    axes[1].axvline(1, color=pl.TEXT2, ls="--", lw=1)
    axes[1].set_title("|z|>3 days vs. Normal expectation (x)")
    axes[1].text(1.05, len(d) - 1, "Normal = 1x", fontsize=7, color=pl.TEXT2, va="top")
    for a in axes:
        a.grid(axis="y", visible=False)
    pl.class_legend(axes[0], loc="lower right", fontsize=7)
    fig.suptitle("Every asset class is fat-tailed; crypto is ~4x more volatile than equities", fontweight="bold")
    pl.save(fig, FIG / "02_vol_and_tails.png")
    by_class = desc.groupby("class")[["ann_vol", "excess_kurtosis", "tail_ratio"]].median()
    tab(by_class, "02b_class_medians")
    SUMMARY["class_medians"] = by_class.astype(float).round(3).to_dict(orient="index")


# =============================================================================
# 2. Cross-asset structure & complementary assets
# =============================================================================
def section_complements(P, R, V):
    log("2. cross-asset correlations & complementary assets")
    univ = [c for c in MULTI_ASSET_CRYPTO]
    w = R[univ].loc["2018-01-01":].dropna()
    cov, corr = pf.estimate(w)
    link = pf.tree(corr, "single")
    order = pf.quasi_diag_order(link, list(corr.index))
    tab(corr.loc[order, order], "03_corr_multiasset_crypto_2018plus")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.15, 1]})
    im = pl.corr_heatmap(axes[0], corr.loc[order, order], title="Correlation, HRP (quasi-diagonal) order, 2018-2026")
    fig.colorbar(im, ax=axes[0], fraction=0.04)
    pl.dendro(axes[1], link, list(corr.index), "Single-linkage dendrogram")
    pl.save(fig, FIG / "03_corr_dendrogram_crypto.png")

    cls_corr = an.class_average_corr(corr)
    tab(cls_corr, "04_class_average_corr_2018plus")
    fig, ax = plt.subplots(figsize=(6, 5))
    pl.corr_heatmap(ax, cls_corr.astype(float), annotate=True, title="Average correlation within / between classes")
    pl.save(fig, FIG / "04_class_corr.png")

    # Tail dependence vs SPY over the longest common history of each pair.
    td = an.tail_dependence(R.drop(columns=[CASH]), "SPY", 0.05)
    tab(td, "05_tail_dependence_vs_SPY")
    SUMMARY["tail_dependence"] = td[["class", "corr_all", "corr_tail", "beta_tail",
                                     "mean_on_worst_1pct", "hit_rate_worst_1pct", "role"]] \
        .assign(**{k: lambda d, k=k: d[k].astype(float).round(3) for k in
                   ["corr_all", "corr_tail", "beta_tail", "mean_on_worst_1pct", "hit_rate_worst_1pct"]}) \
        .to_dict(orient="index")

    fig, ax = plt.subplots(figsize=(9, 9))
    d = td.sort_values("beta_tail")
    y = np.arange(len(d))
    ax.barh(y, d["beta_tail"].astype(float), color=[pl.class_color(c) for c in d.index], height=0.7)
    ax.set_yticks(y, [f"{c}  ({r})" for c, r in zip(d.index, d["role"])], fontsize=7)
    ax.axvline(0, color=pl.TEXT, lw=0.8)
    ax.axvline(1, color=pl.TEXT2, lw=0.8, ls="--")
    ax.set_xlabel("beta to SPY on SPY's worst 5% of days")
    ax.set_title("Who protects you in an equity sell-off? Tail beta to the S&P 500")
    ax.grid(axis="y", visible=False)
    pl.class_legend(ax, loc="lower right", fontsize=7)
    pl.save(fig, FIG / "05_tail_beta.png")

    # How relationships trend: yearly correlation with SPY.
    focus = ["TLT", "IEF", "TIP", "LQD", "HYG", "GLD", "USO", "DBC", "JPY", "CHF", "EUR", "AUD",
             "DXY", "EEM", "XLU", "VNQ", "BTC", "ETH"]
    yc = an.yearly_correlation(R[focus + ["SPY"]], "SPY")[focus]
    tab(yc, "06_yearly_corr_with_SPY")
    fig, ax = plt.subplots(figsize=(11, 6.5))
    im = ax.imshow(yc.T.values.astype(float), cmap=pl.DIVERGING, vmin=-1, vmax=1, aspect="auto")
    ax.set_yticks(range(len(focus)), focus)
    for t in ax.get_yticklabels():
        t.set_color(pl.class_color(t.get_text()))
    ax.set_xticks(range(len(yc)), yc.index, rotation=90)
    for i in range(len(focus)):
        for j in range(len(yc)):
            v = yc.iloc[j, i]
            if pd.notna(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6,
                        color="white" if abs(v) > 0.6 else pl.TEXT)
    ax.grid(False)
    ax.set_title("Calendar-year correlation with SPY: hedges are regime-dependent")
    fig.colorbar(im, ax=ax, fraction=0.03)
    pl.save(fig, FIG / "06_yearly_corr_with_spy.png")
    SUMMARY["yearly_corr_spy"] = {c: yc[c].dropna().round(2).to_dict() for c in ["TLT", "GLD", "JPY", "BTC", "AUD"]}

    # Rolling correlations of key pairs (small multiples, shared y-axis).
    pairs = [("SPY", "TLT"), ("SPY", "GLD"), ("SPY", "JPY"), ("SPY", "AUD"),
             ("SPY", "BTC"), ("BTC", "GLD"), ("SPY", "USO"), ("GLD", "DXY")]
    fig, axes = plt.subplots(4, 2, figsize=(12, 10), sharey=True)
    rc_summary = {}
    for ax, (a, b) in zip(axes.flat, pairs):
        rc = an.rolling_corr(R, a, b, 126)
        ax.plot(rc.index, rc.values, color=pl.class_color(b), lw=1.2)
        ax.axhline(0, color=pl.TEXT2, lw=0.6)
        pl.shade(ax, *GFC_CRISIS)
        pl.shade(ax, *OTHER_STRESS["2020 COVID crash"])
        pl.shade(ax, *OTHER_STRESS["2022 inflation / rates"])
        ax.set_title(f"{a} vs {b}", fontsize=10)
        ax.set_ylim(-1, 1)
        rc_summary[f"{a}-{b}"] = {"mean": round(float(rc.mean()), 3), "min": round(float(rc.min()), 3),
                                  "max": round(float(rc.max()), 3), "last": round(float(rc.dropna().iloc[-1]), 3)}
    fig.suptitle("6-month rolling correlations (grey = 2007-09 GFC, 2020 COVID, 2022 rate shock)", fontweight="bold")
    fig.tight_layout()
    pl.save(fig, FIG / "07_rolling_corr_pairs.png")
    SUMMARY["rolling_corr_pairs"] = rc_summary

    comps = {}
    for a in ["SPY", "BTC", "GLD", "TLT"]:
        bc = an.best_complements(R.drop(columns=[CASH]), a, 6)
        tab(bc, f"08_best_complements_{a}")
        comps[a] = bc[["class", "mean_rolling_corr", "sd_rolling_corr", "share_negative"]] \
            .assign(mean_rolling_corr=lambda d: d.mean_rolling_corr.astype(float).round(3),
                    sd_rolling_corr=lambda d: d.sd_rolling_corr.astype(float).round(3),
                    share_negative=lambda d: d.share_negative.astype(float).round(3)).to_dict(orient="index")
    SUMMARY["best_complements"] = comps


# =============================================================================
# 3. 2008 Global Financial Crisis deep dive
# =============================================================================
def section_gfc(P, R, V):
    log("3. GFC deep dive")
    out = {}
    univ = [c for c in R.columns if ASSET_CLASS[c] != "Crypto"]
    Rg = R[univ]
    zs = an.static_z(Rg)
    ze = an.ewma_z(Rg)

    # --- outliers by year: static vs volatility-adjusted -----------------
    ys = an.outlier_counts_by_year(zs)
    ye = an.outlier_counts_by_year(ze)
    tab(ys, "09_outliers_by_year_static")
    tab(ye, "09_outliers_by_year_ewma")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, df, ttl in [(axes[0], ys, "Static z (full-sample SD), as in the pilot"),
                        (axes[1], ye, "Volatility-adjusted z (EWMA, lambda=0.94)")]:
        bottom = np.zeros(len(df))
        for c in [k for k in CLASS_COLORS if k in df]:
            ax.bar(df.index, df[c], bottom=bottom, color=CLASS_COLORS[c], label=c,
                   edgecolor="white", linewidth=0.5)
            bottom += df[c].values
        ax.set_title(ttl)
        ax.set_ylabel("asset-days with |z| > 3")
        ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Static z-scores say '2008 is the outlier'; volatility-adjusted z-scores spread surprises across years",
                 fontweight="bold")
    pl.save(fig, FIG / "09_outliers_by_year.png")
    tot_s, tot_e = ys.sum(axis=1), ye.sum(axis=1)
    out["static_outliers_2008"] = int(tot_s.loc[2008])
    out["static_outliers_share_2008_2009"] = round(float(tot_s.loc[[2008, 2009]].sum() / tot_s.sum()), 3)
    out["ewma_outliers_2008"] = int(tot_e.loc[2008])
    out["ewma_outliers_share_2008_2009"] = round(float(tot_e.loc[[2008, 2009]].sum() / tot_e.sum()), 3)
    out["static_outliers_by_year"] = tot_s.astype(int).to_dict()
    out["ewma_outliers_by_year"] = tot_e.astype(int).to_dict()

    # --- the most extreme days of the crisis -----------------------------
    od_s = an.outlier_days(Rg, zs, V, "2007-01-01", "2009-12-31", top=25)
    od_e = an.outlier_days(Rg, ze, V, "2007-01-01", "2009-12-31", top=25)
    tab(od_s, "10_gfc_outlier_days_static")
    tab(od_e, "10_gfc_outlier_days_ewma")
    out["top_static_days"] = [{"date": str(d.date()), "n": int(r.n_flagged), "SPY": round(float(r.SPY), 4),
                               "VIX": round(float(r.VIX), 1), "event": r.event}
                              for d, r in od_s.head(10).iterrows()]
    out["top_ewma_days"] = [{"date": str(d.date()), "n": int(r.n_flagged), "SPY": round(float(r.SPY), 4),
                             "VIX": round(float(r.VIX), 1), "event": r.event, "assets": r.assets}
                            for d, r in od_e.head(10).iterrows()]
    # How many 2008 static outliers survive the volatility adjustment?
    s08 = (zs.loc["2008"].abs() > 3)
    e08 = (ze.loc["2008"].abs() > 3)
    out["static_2008_flags_still_flagged_after_ewma"] = round(float((s08 & e08).sum().sum() / s08.sum().sum()), 3)
    # Jumps that came *before* the panic: EWMA outliers Jan 2007 - Aug 2008
    early = (ze.loc["2007-01-01":"2008-08-31"].abs() > 3).sum().sort_values(ascending=False)
    out["ewma_flags_before_lehman_top_assets"] = early.head(8).astype(int).to_dict()

    # --- Fat tails: Normal vs Student-t -----------------------------------
    nt = pd.DataFrame({c: an.normal_vs_t_fit(R[c]) for c in ["SPY", "XLF", "C", "BAC", "JPM", "TLT", "GLD", "JPY", "AUD", "USO", "BTC"]}).T
    nt["empirical / normal"] = nt["p_empirical"] / nt["p_normal"]
    tab(nt, "11_normal_vs_t")
    out["normal_vs_t"] = nt.round(4).to_dict(orient="index")

    # --- Crisis timeline ---------------------------------------------------
    sel = ["SPY", "XLF", "C", "TLT", "GLD", "JPY", "AUD", "USO", "EEM"]
    px = P[sel].loc["2007-06-01":"2009-12-31"]
    px = px / px.loc[GFC_CRISIS[0]] * 100
    fig, ax = plt.subplots(figsize=(13, 6))
    for c in sel:
        ax.plot(px.index, px[c], color=pl.class_color(c), lw=1.8 if c in ("SPY", "TLT", "JPY") else 1.1,
                ls="-" if c not in ("C", "XLF", "EEM", "AUD") else "--")
        ax.text(px.index[-1] + pd.Timedelta(days=5), px[c].iloc[-1], c, fontsize=8, va="center",
                color=pl.TEXT)
    marked = ["2007-08-09", "2008-03-14", "2008-09-15", "2008-09-29", "2008-10-13", "2008-11-24", "2009-03-09"]
    notes = []
    for i, d in enumerate(marked, 1):
        ax.axvline(pd.Timestamp(d), color=pl.TEXT2, lw=0.7, ls=":")
        ax.text(pd.Timestamp(d), 225, str(i), fontsize=8, color=pl.TEXT, ha="center", va="bottom",
                bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec=pl.TEXT2, lw=0.6))
        notes.append(f"{i}  {d}  {GFC_EVENTS[d]}")
    ax.text(0.01, 0.02, "\n".join(notes), transform=ax.transAxes, fontsize=7.5, color=pl.TEXT,
            va="bottom", bbox=dict(fc="white", ec="#dddddd", lw=0.6))
    pl.shade(ax, *GFC_ACUTE)
    ax.set_yscale("log")
    ax.set_yticks([3, 5, 10, 25, 50, 75, 100, 150, 200], ["3", "5", "10", "25", "50", "75", "100", "150", "200"])
    ax.set_ylim(2.2, 260)
    ax.set_ylabel("Index (9 Oct 2007 = 100, log scale)")
    ax.set_title("The 2008 crisis across asset classes: banks and oil collapse, Treasuries and the yen rally")
    pl.save(fig, FIG / "12_gfc_timeline.png")

    ddw = an.period_drawdown(P[univ], "2007-10-09", "2009-03-31").sort_values()
    rw = an.period_return(R[univ], *GFC_CRISIS).sort_values()
    gfc_tab = pd.DataFrame({"class": [ASSET_CLASS[c] for c in rw.index], "return_peak_to_trough": rw,
                            "max_drawdown": ddw.reindex(rw.index)})
    tab(gfc_tab, "13_gfc_asset_returns")
    out["gfc_returns"] = rw.round(3).to_dict()

    fig, ax = plt.subplots(figsize=(9, 8.5))
    y = np.arange(len(rw))
    ax.barh(y, rw.values, color=[pl.class_color(c) for c in rw.index], height=0.7)
    ax.set_yticks(y, rw.index, fontsize=7)
    ax.axvline(0, color=pl.TEXT, lw=0.8)
    pl.pct_axis(ax, "x")
    ax.set_title("Total return, S&P 500 peak to trough (9 Oct 2007 - 9 Mar 2009)")
    ax.grid(axis="y", visible=False)
    pl.class_legend(ax, [c for c in CLASS_COLORS if c != "Crypto"], loc="lower right", fontsize=7)
    pl.save(fig, FIG / "13_gfc_returns.png")

    # --- Correlation regime: "correlations go to 1" ----------------------
    ra = an.rolling_avg_corr_and_absorption(R[MULTI_ASSET_2007].loc["2006-06-01":], 63, 5)
    eq = [c for c in MULTI_ASSET_2007 if ASSET_CLASS[c] in ("Equity", "Equity ETF", "Real Estate")]
    ra_eq = an.rolling_avg_corr_and_absorption(R[eq].loc["2006-06-01":], 63, 5)
    tab(ra, "14_rolling_absorption_multiasset")
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    axes[0].plot(ra_eq.index, ra_eq["avg_corr"], color=CLASS_COLORS["Equity"], label="within equities")
    axes[0].plot(ra.index, ra["avg_corr"], color=CLASS_COLORS["Bond"], label="whole multi-asset universe")
    axes[0].set_title("Average pairwise correlation (63-day window)")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[1].plot(ra.index, ra["absorption_pc1"], color="#2370cd")
    axes[1].set_title("Absorption ratio: share of variance explained by the first principal component")
    pl.pct_axis(axes[1])
    axes[2].plot(V.loc["2006-06-01":].index, V.loc["2006-06-01":].values, color=pl.TEXT2, lw=1)
    axes[2].set_title("VIX")
    for ax in axes:
        pl.shade(ax, *GFC_CRISIS)
        for k in ["2011 euro / US downgrade", "2020 COVID crash", "2022 inflation / rates"]:
            pl.shade(ax, *OTHER_STRESS[k])
    fig.tight_layout()
    pl.save(fig, FIG / "14_absorption_ratio.png")
    def per(df, a, b):
        return df.loc[a:b].mean()
    out["avg_corr_equities"] = {k: round(float(per(ra_eq, *v)["avg_corr"]), 3)
                                for k, v in {"pre": GFC_PRE, "crisis": GFC_CRISIS, "acute": GFC_ACUTE, "post": GFC_POST}.items()}
    out["absorption_multi"] = {k: round(float(per(ra, *v)["absorption_pc1"]), 3)
                               for k, v in {"pre": GFC_PRE, "crisis": GFC_CRISIS, "acute": GFC_ACUTE, "post": GFC_POST}.items()}
    out["absorption_peak"] = {"date": str(ra["absorption_pc1"].idxmax().date()),
                              "value": round(float(ra["absorption_pc1"].max()), 3)}

    # --- Clusters before / during / after ----------------------------------
    sub = ["MSFT", "AAPL", "IBM", "SBUX", "JPM", "BAC", "XOM", "JNJ", "PG", "WMT",
           "EFA", "EEM", "VNQ", "TLT", "IEF", "LQD", "TIP", "GLD", "SLV", "USO",
           "EUR", "AUD", "JPY", "CHF"]
    periods = {"Pre-crisis (Oct 2006 - Oct 2007)": ("2006-10-09", "2007-10-08"),
               "Crisis (Oct 2007 - Mar 2009)": GFC_CRISIS,
               "Recovery (Mar 2009 - Dec 2010)": GFC_POST}
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), sharey=True)
    reg_cls = {}
    for ax, (ttl, (a, b)) in zip(axes, periods.items()):
        w = R[sub].loc[a:b].dropna(axis=1)
        _, c = pf.estimate(w)
        link = pf.tree(c, "average")
        pl.dendro(ax, link, list(c.index), ttl)
        cc = an.class_average_corr(c)
        reg_cls[ttl] = cc
        tab(cc, f"15_class_corr_{a[:4]}_{b[:4]}")
    for ax in axes[1:]:
        ax.set_ylabel("")
    fig.suptitle("Cluster structure across the crisis (average linkage; labels coloured by asset class)", fontweight="bold")
    fig.tight_layout()
    pl.save(fig, FIG / "15_gfc_dendrograms.png")
    keys = list(periods)
    out["class_corr_regimes"] = {
        k: {"equity-equity": round(float(reg_cls[k].loc["Equity", "Equity"]), 3),
            "equity-bond": round(float(reg_cls[k].loc["Equity", "Bond"]), 3),
            "equity-commodity": round(float(reg_cls[k].loc["Equity", "Commodity"]), 3),
            "equity-FX": round(float(reg_cls[k].loc["Equity", "FX"]), 3),
            "bond-commodity": round(float(reg_cls[k].loc["Bond", "Commodity"]), 3)} for k in keys}
    # per-asset FX correlation with equities in the crisis (JPY flips sign vs AUD)
    w = R[sub].loc[GFC_CRISIS[0]:GFC_CRISIS[1]]
    out["fx_corr_with_SPY_crisis"] = R[["SPY", "EUR", "AUD", "JPY", "CHF", "GBP", "CAD"]].loc[GFC_CRISIS[0]:GFC_CRISIS[1]] \
        .corr()["SPY"].drop("SPY").round(3).to_dict()

    # --- Does winsorising the outliers change HRP? --------------------------
    win = R[MULTI_ASSET_2007].loc["2008-01-01":"2008-12-31"].dropna(axis=1)
    rob = {}
    for m in ["sample", "winsorized", "ledoit_wolf"]:
        cv, cr = pf.estimate(win, m)
        rob[m] = pf.hrp_weights(cv, cr)
    rob = pd.DataFrame(rob)
    tab(rob, "16_hrp_weights_2008_estimators")
    rob_cls = rob.groupby(lambda c: ASSET_CLASS[c]).sum()
    out["hrp_2008_weights_by_class_estimator"] = rob_cls.round(3).to_dict()
    out["hrp_2008_weight_l1_diff_winsor_vs_sample"] = round(float((rob["winsorized"] - rob["sample"]).abs().sum() / 2), 3)

    SUMMARY["gfc"] = out


# =============================================================================
# 4. Walk-forward backtests on several universes
# =============================================================================
def run_strategies(R, univ, start=None, end=None, target_vol=None, lookback=252, freq="M",
                   cost=10, linkage="single", cov_method="sample", include_static=True):
    res = []
    for n, f in pf.ALLOCATORS.items():
        name = n if not target_vol else f"{n} (10% vol)"
        res.append(bt.run(R[univ], f, name, lookback=lookback, freq=freq, cost_bps=cost,
                          start=start, end=end, target_vol=target_vol, cash=R[CASH],
                          linkage_method=linkage, cov_method=cov_method))
    if include_static:
        res.append(bt.static_mix(R, {"SPY": 0.6, "IEF": 0.4}, "60/40", start=start, end=end))
        res.append(bt.static_mix(R, {"SPY": 1.0}, "SPY", start=start, end=end))
    return bt.align(res)


def section_backtests(P, R, V):
    log("4. walk-forward backtests")
    out = {}
    all_res = {}
    for uname, univ in UNIVERSES.items():
        log(f"   universe: {uname}")
        start = "2018-01-01" if "crypto" in uname else None
        res = run_strategies(R, univ, start=start)
        res_tv = run_strategies(R, univ, start=start, target_vol=0.10, include_static=False)
        res_all = bt.align(res + res_tv)
        m = bt.metrics_table(res_all)
        tab(m, f"20_metrics_{uname.split(' ')[0].lower()}{'_crypto' if 'crypto' in uname else ''}")
        out[uname] = {"period": f"{res_all[0].returns.index[0].date()} to {res_all[0].returns.index[-1].date()}",
                      "metrics": m.astype(float).round(4).to_dict(orient="index")}
        all_res[uname] = res_all

    # Figures for the two multi-asset universes
    for uname, fname in [("Multi-asset (2007+)", "21_multiasset"), ("Multi-asset + crypto (2017+)", "22_crypto")]:
        res = all_res[uname]
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
        for r in res:
            if "(10% vol)" in r.name and not r.name.startswith("HRP"):
                continue
            wealth = (1 + r.returns).cumprod()
            ls = ":" if "(10% vol)" in r.name else "-"
            axes[0].plot(wealth.index, wealth, color=pl.strat_color(r.name), ls=ls, label=r.name,
                         lw=2.2 if r.name.startswith("HRP") else 1.3)
            dd = bt.drawdown(r.returns)
            axes[1].plot(dd.index, dd, color=pl.strat_color(r.name), ls=ls, lw=1)
        axes[0].set_yscale("log")
        axes[0].set_ylabel("growth of $1 (log)")
        axes[0].legend(fontsize=8, ncol=4, loc="upper left")
        axes[0].set_title(f"Walk-forward backtest - {uname} (252-day lookback, monthly rebalance, 10 bp costs)")
        axes[1].set_title("Drawdown")
        pl.pct_axis(axes[1])
        for ax in axes:
            pl.shade(ax, *GFC_CRISIS)
            pl.shade(ax, *OTHER_STRESS["2020 COVID crash"])
            pl.shade(ax, *OTHER_STRESS["2022 inflation / rates"])
        fig.tight_layout()
        pl.save(fig, FIG / f"{fname}_backtest.png")

        hrp = next(r for r in res if r.name == "HRP")
        ew = next(r for r in res if r.name == "Equal weight")
        ivp = next(r for r in res if r.name == "Inverse variance")
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
        for ax, r in zip(axes, [hrp, ivp, ew]):
            cols = pl.stacked_class_weights(ax, r.weights, f"{r.name}: weight by asset class")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=8, bbox_to_anchor=(0.5, -0.04))
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        pl.save(fig, FIG / f"{fname}_class_weights.png")
        out[uname]["avg_class_weights"] = {
            r.name: r.weights.T.groupby(lambda c: ASSET_CLASS[c]).sum().T.mean().round(3).to_dict()
            for r in [hrp, ivp, ew, next(x for x in res if x.name == "Min variance")]}
        # risk contribution by class of HRP at last rebalance
        last = hrp.weights.index[-1]
        loc = R.index.get_loc(last)
        wnd = R[hrp.weights.columns].iloc[loc - 251: loc + 1].dropna(axis=1)
        cv, _ = pf.estimate(wnd)
        rc = pf.risk_contributions(hrp.weights.loc[last].reindex(cv.index).fillna(0), cv)
        out[uname]["hrp_last_risk_contrib_by_class"] = rc.groupby(lambda c: ASSET_CLASS[c]).sum().round(3).to_dict()
        out[uname]["hrp_last_weights"] = hrp.weights.loc[last][lambda s: s > 0].sort_values(ascending=False).round(4).to_dict()

    # Stress-period scorecard (multi-asset 2007+ for GFC; crypto universe for later)
    rows = []
    periods = {"2008 GFC (peak-trough)": GFC_CRISIS, "GFC acute (Sep-Dec 2008)": GFC_ACUTE, **OTHER_STRESS}
    for pname, (a, b) in periods.items():
        for uname in ["Multi-asset (2007+)", "Multi-asset + crypto (2017+)"]:
            for r in all_res[uname]:
                rr = r.returns.loc[a:b]
                if len(rr) < 10:
                    continue
                rows.append({"period": pname, "universe": uname, "strategy": r.name,
                             "return": (1 + rr).prod() - 1, "max_dd": bt.drawdown(rr).min(),
                             "vol": rr.std() * np.sqrt(252)})
    stress = pd.DataFrame(rows)
    tab(stress, "23_stress_scorecard")
    out["stress"] = stress.round(4).to_dict(orient="records")

    # GFC zoom: strategy weights and wealth (multi-asset universe)
    res = all_res["Multi-asset (2007+)"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    for r in res:
        if "(10% vol)" in r.name and not r.name.startswith("HRP"):
            continue
        rr = r.returns.loc["2007-10-01":"2010-12-31"]
        w = (1 + rr).cumprod()
        axes[0].plot(w.index, w, color=pl.strat_color(r.name), ls=":" if "10%" in r.name else "-",
                     label=r.name, lw=2 if r.name.startswith("HRP") else 1.2)
    pl.shade(axes[0], *GFC_ACUTE)
    axes[0].legend(fontsize=7, ncol=2)
    axes[0].set_title("Strategies through the GFC (growth of $1 from Oct 2007)")
    hrp = next(r for r in res if r.name == "HRP")
    pl.stacked_class_weights(axes[1], hrp.weights.loc["2007-01-01":"2010-12-31"], "HRP weights by class, 2007-2010")
    pl.shade(axes[1], *GFC_ACUTE, color="#000000", alpha=0.08)
    axes[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    pl.save(fig, FIG / "24_gfc_strategies.png")

    SUMMARY["backtests"] = out
    return all_res


# =============================================================================
# 5. Crypto-specific
# =============================================================================
def section_crypto(P, R, V, all_res):
    log("5. crypto")
    out = {}
    crypto = ["BTC", "ETH", "SOL", "XRP", "ADA", "DOGE"]
    w = R[crypto].loc["2021-01-01":].dropna()
    out["avg_corr_within_crypto_2021plus"] = round(float(an.class_average_corr(w.corr()).iloc[0, 0]), 3)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for b, col in [("SPY", CLASS_COLORS["Equity ETF"]), ("QQQ", CLASS_COLORS["Equity"]),
                   ("GLD", CLASS_COLORS["Commodity"]), ("TLT", CLASS_COLORS["Bond"])]:
        rc = an.rolling_corr(R, "BTC", b, 126)
        axes[0].plot(rc.index, rc, color=col, lw=1.3, label=f"BTC vs {b}")
    axes[0].axhline(0, color=pl.TEXT2, lw=0.6)
    axes[0].legend(fontsize=8)
    axes[0].set_title("Bitcoin's 6-month rolling correlation with traditional assets")
    pl.shade(axes[0], *OTHER_STRESS["2020 COVID crash"])
    pl.shade(axes[0], *OTHER_STRESS["2022 inflation / rates"])
    res = all_res["Multi-asset + crypto (2017+)"]
    for r in res:
        if r.name in ("HRP", "Equal weight", "Inverse variance", "Min variance"):
            share = r.weights[[c for c in r.weights if ASSET_CLASS[c] == "Crypto"]].sum(axis=1)
            axes[1].plot(share.index, share, color=pl.strat_color(r.name), label=r.name)
            out[f"crypto_weight_mean_{r.name}"] = round(float(share.mean()), 4)
            # risk share of crypto for each strategy (avg over rebalances)
    axes[1].legend(fontsize=8)
    pl.pct_axis(axes[1], decimals=1)
    axes[1].set_title("Capital allocated to crypto (BTC + ETH)")
    fig.tight_layout()
    pl.save(fig, FIG / "25_crypto.png")

    # crypto risk contribution under HRP vs EW
    rcs = {}
    for r in res:
        if r.name not in ("HRP", "Equal weight", "Inverse variance"):
            continue
        vals = []
        for d in r.weights.index[::3]:
            loc = R.index.get_loc(d)
            wnd = R[r.weights.columns].iloc[loc - 251: loc + 1].dropna(axis=1)
            cv, _ = pf.estimate(wnd)
            rc = pf.risk_contributions(r.weights.loc[d].reindex(cv.index).fillna(0), cv)
            vals.append(rc[[c for c in rc.index if ASSET_CLASS[c] == "Crypto"]].sum())
        rcs[r.name] = round(float(np.mean(vals)), 4)
    out["crypto_risk_contribution_mean"] = rcs
    for y in [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]:
        g = R[["BTC", "SPY"]].loc[str(y)].dropna()
        out.setdefault("btc_spy_corr_by_year", {})[y] = round(float(g.corr().iloc[0, 1]), 3)
    # COVID crash day-by-day for BTC vs SPY vs GLD vs TLT
    a, b = OTHER_STRESS["2020 COVID crash"]
    out["covid_returns"] = an.period_return(R[["SPY", "BTC", "ETH", "GLD", "TLT", "JPY", "USO"]], a, b).round(3).to_dict()
    a, b = OTHER_STRESS["2022 inflation / rates"]
    out["2022_returns"] = an.period_return(R[["SPY", "QQQ", "BTC", "ETH", "GLD", "TLT", "IEF", "DXY", "USO"]], a, b).round(3).to_dict()
    SUMMARY["crypto"] = out


# =============================================================================
# 6. Sensitivity & cluster stability
# =============================================================================
def section_sensitivity(P, R, V):
    log("6. sensitivity")
    out = {}
    univ = MULTI_ASSET_2007
    rows = []
    for lb in [63, 126, 252, 504]:
        for fq in ["W", "M", "Q"]:
            for n in ["HRP", "Inverse variance", "Min variance"]:
                r = bt.run(R[univ], pf.ALLOCATORS[n], n, lookback=lb, freq=fq, start="2009-01-01")
                m = bt.metrics(r)
                rows.append({"lookback": lb, "rebalance": fq, "strategy": n, **m})
    sens = pd.DataFrame(rows)
    tab(sens, "30_sensitivity_lookback_freq")
    out["lookback_freq"] = sens[["lookback", "rebalance", "strategy", "Sharpe", "Volatility", "Max drawdown", "Turnover / yr"]] \
        .round(3).to_dict(orient="records")

    piv = sens[sens.strategy == "HRP"].pivot(index="lookback", columns="rebalance", values="Sharpe")[["W", "M", "Q"]]
    pivt = sens[sens.strategy == "HRP"].pivot(index="lookback", columns="rebalance", values="Turnover / yr")[["W", "M", "Q"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, d, ttl, fmt in [(axes[0], piv, "HRP Sharpe ratio", "{:.2f}"), (axes[1], pivt, "HRP turnover per year", "{:.1f}x")]:
        im = ax.imshow(d.values.astype(float), cmap=pl.LinearSegmentedColormap.from_list("b", ["#cce3fd", "#0f4a96"]), aspect="auto")
        ax.set_xticks(range(3), ["Weekly", "Monthly", "Quarterly"])
        ax.set_yticks(range(len(d)), [f"{x}d" for x in d.index])
        ax.set_ylabel("lookback")
        for i in range(d.shape[0]):
            for j in range(d.shape[1]):
                v = d.values[i, j]
                ax.text(j, i, fmt.format(v), ha="center", va="center",
                        color="white" if v > np.nanmean(d.values) else pl.TEXT)
        ax.set_title(ttl)
        ax.grid(False)
    fig.suptitle("Sensitivity on the multi-asset universe, 2009-2026", fontweight="bold")
    fig.tight_layout()
    pl.save(fig, FIG / "30_sensitivity.png")

    rows = []
    for lk in ["single", "average", "complete", "ward"]:
        for cm in ["sample", "ledoit_wolf", "winsorized"]:
            r = bt.run(R[univ], pf.hrp_weights, "HRP", linkage_method=lk, cov_method=cm)
            rows.append({"linkage": lk, "cov": cm, **bt.metrics(r)})
    lk = pd.DataFrame(rows)
    tab(lk, "31_sensitivity_linkage_cov")
    out["linkage_cov"] = lk[["linkage", "cov", "Sharpe", "Volatility", "Max drawdown", "Turnover / yr", "Effective N"]] \
        .round(3).to_dict(orient="records")

    # Transaction costs: does the ranking change?
    rows = []
    for c in [0, 10, 25, 50]:
        for n, f in pf.ALLOCATORS.items():
            r = bt.run(R[univ], f, n, cost_bps=c)
            rows.append({"cost_bps": c, "strategy": n, **bt.metrics(r)})
    cst = pd.DataFrame(rows)
    tab(cst, "32_sensitivity_costs")
    out["costs"] = cst.pivot(index="strategy", columns="cost_bps", values="Sharpe").round(3).to_dict()

    # Universe ablation: what does each asset class add to HRP?
    rows = []
    base = [c for c in MULTI_ASSET_2007]
    variants = {"All classes": base,
                "No FX": [c for c in base if ASSET_CLASS[c] != "FX"],
                "No commodities": [c for c in base if ASSET_CLASS[c] != "Commodity"],
                "No bonds": [c for c in base if ASSET_CLASS[c] != "Bond"],
                "Equities only": [c for c in base if ASSET_CLASS[c] in ("Equity", "Equity ETF", "Real Estate")]}
    for vn, u in variants.items():
        for n in ["HRP", "Equal weight", "Inverse variance"]:
            for tv in [None, 0.10]:
                r = bt.run(R[u], pf.ALLOCATORS[n], n, target_vol=tv, cash=R[CASH])
                rows.append({"universe": vn, "strategy": n + (" (10% vol)" if tv else ""), **bt.metrics(r)})
    abl = pd.DataFrame(rows)
    tab(abl, "33_universe_ablation")
    out["ablation"] = abl[["universe", "strategy", "CAGR", "Volatility", "Sharpe", "Max drawdown"]].round(3).to_dict(orient="records")

    # Crypto universe: same checks with crypto in
    rows = []
    for vn, u in {"With crypto": MULTI_ASSET_CRYPTO,
                  "Without crypto": [c for c in MULTI_ASSET_CRYPTO if ASSET_CLASS[c] != "Crypto"]}.items():
        for n in ["HRP", "Equal weight", "Inverse variance"]:
            r = bt.run(R[u], pf.ALLOCATORS[n], n, start="2018-01-01")
            rows.append({"universe": vn, "strategy": n, **bt.metrics(r)})
    cab = pd.DataFrame(rows)
    tab(cab, "34_crypto_ablation")
    out["crypto_ablation"] = cab[["universe", "strategy", "CAGR", "Volatility", "Sharpe", "Max drawdown"]].round(3).to_dict(orient="records")
    SUMMARY["sensitivity"] = out


def section_stability(P, R, V):
    log("7. cluster stability")
    out = {}
    univ = MULTI_ASSET_2007
    fig, ax = plt.subplots(figsize=(12, 4))
    colors = {63: "#84b9f3", 252: "#257de0", 504: "#0e3d7e"}
    for lb in [63, 252, 504]:
        for lk in ["single", "average"]:
            r = bt.run(R[univ], pf.hrp_weights, "HRP", lookback=lb, track_clusters=6, linkage_method=lk)
            ds = sorted(r.clusters)
            ari = pd.Series({d2: bt.adjusted_rand(r.clusters[d1], r.clusters[d2]) for d1, d2 in zip(ds[:-1], ds[1:])})
            key = f"{lb}d_{lk}"
            out[key] = {"mean_ARI": round(float(ari.mean()), 3),
                        "GFC_ARI": round(float(ari.loc[GFC_CRISIS[0]:GFC_CRISIS[1]].mean()), 3),
                        "calm_2013_2019_ARI": round(float(ari.loc["2013":"2019"].mean()), 3)}
            if lk == "average":
                ax.plot(ari.index, ari.rolling(6).mean(), color=colors[lb], label=f"{lb}-day lookback")
            if lb == 252 and lk == "average":
                # co-clustering frequency matrix
                labs = pd.DataFrame(r.clusters).T
                cols = [c for c in univ if c in labs]
                co = pd.DataFrame(0.0, index=cols, columns=cols)
                cnt = pd.DataFrame(0.0, index=cols, columns=cols)
                for _, row in labs.iterrows():
                    row = row.dropna()
                    same = (row.values[:, None] == row.values[None, :]).astype(float)
                    co.loc[row.index, row.index] += same
                    cnt.loc[row.index, row.index] += 1
                co = co / cnt
                _, cr = pf.estimate(R[cols].dropna())
                order = pf.quasi_diag_order(pf.tree(cr, "average"), cols)
                co = co.loc[order, order]
                tab(co, "35_coclustering_frequency")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("ARI month-to-month (6-mo avg)")
    ax.set_title("Cluster stability: adjusted Rand index between consecutive monthly clusterings (k=6, average linkage)")
    ax.legend(fontsize=8)
    pl.shade(ax, *GFC_CRISIS)
    pl.shade(ax, *OTHER_STRESS["2020 COVID crash"])
    pl.save(fig, FIG / "36_cluster_stability.png")

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(co.values, cmap=pl.LinearSegmentedColormap.from_list("b", ["#ffffff", "#0e3d7e"]), vmin=0, vmax=1)
    ax.set_xticks(range(len(co)), co.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(co)), co.index, fontsize=7)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_color(pl.class_color(t.get_text()))
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, label="share of months in the same cluster")
    ax.set_title("How often two assets share a cluster (monthly, 2006-2026, k=6)")
    pl.save(fig, FIG / "35_coclustering.png")
    pairs = co.where(np.triu(np.ones(co.shape, dtype=bool), 1)).stack()
    top = pairs.sort_values(ascending=False).head(10).round(3)
    out["most_stable_pairs"] = {f"{a}-{b}": float(v) for (a, b), v in top.items()}
    bottom = pairs[pairs.index.map(lambda i: ASSET_CLASS[i[0]] != ASSET_CLASS[i[1]])].sort_values(ascending=False).head(10).round(3)
    out["most_stable_cross_class_pairs"] = {f"{a}-{b}": float(v) for (a, b), v in bottom.items()}
    SUMMARY["stability"] = out


def _jsonable(o):
    if isinstance(o, dict):
        return {(k if isinstance(k, (str, int, float, bool)) or k is None else str(k)): _jsonable(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_jsonable(v) for v in o]
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download prices")
    args = ap.parse_args()
    if args.refresh:
        data.build(refresh=True)
    P, R, V = data.load()
    section_data(P, R, V)
    section_complements(P, R, V)
    section_gfc(P, R, V)
    all_res = section_backtests(P, R, V)
    section_crypto(P, R, V, all_res)
    section_sensitivity(P, R, V)
    section_stability(P, R, V)
    with open(ROOT / "results" / "summary.json", "w") as f:
        json.dump(_jsonable(SUMMARY), f, indent=1, default=str)
    log("done")


if __name__ == "__main__":
    main()
