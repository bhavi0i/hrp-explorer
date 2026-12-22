"""Interactive portfolio dashboard. Run with streamlit run app.py."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import streamlit as st

from explorer_report import show_report
from stock_explorer import show_stock_explorer
from hrp import analysis as an
from hrp import backtest as bt
from hrp import data
from hrp import portfolio as pf
from hrp.universe import (ASSET_CLASS, ASSETS, CASH, CLASS_COLORS, GFC_EVENTS,
                          OTHER_STRESS, STRATEGY_COLORS, UNIVERSES)

st.set_page_config(page_title="HRP Explorer", layout="wide")
DIVERGING = [[0, "#ec4647"], [0.5, "#efefef"], [1, "#257de0"]]


@st.cache_data(show_spinner="Loading prices ...")
def load(refresh: bool = False):
    return data.load(refresh)


@st.cache_data(show_spinner="Comparing strategies using historical data…")
def backtests(tickers: tuple, start, end, lookback, freq, cost, linkage, cov_method, target_vol,
              band=0.0):
    _, R, _ = load()
    sub = R[list(tickers)]
    out = []
    for name, f in pf.ALLOCATORS.items():
        out.append(bt.run(sub, f, name, lookback=lookback, freq=freq, cost_bps=cost,
                          start=str(start), end=str(end), linkage_method=linkage,
                          cov_method=cov_method, target_vol=target_vol, cash=R[CASH],
                          track_clusters=0, penalty="l1" if band else None,
                          penalty_strength=band))
    out.append(bt.static_mix(R, {"SPY": 0.6, "IEF": 0.4}, "60/40", start=str(start), end=str(end)))
    out.append(bt.static_mix(R, {"SPY": 1.0}, "SPY", start=str(start), end=str(end)))
    if any(r.returns.empty for r in out):
        return []
    return bt.align(out)


STRATEGY_NAMES = {
    "HRP": "HRP (risk-based mix)",
    "Equal weight": "Equal split",
    "Inverse variance": "Favor steadier assets",
    "Min variance": "Minimum volatility",
    "60/40": "60% stocks / 40% bonds",
    "SPY": "U.S. stock market (SPY)",
}
PRESET_NAMES = {
    "Pilot (4 stocks)": "Four-stock example",
    "Equities only": "Stocks only",
    "Multi-asset (2007+)": "Diversified mix",
    "Multi-asset + crypto (2017+)": "Diversified mix with crypto",
    "Custom": "Choose my own investments",
}
labels = {a.name: f"{a.description} ({a.name})" for a in ASSETS if a.name != CASH}

st.title("HRP Explorer")
st.write("See what happened when the same money was split across investments in different ways.")
with st.expander("What is HRP?"):
    st.write("HRP stands for Hierarchical Risk Parity. It groups investments that tend to move together, "
             "then uses those groups to spread risk. An equal split puts the same amount into each investment.")
mode = st.radio("What would you like to explore?", ["200 individual stocks", "Stocks, bonds, gold and more"],
                horizontal=True)
if mode == "200 individual stocks":
    show_stock_explorer()
    st.stop()

_, R, V = load()
with st.container(border=True):
    st.subheader("Choose what to compare")
    mix, period = st.columns(2)
    preset = mix.selectbox("Investment mix", list(PRESET_NAMES), index=2, format_func=PRESET_NAMES.get)
    tickers = UNIVERSES.get(preset, UNIVERSES["Multi-asset (2007+)"])
    if preset == "Custom":
        tickers = mix.multiselect("Investments", list(labels), default=tickers, format_func=labels.get)
    else:
        mix.caption(f"{len(tickers)} investments in this mix")
    first_full = max((R[t].first_valid_index() for t in tickers), default=R.index[0])
    first_day = R.index[0].date()
    latest = R.index[-1].date()
    suggested = min(latest, max(pd.Timestamp("2007-01-01"), first_full + pd.Timedelta(days=380)).date())
    periods = ["Full history for this mix", "Last 5 years", "2022 market downturn", "Choose dates"]
    if suggested <= pd.Timestamp("2008-01-01").date():
        periods.insert(3, "2008 financial crisis")
    chosen_period = period.selectbox("Time period", periods)
    d0, d1 = suggested, latest
    if chosen_period == "Last 5 years":
        d0 = max(suggested, (R.index[-1] - pd.DateOffset(years=5)).date())
    elif chosen_period in {"2022 market downturn", "2008 financial crisis"}:
        year = chosen_period[:4]
        d0 = pd.Timestamp(f"{year}-01-01").date()
        d1 = min(latest, pd.Timestamp(f"{year}-12-31").date())
    elif chosen_period == "Choose dates":
        d0 = period.date_input("Start date", suggested, min_value=first_day, max_value=latest)
        d1 = period.date_input("End date", latest, min_value=first_day, max_value=latest)

    with st.expander("Advanced settings"):
        a, b, c = st.columns(3)
        lookback = a.select_slider("Days of past data used", [63, 126, 252, 504], value=252)
        freq = a.selectbox("How often to reset the mix", ["W", "M", "Q"], index=1,
                           format_func={"W": "Weekly", "M": "Monthly", "Q": "Quarterly"}.get)
        linkage = b.selectbox("Grouping method", ["single", "average", "complete", "ward"],
                              help="Controls how HRP joins groups of similar investments.")
        cov_method = b.selectbox("Covariance estimate", ["sample", "ledoit_wolf", "winsorized"],
                                 help="Controls how the model estimates how investments move together.")
        cost = c.number_input("Trading cost (basis points)", 0, 100, 10,
                              help="10 basis points equals 0.10% of the amount traded.")
        tv = c.checkbox("Aim for 10% annual volatility",
                        help="Adjusts exposure for the four model strategies. Borrowing can increase exposure.")
        band = c.select_slider(
            "No-trade band (turnover penalty)", [0.0, 0.01, 0.02, 0.04, 0.08], value=0.0,
            format_func=lambda x: "Off" if x == 0 else f"{x:.0%}",
            help="Penalizes trading in proportion to its size, like a trading cost. Small drifts from the "
                 "target mix are left alone, and larger ones are traded back only to the band's edge. "
                 "4% is the setting that brings HRP's trading down to inverse variance's level.")

if len(tickers) < 3:
    st.warning("Choose at least three investments to compare strategies.")
    st.stop()
if d0 >= d1:
    st.warning("Choose an end date after the start date.")
    st.stop()

results = backtests(tuple(tickers), d0, d1, lookback, freq, cost, linkage, cov_method, 0.10 if tv else None,
                    band)
if not results or len(results[0].returns) < 2:
    st.warning("There is too little shared data for these settings. Try later dates, a longer period, "
               "or investments with more history.")
    st.stop()

hrp_res = next(r for r in results if r.name == "HRP")
m = bt.metrics_table(results)
h = m.loc["HRP"]
equal = m.loc["Equal weight"]
st.subheader("How HRP performed")
dates = hrp_res.returns.index
st.caption(f"Compared with an equal split · {dates[0]:%b %d, %Y} to {dates[-1]:%b %d, %Y}")
cols = st.columns(3)
for col, field, label, help_text, color in zip(
    cols,
    ["CAGR", "Max drawdown", "Volatility"],
    ["Annual growth", "Biggest drop", "Yearly swings"],
    ["The annual growth rate that would produce the same final value.",
     "The largest fall from a previous high during this period.",
     "How much daily returns fluctuated, expressed on an annual scale."],
    ["normal", "normal", "inverse"],
):
    col.metric(label, f"{h[field]:.1%}", f"{100 * (h[field] - equal[field]):+.1f} pp",
               help=help_text, delta_color=color)

tab_perf, tab_report, tab_w, tab_struct, tab_comp, tab_gfc = st.tabs(
    ["Overview", "Results report", "Where the money goes", "What moves together", "Diversifiers", "2008 financial crisis"])

# ----------------------------------------------------------------------------- performance
with tab_perf:
    st.subheader("Compare growth and drops")
    selected = st.multiselect("Strategies shown", list(STRATEGY_NAMES),
                              default=["HRP", "Equal weight", "SPY"], format_func=STRATEGY_NAMES.get)
    view = st.radio("Chart view", ["Investment growth", "Drops from past highs"], horizontal=True)
    if not selected:
        st.info("Choose at least one strategy to see the chart.")
    fig = go.Figure()
    fig2 = go.Figure()
    for r in results:
        if r.name not in selected:
            continue
        w = 100 * (1 + r.returns).cumprod()
        fig.add_trace(go.Scatter(x=w.index, y=w, name=STRATEGY_NAMES[r.name], line=dict(color=STRATEGY_COLORS.get(r.name),
                                 width=3 if r.name == "HRP" else 1.5)))
        dd = bt.drawdown(r.returns)
        fig2.add_trace(go.Scatter(x=dd.index, y=dd, name=STRATEGY_NAMES[r.name], line=dict(color=STRATEGY_COLORS.get(r.name), width=1)))
    for k_, (a_, b_) in {"2008 GFC": ("2007-10-09", "2009-03-09"), **OTHER_STRESS}.items():
        for f in (fig, fig2):
            f.add_vrect(x0=a_, x1=b_, fillcolor="grey", opacity=0.12, line_width=0)
    fig.update_layout(title="What a starting $100 became", yaxis_tickprefix="$",
                      hovermode="x unified", height=430)
    fig.update_traces(hovertemplate="$%{y:,.2f}")
    fig2.update_layout(title="How far each strategy fell from its previous high",
                       yaxis_tickformat=".0%", hovermode="x unified", height=430)
    fig2.update_traces(hovertemplate="%{y:.1%}")
    if selected:
        chart = fig if view == "Investment growth" else fig2
        chart.update_layout(legend=dict(orientation="h", y=-0.18))
        st.plotly_chart(chart, width="stretch", config={"displayModeBar": False})
    st.caption("Shading marks major market stress periods. pp means percentage points.")
    with st.expander("See the full comparison table"):
        fmt = {c: "{:.1%}" for c in ["CAGR", "Volatility", "Max drawdown", "CVaR 95% (daily)",
                                     "Worst day", "Avg max weight"]}
        fmt.update({c: "{:.2f}" for c in ["Sharpe", "Sortino", "Calmar", "Turnover / yr", "Effective N"]})
        st.dataframe(m.rename(index=STRATEGY_NAMES).style.format(fmt, na_rep="—"), width="stretch")

with tab_report:
    report_context = (
        f"This test used {len(tickers)} investments. HRP used the previous {lookback} trading days "
        f"to group investments and spread risk. The model strategies reset "
        f"{dict(W='weekly', M='monthly', Q='quarterly')[freq]} with a trading cost of {cost / 100:.2f}% "
        "of the amount traded. The stock market and 60/40 benchmarks use the original cost-free settings. "
        + ("The model strategies aim for 10% annual swings by adjusting how much they invest. "
           if tv else "The model strategies used their standard exposure. ")
        + (f"Trades were limited by a {band:.0%} no-trade band (an L1 turnover penalty). " if band else "")
        + "Some investments may enter the simulation later once enough prices are available."
    )
    show_report(results, STRATEGY_NAMES, PRESET_NAMES[preset], report_context)

# ----------------------------------------------------------------------------- structure
with tab_struct:
    st.subheader("Which investments move together?")
    st.caption("A value near +1 means they often move in the same direction. Near −1 means they tend to move in opposite directions.")
    reb_dates = list(hrp_res.weights.index)
    when = st.selectbox("Date to inspect", reb_dates, index=len(reb_dates) - 1,
                        format_func=lambda d: d.strftime("%b %d, %Y"))
    loc = R.index.get_loc(when)
    wnd = R[tickers].iloc[loc - lookback + 1: loc + 1].dropna(axis=1)
    wnd = wnd.loc[:, wnd.std() > 0]
    _, corr = pf.estimate(wnd, cov_method)
    link = pf.tree(corr, linkage)
    order = pf.quasi_diag_order(link, list(corr.index))
    a, b = st.columns(2)
    with a:
        fig = px.imshow(corr.loc[order, order], color_continuous_scale=DIVERGING, zmin=-1, zmax=1,
                        title="How similarly investments moved")
        fig.update_traces(hovertemplate="%{y} vs %{x}<br>Correlation: %{z:.2f}<extra></extra>")
        fig.update_layout(height=620)
        fig.update_xaxes(dtick=1, tickfont_size=9)
        fig.update_yaxes(dtick=1, tickfont_size=9)
        st.plotly_chart(fig, width="stretch")
    with b:
        dist = pf.correlation_distance(corr).values
        fig = ff.create_dendrogram(dist, labels=list(corr.index), orientation="left",
                                   linkagefun=lambda _: link, colorscale=["#2370cd"] * 8)
        fig.update_layout(title="How HRP groups investments", height=620, showlegend=False)
        st.plotly_chart(fig, width="stretch")
    max_groups = min(10, len(corr))
    k = st.slider("Number of groups", 2, max_groups, min(5, max_groups)) if max_groups > 2 else 2
    lab = pf.cluster_labels(corr, k, linkage)
    st.dataframe(pd.DataFrame({"cluster": lab, "class": [ASSET_CLASS[c] for c in lab.index]})
                 .sort_values("cluster"), width="stretch")

# ----------------------------------------------------------------------------- weights
with tab_w:
    st.subheader("How each strategy splits the money")
    strat = st.selectbox("Strategy to inspect", ["HRP", "Inverse variance", "Min variance", "Equal weight"],
                         format_func=STRATEGY_NAMES.get)
    res = next(r for r in results if r.name == strat)
    W = res.weights
    by_class = W.T.groupby(lambda c: ASSET_CLASS[c]).sum().T
    fig = go.Figure()
    for c in [x for x in CLASS_COLORS if x in by_class]:
        fig.add_trace(go.Scatter(x=by_class.index, y=by_class[c], stackgroup="one", name=c,
                                 line=dict(width=0.5, color=CLASS_COLORS[c]),
                                 hovertemplate=c + ": %{y:.1%}<extra></extra>"))
    fig.update_layout(title="Share invested in each type of asset over time", yaxis_tickformat=".0%",
                      hovermode="x unified", height=380)
    st.plotly_chart(fig, width="stretch")
    last = st.selectbox("Allocation date", list(W.index), index=len(W) - 1,
                        format_func=lambda d: d.strftime("%b %d, %Y"))
    st.caption("Money invested is the share of the portfolio held in each asset. Risk contribution estimates its share of the portfolio’s overall swings.")
    wl = W.loc[last][lambda s: s > 1e-6].sort_values()
    cov_l, _ = pf.estimate(R[wl.index].iloc[R.index.get_loc(last) - lookback + 1: R.index.get_loc(last) + 1].dropna(axis=1))
    rc = pf.risk_contributions(wl.reindex(cov_l.index).fillna(0), cov_l).reindex(wl.index)
    df = pd.DataFrame({"weight": wl, "risk contribution": rc, "class": [ASSET_CLASS[c] for c in wl.index]})
    fig = go.Figure()
    fig.add_bar(y=df.index, x=df["weight"], orientation="h", name="Money invested",
                marker_color=[CLASS_COLORS[c] for c in df["class"]],
                hovertemplate="%{y}: %{x:.2%} of capital<extra></extra>")
    fig.add_bar(y=df.index, x=df["risk contribution"], orientation="h", name="risk contribution",
                marker_color="#bbbbbb", hovertemplate="%{y}: %{x:.2%} of risk<extra></extra>")
    fig.update_layout(barmode="group", title="Money invested and share of portfolio risk",
                      xaxis_tickformat=".0%", height=max(400, 22 * len(df)))
    st.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------------------- complements
with tab_comp:
    st.subheader("What moved differently when stocks fell?")
    st.caption("This chart uses the worst 5% of days for SPY, a fund that tracks the S&P 500. "
               "A negative score means the investment tended to move opposite to SPY on those days. "
               "This view uses all available history for the selected investments.")
    td = an.tail_dependence(R[[t for t in tickers if t != "SPY"] + ["SPY"]], "SPY")
    fig = px.bar(td.reset_index(names="asset").sort_values("beta_tail"), x="beta_tail", y="asset", color="class",
                 color_discrete_map=CLASS_COLORS, orientation="h", hover_data=["corr_all", "corr_tail", "role"],
                 title="Sensitivity on the U.S. stock market’s worst days",
                 labels={"beta_tail": "Sensitivity to SPY", "asset": "Investment", "class": "Asset type"})
    fig.update_layout(height=max(400, 20 * len(td)))
    st.plotly_chart(fig, width="stretch")
    a, b = st.columns(2)
    x = a.selectbox("First investment", list(labels), index=list(labels).index("SPY"), format_func=labels.get)
    y = b.selectbox("Second investment", list(labels), index=list(labels).index("TLT"), format_func=labels.get)
    win = st.select_slider("Rolling window (days)", [21, 63, 126, 252], value=126)
    rc = an.rolling_corr(R, x, y, win)
    fig = go.Figure(go.Scatter(x=rc.index, y=rc, line=dict(color="#257de0")))
    fig.add_hline(y=0, line_color="grey")
    fig.update_layout(title=f"Rolling {win}-day correlation: {x} vs {y}", yaxis_range=[-1, 1], height=350)
    st.plotly_chart(fig, width="stretch")
    st.markdown(f"**Best complements for {x}** (low and stable rolling correlation)")
    st.dataframe(an.best_complements(R.drop(columns=[CASH]), x, 8).style.format(
        {"mean_rolling_corr": "{:.2f}", "sd_rolling_corr": "{:.2f}", "share_negative": "{:.0%}", "score": "{:.2f}"}),
        width="stretch")

# ----------------------------------------------------------------------------- GFC
with tab_gfc:
    st.subheader("Unusual trading days in the financial crisis")
    st.caption("The chart covers 2007–2009. You can measure unusual moves against recent market swings "
               "or against the full history.")
    kind = st.radio("Compare each day with", ["Recent market swings", "Full-history swings"], horizontal=True)
    thr = st.slider("How unusual a move must be", 2.0, 6.0, 3.0, 0.5,
                    help="Measured in standard deviations. A higher number flags fewer days.")
    noncrypto = [c for c in R.columns if ASSET_CLASS[c] != "Crypto"]
    z = an.ewma_z(R[noncrypto]) if kind == "Recent market swings" else an.static_z(R[noncrypto])
    od = an.outlier_days(R[noncrypto], z, V, "2007-01-01", "2009-12-31", thresh=thr, top=40)
    st.dataframe(od.style.format({"share_flagged": "{:.0%}", "SPY": "{:.1%}", "XLF": "{:.1%}", "TLT": "{:.1%}",
                                  "GLD": "{:.1%}", "JPY": "{:.1%}", "VIX": "{:.1f}"}), width="stretch")
    cnt = (z.abs() > thr).sum(axis=1).loc["2007":"2009"]
    fig = go.Figure(go.Bar(x=cnt.index, y=cnt, marker_color="#257de0",
                           hovertemplate="%{x|%Y-%m-%d}: %{y} assets<extra></extra>"))
    for d, lab in GFC_EVENTS.items():
        if "2007" <= d <= "2009-12":
            fig.add_vline(x=d, line_dash="dot", line_color="grey", opacity=0.5)
    fig.update_layout(title="Investments with unusually large moves each day", height=350)
    st.plotly_chart(fig, width="stretch")
    with st.expander("See the crisis timeline (dotted lines)"):
        st.dataframe(pd.Series(GFC_EVENTS, name="Event"), width="stretch")
