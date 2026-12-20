"""Large stock comparison using a bundled historical sample."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from explorer_report import show_report
from hrp import backtest as bt, portfolio as pf

DATA_PATH = Path(__file__).parent / "data" / "stock_closing_prices.csv.gz"
STRATEGIES = {"HRP": "HRP (spread the risk)", "Equal weight": "Equal split",
              "Inverse variance": "Favor steadier stocks"}
COLORS = {"HRP": "#145E63", "Equal weight": "#6938A7", "Inverse variance": "#956000"}
SOURCE = "https://www.kaggle.com/datasets/camnugent/sandp500"
DEFAULT_COMPARISON = ("Full sample", "Quarterly", 10, ())
LOOKBACK = 126


@st.cache_data
def stock_returns():
    prices = pd.read_csv(DATA_PATH, index_col="date", parse_dates=True)
    return prices.pct_change(fill_method=None).iloc[1:]


@st.cache_data(show_spinner="Comparing the stock portfolios…", max_entries=16)
def compare_stocks(tickers, start, end, frequency, cost):
    returns = stock_returns()[list(tickers)]
    allocations = [
        bt.run(returns, pf.ALLOCATORS[name], name, start=start, end=end, lookback=LOOKBACK,
               freq=frequency, cost_bps=cost)
        for name in STRATEGIES
    ]
    return bt.align(allocations) if all(not item.returns.empty for item in allocations) else []


def show_stock_explorer():
    returns = stock_returns()
    with st.container(border=True):
        st.subheader("Choose what to compare")
        mix, period = st.columns(2)
        selection = mix.radio("Stocks to include", ["All 200 stocks", "Choose my own stocks"])
        selected = tuple(returns.columns)
        if selection == "Choose my own stocks":
            selected = tuple(mix.multiselect("Find stocks by ticker symbol", returns.columns.tolist(),
                                             default=["AAPL", "MSFT", "WMT"],
                                             help="A ticker is the short code for a company’s stock. AAPL is Apple."))
        period_choice = period.selectbox("Time period", ["Full sample", "2015", "2016", "2017"])
        period.caption("The stock sample covers February 2013 through February 2018. "
                       "The simulation starts after it has enough past prices.")
        with st.expander("Advanced settings"):
            frequency = st.selectbox("How often to reset the mix", ["Quarterly", "Monthly"])
            cost = st.number_input("Trading cost in basis points", 0, 100, 10,
                                   help="10 basis points equals 0.10% of the amount traded.")
        if st.button("Run comparison", type="primary"):
            if len(selected) < 3:
                st.warning("Choose at least three stocks. Your previous results are shown below.")
            else:
                st.session_state["stock_comparison"] = (period_choice, frequency, cost, selected)

    period_choice, frequency, cost, selected = st.session_state.get("stock_comparison", DEFAULT_COMPARISON)
    selected = selected or tuple(returns.columns)
    start, end = (str(returns.index[0].date()), str(returns.index[-1].date()))
    if period_choice != "Full sample":
        start, end = f"{period_choice}-01-01", f"{period_choice}-12-31"
    results = compare_stocks(selected, start, end, {"Quarterly": "Q", "Monthly": "M"}[frequency], cost)
    if not results or len(results[0].returns) < 2:
        st.warning("This period has too little data. Choose a longer period and run the comparison again.")
        return

    st.caption(f"Showing results for {len(selected)} stocks · {period_choice} · {frequency.lower()} resets")
    results_tab, report_tab, holdings_tab, movement_tab = st.tabs(
        ["Overview", "Results report", "Where the money goes", "Compare two stocks"]
    )
    hrp = results[0]
    metrics = bt.metrics(hrp)
    with results_tab:
        metrics_cols = st.columns(3)
        metrics_cols[0].metric("Ending value of $100", f"${100 * (1 + hrp.returns).prod():,.2f}")
        metrics_cols[1].metric("Annual growth", f"{metrics['CAGR']:.1%}")
        metrics_cols[2].metric("Biggest drop", f"{metrics['Max drawdown']:.1%}")
        st.caption("Figures above are for HRP. The chart compares all three ways of splitting the money.")
        view = st.radio("What to see", ["Growth of $100", "Drops from past highs"], horizontal=True)
        growth = view == "Growth of $100"
        chart = go.Figure()
        for result in results:
            values = 100 * (1 + result.returns).cumprod() if growth else bt.drawdown(result.returns)
            chart.add_scatter(x=values.index, y=values, name=STRATEGIES[result.name],
                              line=dict(color=COLORS[result.name], width=3 if result.name == "HRP" else 2),
                              hovertemplate="$%{y:,.2f}" if growth else "%{y:.1%}")
        chart.update_layout(hovermode="x unified", legend=dict(orientation="h", y=-0.2), height=410,
                            yaxis=dict(tickprefix="$" if growth else "", tickformat=",.0f" if growth else ".0%"))
        st.plotly_chart(chart, width="stretch", config={"displayModeBar": False})
    with report_tab:
        context = (
            f"The test used {len(selected)} stocks and reset the mix {frequency.lower()} with a trading cost of "
            f"{cost / 100:.2f}% of the amount traded. HRP uses the previous 126 trading days to group "
            "stocks that move together and spread risk. The equal split starts each reset with the same "
            "amount in every stock. The third strategy gives steadier stocks more weight. "
            "The dataset reports closing prices, so these are price returns and exclude dividends. "
            "The stocks come from a fixed historical sample, so the comparison can favor companies "
            "that stayed listed and had complete records."
        )
        show_report(results, STRATEGIES, f"{len(selected)} individual stocks", context)
        st.markdown(f"[Source for the 2013–2018 stock prices]({SOURCE})")
    with holdings_tab:
        st.subheader("How much went into each stock?")
        weights = hrp.weights.loc[:hrp.returns.index[-1]]
        when = st.selectbox("Allocation date", list(reversed(weights.index)),
                            format_func=lambda date: date.strftime("%b %d, %Y"))
        ranked = weights.loc[when].sort_values(ascending=False).rename("Share of money")
        ranked.index.name = "Stock ticker"
        shown = ranked.head(15).sort_values()
        chart = go.Figure(go.Bar(y=shown.index, x=shown, orientation="h", marker_color=COLORS["HRP"],
                                 hovertemplate="%{y}: %{x:.2%}<extra></extra>"))
        chart.update_layout(xaxis_tickformat=".0%", height=440)
        st.caption(f"Showing the {len(shown)} biggest holdings on this date. The table includes every stock.")
        st.plotly_chart(chart, width="stretch", config={"displayModeBar": False})
        with st.expander("See all stock allocations"):
            st.dataframe(ranked.to_frame().style.format("{:.2%}"), width="stretch")
            st.download_button("Download stock allocations", ranked.to_csv(), "stock-allocations.csv", "text/csv")
    with movement_tab:
        st.subheader("Did two stocks tend to move together?")
        first, second = st.columns(2)
        left = first.selectbox("First stock", selected)
        others = [ticker for ticker in selected if ticker != left]
        right = second.selectbox("Second stock", others)
        pair = returns.loc[hrp.returns.index, [left, right]]
        relationship = pair[left].corr(pair[right])
        if pd.notna(relationship):
            st.metric("How closely they moved together", f"{relationship:+.2f}")
        st.caption("Near +1 means they often moved in the same direction. Near −1 means they often moved in "
                   "opposite directions. Near 0 means there was little consistent relationship.")
        growth = (100 * (1 + pair).cumprod()).rename_axis("Date")
        st.line_chart(growth, y_label="Value of $100")
        with st.expander("See how HRP grouped all selected stocks"):
            st.caption(f"Groups use daily price changes from the {LOOKBACK} trading days "
                       f"ending {when:%b %d, %Y}. Stocks in a group tended to move more similarly.")
            window = returns.loc[:when, list(selected)].tail(LOOKBACK)
            _, correlation = pf.estimate(window)
            groups = pf.cluster_labels(correlation, min(8, len(selected) - 1))
            members = groups.rename("Group").rename_axis("Stock ticker").reset_index()
            members = members.sort_values(["Group", "Stock ticker"], ignore_index=True)
            st.dataframe(members, width="stretch", hide_index=True)
            st.download_button("Download stock groups", members.to_csv(index=False),
                               "stock-groups.csv", "text/csv")
