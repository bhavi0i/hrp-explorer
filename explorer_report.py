"""Plain-language summaries for both dashboard views."""

import streamlit as st

from hrp import backtest as bt


def show_report(results, names, title, context):
    """Show the comparison and offer the same figures as a readable report."""
    table = bt.metrics_table(results)
    hrp = table.loc["HRP"]
    equal = table.loc["Equal weight"]
    first, last = results[0].returns.index[[0, -1]]
    period = f"{first:%b %d, %Y} to {last:%b %d, %Y}"
    gap = 100 * (hrp["CAGR"] - equal["CAGR"])
    drop_gap = 100 * (hrp["Max drawdown"] - equal["Max drawdown"])
    growth = (f"HRP's annual growth was {abs(gap):.1f} percentage points "
              f"{'higher' if gap > 0 else 'lower'} than the equal split."
              if round(gap, 1) else "Both mixes had about the same annual growth.")
    drops = (f"HRP’s biggest drop was {abs(drop_gap):.1f} percentage points "
             f"{'smaller' if drop_gap > 0 else 'larger'}."
             if round(drop_gap, 1) else "Both mixes had about the same biggest drop.")
    takeaway = f"{growth} {drops}"
    labels = {"CAGR": "Annual growth", "Max drawdown": "Biggest drop", "Volatility": "Yearly swings"}
    comparison = table[list(labels)].rename(columns=labels, index=names)
    comparison.index.name = "Strategy"
    wealth = {names[result.name]: 100 * (1 + result.returns).prod() for result in results}
    comparison.insert(0, "Ending value of $100", comparison.index.map(wealth))
    formats = {name: "{:.1%}" for name in labels.values()}
    formats["Ending value of $100"] = "${:,.2f}"

    st.subheader("Results report")
    st.caption(f"{title} · {period}")
    st.write(takeaway)
    st.dataframe(comparison.style.format(formats), width="stretch")
    definitions = (
        "Annual growth is the steady yearly rate that would give the same ending value. "
        "Biggest drop measures the largest fall from a previous high. "
        "Yearly swings estimate how much returns varied. Smaller swings mean a smoother ride."
    )
    st.caption(definitions)
    with st.expander("How to read these results"):
        st.write(context)
        st.write("These results are a historical simulation. The same choices could perform differently in the future.")
    rows = ["| Strategy | " + " | ".join(comparison.columns) + " |",
            "| --- | " + " | ".join(["---:"] * len(comparison.columns)) + " |"]
    for name, values in comparison.iterrows():
        rows.append("| " + " | ".join([name, *(formats[c].format(values[c]) for c in comparison)]) + " |")
    report = "\n\n".join([f"# HRP Explorer results\n\n{title}\n\n{period}", takeaway,
                            "\n".join(rows), definitions, context,
                            "Historical simulation. Future results may differ."])
    st.download_button("Download results report", report, "HRP-results.md", "text/markdown")
