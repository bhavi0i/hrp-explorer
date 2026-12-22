# HRP Explorer

**Hierarchical Risk Parity across stocks, bonds, commodities, currencies and crypto.**

**Live dashboard:** https://hrp-explorer.streamlit.app

Hierarchical Risk Parity (HRP) builds a portfolio by grouping assets that move together into a tree and spreading
risk across the groups, instead of inverting a covariance matrix. This project tests whether it beats simple
allocations once a portfolio holds more than stocks: 43 assets in seven classes from 2005 to 2026, plus a
200-stock S&P 500 sample from 2013 to 2018, in walk-forward backtests with trading costs.

**Main findings**

* Among stocks, HRP cut the maximum drawdown from −60% (equal weight) to −43%, but its higher Sharpe ratio
  (0.73 vs 0.63) is not statistically significant (block bootstrap, p = 0.21).
* Across asset classes, HRP becomes a low-volatility bond-and-currency portfolio that trails equal weight and
  60/40, and roughly ties inverse variance while trading about four times as much.
* Most of 2008's “outliers” look like ordinary days once returns are scaled by recent volatility.
* Only Treasuries, the yen and the dollar reliably rose when stocks crashed, and the Treasury hedge failed in 2022.
* **v2, turnover penalty:** an L1 no-trade band cuts HRP's turnover by 85% with the same drawdown and makes
  results almost insensitive to costs up to 50 bp. HRP's drawdown edge over equal weight survives costs, but
  at equal (10%) volatility it disappears: it comes from holding less risk.
  See [`docs/HRP_Explorer_v2_Turnover_Penalty.pdf`](docs/HRP_Explorer_v2_Turnover_Penalty.pdf).

## What's here

| Path | Contents |
|---|---|
| [`docs/`](docs) | The research paper, a one-page overview, a one-page brief, and the slides (PDF) |
| [`app.py`](app.py) | Interactive Streamlit dashboard (multi-asset view and 200-stock view) |
| [`hrp/`](hrp) | The HRP implementation, backtester, data pipeline and analysis code |
| [`scripts/run_all.py`](scripts/run_all.py) | Reproduces every table and figure in `results/` |
| [`REPORT.md`](REPORT.md) | Full write-up of every analysis, with all numbers |
| [`paper/`](paper) | Significance tests and the scripts that build the documents in `docs/` |
| [`presentation/`](presentation) | Script that builds the slide deck |
| [`tests/`](tests) | Unit tests, including a check that the backtest never uses future data |
| [`data/`](data) | Cached daily prices (Yahoo Finance) and the 200-stock sample (Kaggle) |

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py                 # the dashboard
```

To reproduce the analysis and documents:

```bash
pip install -r requirements-dev.txt
python scripts/run_all.py            # all tables and figures, about 12 minutes
python scripts/turnover_study.py     # turnover penalty and trading costs, about 8 minutes
python paper/significance.py         # bootstrap tests of Sharpe differences
python -m pytest tests -q            # unit tests
python paper/build_paper.py          # research paper (needs LibreOffice for the PDF)
python paper/build_overview.py       # one-page overview
python paper/build_brief.py          # one-page brief
python paper/build_brief_v2.py       # v2 brief: turnover penalty
python presentation/build_slides.py  # slide deck
```

## Data

Daily adjusted closes from Yahoo Finance via [`yfinance`](https://github.com/ranaroussi/yfinance), and the
[Kaggle S&P 500 stock data](https://www.kaggle.com/datasets/camnugent/sandp500) set. Both are cached in `data/`, so
everything runs offline. Results are historical simulations, not investment advice.

Built by Bhavisha Alwani.
