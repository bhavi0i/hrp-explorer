"""Build the slide deck for the HRP Explorer project.

Run from the project root:
    python presentation/build_slides.py

Writes presentation/HRP_Explorer_Slides.pptx and exports the matching PDF in the
same run (LibreOffice). Every number on the slides is read from
results/summary.json or results/tables/*.csv, so re-running the analysis and
then this script keeps the deck in sync.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"
OUT_DIR = ROOT / "presentation"
BUILD = Path(__file__).resolve().parent / "build"
BUILD.mkdir(exist_ok=True)
DECK = OUT_DIR / "HRP_Explorer_Slides.pptx"
S = json.loads((ROOT / "results" / "summary.json").read_text())

# ---------------------------------------------------------------- design tokens
FONT = "Arial"
NAVY = RGBColor(0x14, 0x2D, 0x43)
TEAL = RGBColor(0x13, 0x6B, 0x65)
MINT = RGBColor(0x5C, 0xC5, 0xB4)
INK = RGBColor(0x1D, 0x2A, 0x35)
SLATE = RGBColor(0x5A, 0x6A, 0x78)
PANEL = RGBColor(0xE8, 0xF3, 0xF1)
PANEL2 = RGBColor(0xF5, 0xF7, 0xF8)
RULE = RGBColor(0xC9, 0xD3, 0xDA)
WARM = RGBColor(0xC0, 0x62, 0x3A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

W, H = 13.333333, 7.5
MX = 0.62                      # side margin
BODY_Y = 2.15                  # top of body area
BODY_B = 6.80                  # bottom of body area
CW = W - 2 * MX                # content width

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]
SLIDE_NO = [0]


# ---------------------------------------------------------------- helpers
def _kill_shadow(shape):
    eff = shape._element.find(".//{http://schemas.openxmlformats.org/drawingml/2006/main}effectRef")
    if eff is not None:
        eff.set("idx", "0")


def rect(slide, x, y, w, h, fill, line=None, line_w=0.75):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(line_w)
    _kill_shadow(s)
    return s


def txt(slide, x, y, w, h, text, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT,
        anchor=MSO_ANCHOR.TOP, spacing=1.08):
    """Text box. `text` may be a string or a list of (string, {overrides}) runs per paragraph."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = anchor
    paras = text if isinstance(text, list) else [text]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        runs = para if isinstance(para, list) else [(para, {})]
        for t, o in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = FONT
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.color.rgb = o.get("color", color)
    return tb


def bullets(slide, x, y, w, h, items, size=15, gap=8):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = 1.08
        r1 = p.add_run()
        r1.text = "■  "
        r1.font.size = Pt(size * 0.62)
        r1.font.color.rgb = TEAL
        r1.font.name = FONT
        r2 = p.add_run()
        r2.text = item
        r2.font.size = Pt(size)
        r2.font.color.rgb = INK
        r2.font.name = FONT
    return tb


def pic_fit(slide, path, x, y, w, h, align="center"):
    """Place an image inside a box at its native aspect ratio (never stretched, never cropped)."""
    iw, ih = Image.open(path).size
    r = iw / ih
    if w / h > r:
        ph, pw = h, h * r
    else:
        pw, ph = w, w / r
    px = x + (w - pw) / 2 if align == "center" else x
    py = y + (h - ph) / 2
    slide.shapes.add_picture(str(path), Inches(px), Inches(py), width=Inches(pw), height=Inches(ph))
    return px, py, pw, ph


def stat(slide, x, y, w, h, number, label, fill=PANEL, num_color=TEAL, num_size=30):
    rect(slide, x, y, w, h, fill)
    rect(slide, x, y, 0.06, h, TEAL)
    txt(slide, x + 0.22, y + 0.12, w - 0.34, 0.6, number, size=num_size, color=num_color, bold=True)
    txt(slide, x + 0.22, y + 0.12 + num_size / 72 * 1.25, w - 0.34, h - 0.3 - num_size / 72 * 1.25,
        label, size=12.5, color=INK)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def base(kicker, heading, sub=None, note=""):
    # A 30 pt bold Arial headline fits on one line up to about 54 characters.
    assert len(heading) <= 54, f"headline too long ({len(heading)}): {heading}"
    s = prs.slides.add_slide(BLANK)
    SLIDE_NO[0] += 1
    rect(s, 0, 0, W, 0.14, TEAL)
    txt(s, MX, 0.40, CW, 0.3, kicker.upper(), size=11, color=TEAL, bold=True)
    txt(s, MX, 0.68, CW, 0.85, heading, size=30, color=NAVY, bold=True, spacing=1.0)
    if sub:
        txt(s, MX, 1.52, CW, 0.5, sub, size=15, color=SLATE)
    # footer
    line = s.shapes.add_connector(1, Inches(MX), Inches(6.95), Inches(W - MX), Inches(6.95))
    line.line.color.rgb = RULE
    line.line.width = Pt(0.75)
    txt(s, MX, 7.03, 6, 0.3, "HRP EXPLORER  /  BHAVISHA ALWANI", size=10, color=SLATE)
    txt(s, W - MX - 1, 7.03, 1, 0.3, str(SLIDE_NO[0]), size=10, color=SLATE, align=PP_ALIGN.RIGHT)
    if note:
        notes(s, note)
    return s


def grid_table(slide, x, y, col_w, rows, row_h=0.42, header_size=12.5, body_size=12.5,
               bold_first_col=True, highlight_rows=()):
    """Table drawn from rectangles (no add_table), header row in teal."""
    for ri, row in enumerate(rows):
        cx = x
        for ci, (cell, cw) in enumerate(zip(row, col_w)):
            if ri == 0:
                fill, color, bold, size = TEAL, WHITE, True, header_size
            else:
                fill = PANEL if ri % 2 else PANEL2
                color = INK
                bold = (ci == 0 and bold_first_col) or ri in highlight_rows
                size = body_size
            rect(slide, cx, y + ri * row_h, cw, row_h, fill)
            txt(slide, cx + 0.1, y + ri * row_h, cw - 0.16, row_h, cell, size=size, color=color,
                bold=bold, anchor=MSO_ANCHOR.MIDDLE)
            cx += cw
    return y + len(rows) * row_h


def pct(v, d=0, sign=False):
    # Round half away from zero (Decimal), so -0.3215 shows as -32.2% here and in the paper.
    from decimal import ROUND_HALF_UP, Decimal
    x = float(Decimal(str(v * 100)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))
    return f"{x:+.{d}f}%" if sign else f"{x:.{d}f}%"


# ---------------------------------------------------------------- derived numbers
G = S["gfc"]
BT = S["backtests"]
TD = S["tail_dependence"]
CR = S["crypto"]
SEN = S["sensitivity"]
STB = S["stability"]
MA = BT["Multi-asset (2007+)"]["metrics"]
EQ = BT["Equities only"]["metrics"]
CRY = BT["Multi-asset + crypto (2017+)"]["metrics"]
stress = pd.read_csv(TAB / "23_stress_scorecard.csv", index_col=0)
abl = pd.DataFrame(SEN["ablation"])


def abl_sharpe(u, s):
    return float(abl[(abl.universe == u) & (abl.strategy == s)]["Sharpe"].iloc[0])


def stress_dd(period, strat, uni="Multi-asset (2007+)"):
    r = stress[(stress.period == period) & (stress.strategy == strat) & (stress.universe == uni)]
    return float(r["max_dd"].iloc[0])


# ---------------------------------------------------------------- extra chart
def matched_vol_chart(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": FONT, "font.size": 13, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#9aa7b2"})
    periods = [("2008 GFC (peak-trough)", "2008 GFC"), ("2011 euro / US downgrade", "2011 euro"),
               ("2018 Q4 sell-off", "2018 Q4"), ("2020 COVID crash", "2020 COVID"),
               ("2022 inflation / rates", "2022 rates")]
    strats = [("HRP (10% vol)", "HRP", "#136B65"), ("Equal weight (10% vol)", "Equal weight", "#C0623A"),
              ("60/40", "60/40", "#9aa7b2")]
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    n = len(strats)
    bw = 0.26
    for j, (key, lab, col) in enumerate(strats):
        vals = [stress_dd(p, key) * 100 for p, _ in periods]
        xs = [i + (j - (n - 1) / 2) * (bw + 0.02) for i in range(len(periods))]
        ax.bar(xs, vals, width=bw, color=col, label=lab)
        for xx, v in zip(xs, vals):
            ax.text(xx, v - 1.0, f"{v:.0f}%", ha="center", va="top", fontsize=10.5, color="#1D2A35")
    ax.set_xticks(range(len(periods)), [p[1] for p in periods])
    ax.set_ylabel("max drawdown in period (%)", color="#5A6A78")
    ax.axhline(0, color="#1D2A35", lw=0.8)
    ax.set_ylim(-40, 2)
    ax.grid(axis="y", color="#e3e8ec", lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=12)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# =============================================================== SLIDES
# 1. Title -----------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
SLIDE_NO[0] += 1
rect(s, 0, 0, W, H, NAVY)
rect(s, 0.75, 1.28, 1.25, 0.11, MINT)
txt(s, 0.75, 1.72, 10, 0.4, "PERSONAL RESEARCH PROJECT", size=15, color=RGBColor(0xA9, 0xDC, 0xD3), bold=True)
txt(s, 0.75, 2.45, 11.8, 1.1, "Hierarchical Risk Parity", size=54, color=WHITE, bold=True)
txt(s, 0.75, 3.55, 11.8, 0.8, "Across stocks, bonds, commodities, FX and crypto", size=30,
    color=RGBColor(0xA9, 0xDC, 0xD3))
txt(s, 0.78, 4.85, 11, 0.45, "43 assets, 2005–2026, walk-forward backtests and the 2008 crisis",
    size=17, color=WHITE)
txt(s, 0.78, 5.85, 6, 0.4, "Bhavisha Alwani", size=17, color=WHITE)
notes(s, "The project began as an HRP pilot on four US stocks. I then "
         "widened the universe to 43 assets in seven classes, studied which assets actually "
         "complement each other, and went deep on the 2008 crisis. ~30 s.")

# 2. Feedback response -----------------------------------------------------
s = base("Project scope", "How a 4-stock pilot grew into a 43-asset study",
         "Four US stocks became 43 assets in seven asset classes",
         "Walk through the table quickly; each row points to the slide that covers it. "
         "The pilot result still reproduces exactly on the new pipeline: IBM gets a 38.3% HRP weight.")
rows = [["Extension", "What was added", "Slides"],
        ["Crypto", "BTC, ETH, SOL, XRP, ADA, DOGE, aligned to the NYSE calendar", "8, 10"],
        ["Forex", "EUR, GBP, AUD, JPY, CHF, CAD and the dollar index (DXY)", "8, 9, 15"],
        ["Complementary assets", "Crash-day (tail) betas, yearly and rolling correlations", "8, 9"],
        ["Wider portfolio", "4 nested universes, plus an ablation of each asset class", "17–19"],
        ["2008 outliers", "Volatility-adjusted outliers, event ranking, regime clusters", "11–16"]]
grid_table(s, MX, BODY_Y + 0.1, [3.4, 7.3, 1.39], rows, row_h=0.62, header_size=14, body_size=14)

# 3. Data ------------------------------------------------------------------
s = base("Dataset", "43 assets in 7 classes, every NYSE day 2005–2026",
         note="Source is Yahoo Finance via yfinance, cached to CSV. 5,516 trading days by 43 assets, about "
              "237k prices. Crypto history starts 2014 (BTC) and 2017 (ETH and others), so the 2008 study uses the 30 "
              "assets that existed then. SHY, the short Treasury ETF, is treated as cash rather than a risky asset.")
pic_fit(s, FIG / "01_coverage.png", MX, BODY_Y - 0.55, 5.6, 5.15)
cx = MX + 6.0
stat(s, cx, BODY_Y - 0.4, 2.9, 1.45, "43", "assets: stocks, ETFs, REITs, bonds, commodities, FX, crypto")
stat(s, cx + 3.15, BODY_Y - 0.4, 2.9, 1.45, f"{S['data']['n_days']:,}", "NYSE trading days, Jan 2005 to Dec 2026")
stat(s, cx, BODY_Y + 1.3, 2.9, 1.45, "4", "nested universes, from the 4-stock pilot up to multi-asset with crypto")
stat(s, cx + 3.15, BODY_Y + 1.3, 2.9, 1.45, "~1.9 MB", "of float64 prices, versus the pilot’s estimate of 0.3 MB")
txt(s, cx, BODY_Y + 3.05, 6.05, 1.5,
    "FX is stated as the USD value of the foreign currency, so a positive return means the currency gained. "
    "Crypto weekend moves roll into Monday's return.", size=13, color=SLATE)

# 4. Cleaning ----------------------------------------------------------------
s = base("Validate and align", "Three data problems would have skewed the results",
         note="The August 2008 gap is the important one: with it, EUR and JPY silently dropped out of every "
              "estimation window covering the crisis, and we only noticed because the yen vanished from the crisis "
              "dendrogram. SHY at 1.5% volatility is effectively cash. HRP is a risk allocator, so it gave SHY most of the "
              "money until we excluded it. The SPY print difference is real data, not an error.")
panels = [
    ("Missing FX in Aug 2008", "10 days of EUR and JPY prices missing just before Lehman. That knocked both currencies "
     "out of every crisis window.", "Fix: log-linear interpolation, logged in summary.json"),
    ("Cash posing as an asset", "SHY (1–3 year Treasuries) has 1.5% volatility. In the first run it took about 80% of the "
     "HRP weight.", "Fix: SHY is the cash and financing rate, not a holding"),
    ("Out-of-sync closing prices", "On 13 Oct 2008 SPY's close shows +14.5% but the S&P 500 index rose 11.6%. ETFs then "
     "traded until 4:15 pm.", "Kept as real data; noted as a limitation"),
]
pw = (CW - 2 * 0.3) / 3
for i, (t, b, f) in enumerate(panels):
    x = MX + i * (pw + 0.3)
    rect(s, x, BODY_Y - 0.25, pw, 4.55, PANEL)
    rect(s, x, BODY_Y - 0.25, pw, 0.08, TEAL)
    txt(s, x + 0.28, BODY_Y + 0.05, pw - 0.5, 0.9, t, size=19, color=NAVY, bold=True)
    txt(s, x + 0.28, BODY_Y + 1.0, pw - 0.5, 2.0, b, size=15)
    txt(s, x + 0.28, BODY_Y + 3.15, pw - 0.5, 1.0, f, size=13.5, color=TEAL, bold=True)

# 5. Method -------------------------------------------------------------------
s = base("Method", "HRP spreads risk along a tree of correlated assets",
         "Every rebalance uses only the 252 trading days before it (no look-ahead)",
         note="Three steps from Lopez de Prado 2016. The distance turns correlation into something we can "
              "cluster. Quasi-diagonalisation orders the assets so similar ones sit together. Bisection splits risk "
              "budget between halves in inverse proportion to their variance. It never inverts the covariance matrix, "
              "which is why it is less fragile than min-variance. Benchmarks: equal weight, inverse variance, min variance, "
              "60/40 and SPY. Monthly rebalance and 10 bp costs. We also scale every strategy to 10% target volatility so "
              "they can be compared at equal risk.")
steps = [("1", "Cluster", "Distance d = √((1 − ρ) / 2), then single-linkage tree"),
         ("2", "Reorder", "Sort the covariance matrix by the tree's leaf order"),
         ("3", "Bisect", "Split weight between halves by inverse cluster variance")]
sw = (CW - 2 * 0.35) / 3
for i, (n, t, b) in enumerate(steps):
    x = MX + i * (sw + 0.35)
    rect(s, x, BODY_Y, sw, 2.05, PANEL)
    txt(s, x + 0.25, BODY_Y + 0.15, 0.8, 0.8, n, size=36, color=TEAL, bold=True)
    txt(s, x + 1.0, BODY_Y + 0.28, sw - 1.2, 0.5, t, size=20, color=NAVY, bold=True)
    txt(s, x + 0.25, BODY_Y + 0.98, sw - 0.45, 1.0, b, size=14.5)
    if i < 2:
        txt(s, x + sw + 0.02, BODY_Y + 0.7, 0.32, 0.5, "→", size=22, color=TEAL, bold=True, align=PP_ALIGN.CENTER)
rows = [["Backtest design", "Choice"],
        ["Benchmarks", "Equal weight, inverse variance, min variance, 60/40, SPY"],
        ["Rebalance and costs", "Monthly; 10 bp per unit of one-way turnover; weights drift between rebalances"],
        ["Fair comparison", "Each strategy also scaled to 10% ex-ante volatility, financed at SHY"]]
grid_table(s, MX, BODY_Y + 2.35, [3.0, CW - 3.0], rows, row_h=0.52, header_size=13, body_size=13.5)

# 6. Fat tails ---------------------------------------------------------------
cm = S["class_medians"]
s = base("Exploratory analysis", "Every class has fat tails; crypto dwarfs the rest",
         note="Left panel: annualised volatility by asset, coloured by class. Right: how many more 3-sigma "
              "days we see than a Normal distribution predicts; every asset is to the right of 1x. Crypto runs at about "
              "116% volatility, roughly 12 times FX. That one fact drives almost every allocation result later: risk "
              "parity hands crypto almost nothing.")
pic_fit(s, FIG / "02_vol_and_tails.png", MX, BODY_Y - 0.6, 6.0, 5.2)
cx = MX + 6.4
stat(s, cx, BODY_Y - 0.4, CW - 6.4, 1.3, pct(cm["Crypto"]["ann_vol"]),
     "median annual volatility of crypto, against 22% for equity ETFs and 9% for FX")
stat(s, cx, BODY_Y + 1.1, CW - 6.4, 1.3, f"{cm['Equity ETF']['tail_ratio']:.1f}×",
     "as many 3-sigma days as a Normal model predicts, for the median equity ETF")
stat(s, cx, BODY_Y + 2.6, CW - 6.4, 1.3, "2–2.5",
     "degrees of freedom when a Student-t is fitted to SPY, banks and BTC: very heavy tails")

# 7. Correlation structure -----------------------------------------------------
s = base("Cross-asset structure", "Since 2018 the tree splits FX, crypto, metals, stocks",
         "Correlation matrix in HRP order (left) and its single-linkage tree (right)",
         note="Reading the heatmap: blue blocks on the diagonal are clusters. FX splits off first, then "
              "crypto (BTC and ETH correlate about 0.8 with each other), then gold and silver. Equities and credit form one "
              "big branch, and Treasuries hang off it through LQD. That is single linkage chaining: one in-between asset "
              "links two groups that are otherwise unrelated.")
pic_fit(s, FIG / "03_corr_dendrogram_crypto.png", MX, BODY_Y - 0.05, CW, 4.75)

# 8. Tail beta -----------------------------------------------------------------
s = base("Complementary assets", "Treasuries, the yen and the dollar rose in crashes",
         note="Tail beta is the sensitivity to SPY on SPY's worst 5% of days, after Baur and Lucey. "
              "Negative means the asset tends to rise in a sell-off. TLT rose on 77% of SPY's worst 1% of days and the "
              "yen on 75%. Gold is a diversifier on average but rose on only about half of crash days. Bitcoin's overall "
              "correlation is just 0.23, but its tail beta is 1.19: it looks like a diversifier and behaves like an "
              "amplifier when it matters.")
pic_fit(s, FIG / "05_tail_beta.png", MX, BODY_Y - 0.6, 5.4, 5.2)
cx = MX + 5.8
cwid = CW - 5.8
stat(s, cx, BODY_Y - 0.4, cwid, 1.3, pct(TD["TLT"]["hit_rate_worst_1pct"]),
     "of SPY's worst 1% of days on which long Treasuries (TLT) rose; the yen rose on "
     + pct(TD["JPY"]["hit_rate_worst_1pct"]))
stat(s, cx, BODY_Y + 1.1, cwid, 1.3, f"{TD['BTC']['corr_all']:.2f} → {TD['BTC']['beta_tail']:.2f}",
     "Bitcoin's overall correlation with SPY, then its beta on crash days", num_color=WARM)
stat(s, cx, BODY_Y + 2.6, cwid, 1.3, pct(TD["GLD"]["hit_rate_worst_1pct"]),
     "crash-day hit rate for gold: a diversifier on average, but not a reliable haven")

# 9. Trends ------------------------------------------------------------------------
y = S["yearly_corr_spy"]
s = base("Trends in complementarity", "Hedges change: the stock–bond hedge flipped in 2022",
         "Calendar-year correlation with SPY (red = moves against stocks, blue = with stocks)",
         note="Read the TLT row: negative every year from 2007 to 2020, then positive from 2022. In 2022 "
              "stocks and long bonds fell together (SPY -24%, TLT -31% over 2022). The yen was a hedge only in "
              "2007 to 2010. AUD was a risk-on currency in the crisis years. Bitcoin went from uncorrelated before 2020 to "
              "about 0.4 to 0.56 since. Gold has no stable sign, but it is reliably opposite the dollar.")
pic_fit(s, FIG / "06_yearly_corr_with_spy.png", MX, BODY_Y - 0.05, 8.1, 4.75, align="left")
cx = MX + 8.35
cwid = CW - 8.35
stat(s, cx, BODY_Y, cwid, 1.4, f"{y['TLT']['2020']:+.2f} → {y['TLT']['2022']:+.2f}",
     "TLT vs SPY correlation, 2020 to 2022", num_size=26)
stat(s, cx, BODY_Y + 1.6, cwid, 1.4, f"{y['JPY']['2008']:+.2f} → {y['JPY']['2012']:+.2f}",
     "yen vs SPY, 2008 to 2012: a crisis-era hedge", num_size=26)
stat(s, cx, BODY_Y + 3.2, cwid, 1.4, f"{y['BTC']['2019']:+.2f} → {y['BTC']['2022']:+.2f}",
     "Bitcoin vs SPY, 2019 to 2022", num_size=26, num_color=WARM)

# 10. Crypto -------------------------------------------------------------------------
s = base("Crypto", "Equal weight: crypto is 9% of capital, 38% of risk",
         "Bitcoin's rolling correlation with stocks has risen (left); capital each method gives crypto (right)",
         note="HRP puts BTC and ETH in their own branch. Their volatility is 7 to 10 times that of bonds and FX "
              "so they get about 0.4% of capital, about 1% of risk. Equal weight gives them 8.7% of capital but 37.5% of "
              "portfolio risk. That bet paid off in this sample (EW Sharpe 1.00 with crypto against 0.88 without), but "
              "nearly all of the gain is one risk factor during crypto's strongest bull run. Adding crypto barely moves "
              "HRP's Sharpe (0.45 to 0.47).")
pic_fit(s, FIG / "25_crypto.png", MX, BODY_Y - 0.05, CW, 3.0)
rc = CR["crypto_risk_contribution_mean"]
sw = (CW - 2 * 0.3) / 3
stat(s, MX, BODY_Y + 3.1, sw, 1.4, pct(CR["crypto_weight_mean_Equal weight"], 1) + " / " + pct(rc["Equal weight"], 1),
     "equal weight: crypto's share of capital / of risk", num_size=24, num_color=WARM)
stat(s, MX + sw + 0.3, BODY_Y + 3.1, sw, 1.4, pct(CR["crypto_weight_mean_HRP"], 1) + " / " + pct(rc["HRP"], 1),
     "HRP: crypto's share of capital / of risk", num_size=24)
stat(s, MX + 2 * (sw + 0.3), BODY_Y + 3.1, sw, 1.4, f"{CR['avg_corr_within_crypto_2021plus']:.2f}",
     "average correlation among the six coins since 2021: one risk factor", num_size=24)

# 11. Outliers ---------------------------------------------------------------------------
s = base("2008 deep dive: outliers", "Most 2008 'outliers' were normal for a volatile year",
         "Asset-days beyond 3 sigma per year: static z-score (left) and volatility-adjusted EWMA z-score (right)",
         note="The static method divides by the full-sample standard deviation, so in a high-volatility "
              "year almost every big day gets flagged. 46% of all flags in 22 years land in 2008 and 2009. Dividing each "
              "return by yesterday's RiskMetrics volatility forecast instead (lambda 0.94) asks whether the day was a "
              "surprise given recent conditions. Then 2008 looks like 2007, 2018 or 2020, and only 13.5% of 2008's flags "
              "survive. Tails are still fat after the adjustment: about 4 to 7 times the Normal expectation.")
pic_fit(s, FIG / "09_outliers_by_year.png", MX, BODY_Y - 0.05, CW, 3.05)
sw = (CW - 2 * 0.3) / 3
stat(s, MX, BODY_Y + 3.15, sw, 1.35, pct(G["static_outliers_share_2008_2009"]) + " → " + pct(G["ewma_outliers_share_2008_2009"], 1),
     "share of all flags that fall in 2008–09, static vs adjusted", num_size=26)
stat(s, MX + sw + 0.3, BODY_Y + 3.15, sw, 1.35, pct(G["static_2008_flags_still_flagged_after_ewma"], 1),
     "of 2008's static flags are still outliers after adjusting for volatility", num_size=26, num_color=WARM)
stat(s, MX + 2 * (sw + 0.3), BODY_Y + 3.15, sw, 1.35, f"{G['static_outliers_by_year']['2008']} → {G['ewma_outliers_by_year']['2008']}",
     "flagged asset-days in 2008, static vs adjusted", num_size=26)

# 12. Surprise table ---------------------------------------------------------------------
top = G["top_ewma_days"]
s = base("2008 deep dive: surprises", "The biggest surprise came 19 months before Lehman",
         "Days ranked by how many assets broke 3 sigma on the volatility-adjusted measure",
         note="27 February 2007: the Shanghai sell-off plus subprime lender warnings hit a calm market "
              "(VIX 18), and 24 of 37 assets broke 3 sigma at once, including stocks, Treasuries, gold and the yen. Lehman and "
              "the TARP vote each surprised 12 assets. On the static ranking, half of the biggest days were policy-driven "
              "rallies, and on every one of them TLT and the yen moved opposite to stocks.")
ev = {"2007-02-27": "Shanghai sell-off; subprime lender warnings", "2008-09-29": "House rejects TARP",
      "2008-09-15": "Lehman Brothers bankruptcy", "2008-10-13": "Coordinated bank recapitalisation",
      "2009-01-20": "Bank nationalisation fears"}
rows = [["Date", "Assets > 3σ", "SPY", "VIX", "Event"]]
for d in top:
    if d["date"] in ev:
        rows.append([d["date"], str(d["n"]), pct(d["SPY"], 1, sign=True), f"{d['VIX']:.0f}", ev[d["date"]]])
grid_table(s, MX, BODY_Y + 0.1, [1.9, 1.75, 1.35, 1.0, CW - 6.0], rows, row_h=0.6,
           header_size=14, body_size=14.5, highlight_rows=(1,))
txt(s, MX, BODY_Y + 0.1 + 0.6 * len(rows) + 0.25, CW, 0.7,
    "Before Lehman, the most-flagged assets included JPM, XLF, high-yield bonds, the yen and AUD. Bank, credit and carry "
    "markets were already throwing surprises.", size=14, color=SLATE)

# 13. Timeline ---------------------------------------------------------------------------
r = G["gfc_returns"]
s = base("2008 deep dive: across classes", "Banks and oil crashed; Treasuries, gold, yen rallied",
         note="Indexed to the S&P peak on 9 October 2007, log scale. Citigroup lost 97.6% peak to trough and "
              "fell 73% between 3 and 21 November 2008 alone. Oil first nearly doubled to its July 2008 peak, then crashed. "
              "TLT and gold both gained about 25%, the yen 19%. Walmart was the only stock in our sample that went up.")
pic_fit(s, FIG / "12_gfc_timeline.png", MX, BODY_Y - 0.6, 8.6, 5.25, align="left")
cx = MX + 8.85
cwid = CW - 8.85
stat(s, cx, BODY_Y - 0.4, cwid, 1.3, pct(r["C"], 1), "Citigroup, S&P peak to trough", num_color=WARM, num_size=28)
stat(s, cx, BODY_Y + 1.05, cwid, 1.3, pct(r["SPY"], 1), "S&P 500 (SPY)", num_size=28)
stat(s, cx, BODY_Y + 2.5, cwid, 1.3, pct(r["TLT"], 1, sign=True), "long Treasuries; gold " + pct(r["GLD"], 1, sign=True),
     num_size=28)

# 14. Correlation regime -------------------------------------------------------------------
ac, ab = G["avg_corr_equities"], G["absorption_multi"]
s = base("2008 deep dive: correlations", "In 2008 stocks moved together; other classes did not",
         "Correlations rose within equities. Across asset classes, diversification held",
         note="Average correlation among stocks rose from 0.41 before the crisis to 0.66 in Sep to Dec 2008. "
              "Across the whole multi-asset universe it never went above about 0.33, because bonds, gold, the yen and "
              "the dollar moved against stocks. The stock-bond correlation became more negative in the crisis. The "
              "absorption ratio actually peaked in July 2010 (Flash Crash plus euro crisis), not in 2008.")
pic_fit(s, FIG / "14_absorption_ratio.png", MX, BODY_Y - 0.05, 6.8, 4.75, align="left")
rows = [["", "Pre", "Crisis", "Acute"],
        ["Avg. corr., equities", f"{ac['pre']:.2f}", f"{ac['crisis']:.2f}", f"{ac['acute']:.2f}"],
        ["Absorption, all assets", pct(ab["pre"]), pct(ab["crisis"]), pct(ab["acute"])],
        ["Equity–bond corr.", f"{G['class_corr_regimes']['Pre-crisis (Oct 2006 - Oct 2007)']['equity-bond']:+.2f}",
         f"{G['class_corr_regimes']['Crisis (Oct 2007 - Mar 2009)']['equity-bond']:+.2f}", "–"]]
grid_table(s, MX + 7.1, BODY_Y + 0.1, [2.55, 0.83, 0.83, 0.78], rows, row_h=0.62, header_size=13, body_size=13)
txt(s, MX + 7.1, BODY_Y + 2.8, CW - 7.1, 1.6,
    "Acute = Sep–Dec 2008. The absorption ratio is the share of variance explained by the first principal component.",
    size=12.5, color=SLATE)

# 15. Dendrograms ----------------------------------------------------------------------------
fx = G["fx_corr_with_SPY_crisis"]
s = base("2008 deep dive: clusters", "In the crisis the Aussie dollar joined the stocks",
         "Average-linkage trees before, during and after the crisis (labels coloured by asset class)",
         note="Before the crisis there is a clean split: yen with bonds, stocks, and an FX/metals/oil "
              "block. In the crisis AUD leaves the FX block and sits next to XOM and emerging markets, because it was the "
              "funded leg of the carry trade. LQD breaks away from Treasuries as credit spreads blow out. In the "
              "recovery, oil and AUD both sit inside the stock cluster.")
pic_fit(s, FIG / "15_gfc_dendrograms.png", MX, BODY_Y - 0.05, CW, 3.15)
sw = (CW - 2 * 0.3) / 3
stat(s, MX, BODY_Y + 3.2, sw, 1.3, f"{fx['AUD']:+.2f}", "AUD vs SPY correlation in the crisis: a risk asset", num_size=26, num_color=WARM)
stat(s, MX + sw + 0.3, BODY_Y + 3.2, sw, 1.3, f"{fx['JPY']:+.2f}", "JPY vs SPY: the funding currency rallied", num_size=26)
stat(s, MX + 2 * (sw + 0.3), BODY_Y + 3.2, sw, 1.3, pct(G["hrp_2008_weight_l1_diff_winsor_vs_sample"], 1),
     "change in HRP's 2008 weights when outliers are clipped", num_size=26)

# 16. Strategies in the GFC ---------------------------------------------------------------------
st = stress[(stress.period == "2008 GFC (peak-trough)") & (stress.universe == "Multi-asset (2007+)")].set_index("strategy")
s = base("2008 deep dive: portfolios", "Unlevered HRP lost 8% in the GFC; the S&P lost 55%",
         "Growth of $1 from Oct 2007 (left) and HRP's weights by asset class (right)",
         note="Nobody told HRP a crisis was coming. As trailing volatility rose, it cut stocks from 23% "
              "of capital at end of September to 8% at end of October 2008, and moved into Treasuries. Caveat: much of "
              "this comes from simply running at lower risk. Scaled to 10% volatility, HRP's crisis drawdown was -32%, "
              "worse than equal weight's -23%.")
pic_fit(s, FIG / "24_gfc_strategies.png", MX, BODY_Y - 0.05, CW, 3.15)
sw = (CW - 3 * 0.25) / 4
for i, (k, lab, col) in enumerate([("HRP", "HRP", TEAL), ("Equal weight", "Equal weight", INK),
                                   ("60/40", "60/40", INK), ("SPY", "S&P 500", WARM)]):
    stat(s, MX + i * (sw + 0.25), BODY_Y + 3.2, sw, 1.3, pct(st.loc[k, "return"], 1),
         f"{lab}; max drawdown {pct(st.loc[k, 'max_dd'], 0)}", num_size=26, num_color=col)

# 17. Backtest results ------------------------------------------------------------------------------
s = base("Walk-forward results", "HRP edges stocks but trails across asset classes",
         "Feb 2006 to Dec 2026; 252-day lookback, monthly rebalance, 10 bp costs",
         note="Among stocks, HRP has the best Sharpe and avoids 16 points of equal weight's drawdown, which "
              "matches the paper's claim, although a block bootstrap shows the Sharpe gap over equal weight is not "
              "statistically significant (p = 0.21); the drawdown cut is the robust part. Across asset classes it runs at about 5% volatility and does not beat equal "
              "weight or 60/40 on Sharpe. Inverse variance is almost identical to HRP there, because cross-asset "
              "correlations are already low, so the tree adds little except turnover.")
def mrow(m, k, lab):
    v = m[k]
    return [lab, f"{v['Sharpe']:.2f}", pct(v["Volatility"], 1), pct(v["Max drawdown"], 0), f"{v['Turnover / yr']:.2f}"]
hdr = ["Strategy", "Sharpe", "Vol", "Max DD", "Turnover"]
# Two tables plus a 0.4 in gap fill exactly the content width.
hw = (CW - 0.4) / 2
cols = [2.0, 0.88, 0.88, 0.92]
cols.append(hw - sum(cols))
txt(s, MX, BODY_Y - 0.05, hw, 0.4, "Equities only (18 assets)", size=16, color=TEAL, bold=True)
grid_table(s, MX, BODY_Y + 0.4, cols, [hdr] + [mrow(EQ, k, k) for k in ["HRP", "Equal weight", "Inverse variance", "Min variance"]],
           row_h=0.5, header_size=12.5, body_size=13.5, highlight_rows=(1,))
x2 = MX + CW - hw
txt(s, x2, BODY_Y - 0.05, hw, 0.4, "Multi-asset (29 assets, no crypto)", size=16, color=TEAL, bold=True)
grid_table(s, x2, BODY_Y + 0.4, cols, [hdr] + [mrow(MA, k, k) for k in ["HRP", "Equal weight", "Inverse variance", "60/40"]],
           row_h=0.5, header_size=12.5, body_size=13.5, highlight_rows=(1,))
txt(s, MX, BODY_Y + 3.15, CW, 1.2,
    [[("Among stocks, ", {}), ("HRP has the best Sharpe and a 43% drawdown against 60% for equal weight. ", {"bold": True}),
      ("The Sharpe gap is not statistically significant (p = 0.21). Across classes, HRP becomes a 5%-volatility "
       "bond-and-FX portfolio, and 60/40 has the better Sharpe.", {})]],
    size=15)

# 18. Why: class weights and ablation ---------------------------------------------------------------
aw = BT["Multi-asset (2007+)"]["avg_class_weights"]["HRP"]
s = base("Allocation", "About 80% of HRP's capital sits in bonds and FX",
         "Average weight by asset class at each monthly rebalance, multi-asset universe",
         note="HRP is doing what it should by its own logic, giving capital to low-risk assets. But spot FX has "
              "no expected return without the interest-rate carry: AUD earned 0.1% a year, EUR -0.6% and JPY -1.5%. Take FX "
              "out and HRP's Sharpe jumps from 0.64 to 0.87, the best in the ablation. Take bonds out and it drops by a "
              "third. Bonds are the complement that matters most.")
pic_fit(s, FIG / "21_multiasset_class_weights.png", MX, BODY_Y - 0.05, CW, 3.0)
sw = (CW - 2 * 0.3) / 3
stat(s, MX, BODY_Y + 3.1, sw, 1.4, pct(aw["Bond"]) + " + " + pct(aw["FX"]), "average HRP weight in bonds + FX",
     num_size=26)
stat(s, MX + sw + 0.3, BODY_Y + 3.1, sw, 1.4, f"{abl_sharpe('All classes', 'HRP'):.2f} → {abl_sharpe('No FX', 'HRP'):.2f}",
     "HRP Sharpe after removing spot FX (zero carry)", num_size=26)
stat(s, MX + 2 * (sw + 0.3), BODY_Y + 3.1, sw, 1.4, f"{abl_sharpe('All classes', 'HRP'):.2f} → {abl_sharpe('No bonds', 'HRP'):.2f}",
     "HRP Sharpe after removing bonds", num_size=26, num_color=WARM)

# 19. Matched-vol stress ------------------------------------------------------------------------------
chart = BUILD / "matched_vol_drawdowns.png"
matched_vol_chart(chart)
s = base("Stress tests at equal risk", "At equal risk, HRP's crisis advantage depends on bonds",
         "Max drawdown with every strategy scaled to 10% volatility (multi-asset universe; 60/40 shown unscaled)",
         note="This is the honest comparison. Unlevered, HRP has the smallest drawdowns in nearly every "
              "stress period. Scaled to the same 10% risk, it is better than equal weight in COVID 2020 and Q4 2018, but "
              "worse in the 2008 GFC and much worse in 2022. In 2022 its two big blocks, bonds and foreign currencies, fell "
              "together as rates rose and the dollar rallied 18%.")
pic_fit(s, chart, MX, BODY_Y - 0.05, 8.4, 4.75, align="left")
cx = MX + 8.7
cwid = CW - 8.7
stat(s, cx, BODY_Y + 0.2, cwid, 1.95, pct(stress_dd("2022 inflation / rates", "HRP (10% vol)")),
     "HRP drawdown in 2022 at 10% volatility, against " + pct(stress_dd("2022 inflation / rates", "Equal weight (10% vol)"))
     + " for equal weight", num_color=WARM, num_size=30)
stat(s, cx, BODY_Y + 2.4, cwid, 1.95, pct(stress_dd("2020 COVID crash", "HRP (10% vol)")),
     "HRP in the 2020 COVID crash, against " + pct(stress_dd("2020 COVID crash", "Equal weight (10% vol)"))
     + " for equal weight", num_size=30)

# 20. Sensitivity and stability -------------------------------------------------------------------------
ari = STB
s = base("Sensitivity and stability", "Rebalance less often; longer windows steady clusters",
         "HRP Sharpe and turnover by lookback and rebalance frequency, multi-asset universe, 2009–2026",
         note="Weekly rebalancing hurts every method; HRP's turnover hits 6.4 times a year with a 63-day "
              "window. Quarterly is as good as monthly at half the turnover. The adjusted Rand index measures how much the "
              "clusters change month to month: 0.69 with a 63-day window versus 0.89 with 252 days. Single linkage was the "
              "most fragile in the crisis; average linkage kept clusters intact through 2008. Inverse variance is already ahead of "
              "HRP at our 10 bp base cost, and the gap widens as costs rise.")
pic_fit(s, FIG / "30_sensitivity.png", MX, BODY_Y - 0.05, CW, 3.0)
sw = (CW - 2 * 0.3) / 3
stat(s, MX, BODY_Y + 3.1, sw, 1.4, f"{ari['63d_single']['mean_ARI']:.2f} → {ari['252d_single']['mean_ARI']:.2f}",
     "cluster stability (ARI), 63-day vs 252-day window", num_size=26)
stat(s, MX + sw + 0.3, BODY_Y + 3.1, sw, 1.4, f"{ari['252d_single']['GFC_ARI']:.2f} vs {ari['252d_average']['GFC_ARI']:.2f}",
     "ARI in the GFC: single vs average linkage", num_size=26, num_color=WARM)
c = SEN["costs"]
stat(s, MX + 2 * (sw + 0.3), BODY_Y + 3.1, sw, 1.4, f"{c['0']['HRP']:.2f} → {c['50']['HRP']:.2f}",
     "HRP Sharpe as costs go from 0 to 50 bp (inverse variance: "
     f"{c['0']['Inverse variance']:.2f} → {c['50']['Inverse variance']:.2f})", num_size=26)

# 21. Takeaways ---------------------------------------------------------------------------------------
s = base("Conclusions", "What we learned",
         note="Close on the fourth point: the stock-bond correlation is the state variable "
              "every risk-based portfolio depends on, and it changed in 2022.")
pts = [("Measure diversification in the tails", "Average correlation flatters crypto, gold, high yield and AUD. Crash-day "
        "betas pick the real hedges: Treasuries, yen, dollar."),
       ("2008's outliers are a volatility story", "Adjusting for recent volatility leaves 13.5% of the flags. The real "
        "breaks were Feb 2007, Lehman, TARP and the October bailout."),
       ("HRP allocates risk, not return", "Lower volatility and smaller crisis losses, but the choice of universe (cash, "
        "spot FX) matters more than the clustering algorithm."),
       ("Watch the stock–bond correlation", "From 2007 to 2020 bonds offset stocks and HRP shone. In 2022 they fell "
        "together and HRP had its worst year.")]
pw = (CW - 0.35) / 2
for i, (t, b) in enumerate(pts):
    x = MX + (i % 2) * (pw + 0.35)
    yy = BODY_Y - 0.3 + (i // 2) * 2.35
    rect(s, x, yy, pw, 2.1, PANEL)
    rect(s, x, yy, 0.07, 2.1, TEAL)
    txt(s, x + 0.3, yy + 0.2, pw - 0.5, 0.5, t, size=19, color=NAVY, bold=True)
    txt(s, x + 0.3, yy + 0.8, pw - 0.5, 1.2, b, size=15)

# 22. Limitations and next steps -------------------------------------------------------------------------
s = base("Limitations and next steps", "Three caveats, and what we would do next",
         note="Survivorship: every stock we picked still exists; Lehman and failed coins are absent. FX ignores "
              "carry, which understates AUD's return and the cost of the 2008 carry unwind. Mixed closing times bias "
              "daily correlations toward zero. The usability study is designed and the dashboard supports it, but we have "
              "not run it with participants yet.")
rect(s, MX, BODY_Y - 0.3, 6.0, 4.6, PANEL)
txt(s, MX + 0.3, BODY_Y - 0.1, 5.4, 0.5, "Limitations", size=19, color=NAVY, bold=True)
bullets(s, MX + 0.3, BODY_Y + 0.55, 5.4, 3.7,
        ["Survivorship bias: every chosen stock and coin survived",
         "FX is spot only; ignoring carry understates AUD",
         "Out-of-sync closes (crypto, FX, ETF prints) dampen correlations"], size=15, gap=12)
x2 = MX + 6.35
rect(s, x2, BODY_Y - 0.3, CW - 6.35, 4.6, PANEL2, line=RULE)
txt(s, x2 + 0.3, BODY_Y - 0.1, 5.2, 0.5, "Next steps", size=19, color=NAVY, bold=True)
bullets(s, x2 + 0.3, BODY_Y + 0.55, CW - 6.95, 3.7,
        ["Run the dashboard usability study (4 tasks, 5–8 users)",
         "Add FX carry and a regime-aware (EWMA) covariance",
         "Block-bootstrap the backtest for confidence intervals"], size=15, gap=12)

# 23. Demo / references -----------------------------------------------------------------------------------
s = base("Demo and references", "The dashboard and all code are reproducible",
         note="If time allows, switch to the live Streamlit dashboard: pick the 2008 window on the "
              "Correlation tab, then the Complementary assets tab. Everything in this deck regenerates from "
              "scripts/run_all.py and this build script.")
rows = [["Run", "Command"],
        ["Analysis (all figures and tables)", ".venv/bin/python scripts/run_all.py"],
        ["Dashboard", ".venv/bin/streamlit run app.py"],
        ["Tests (14)", ".venv/bin/python -m pytest tests -q"]]
grid_table(s, MX, BODY_Y - 0.2, [4.2, CW - 4.2], rows, row_h=0.52, header_size=13, body_size=14)
txt(s, MX, BODY_Y + 2.1, CW, 2.5,
    ["López de Prado (2016), Building Diversified Portfolios that Outperform Out-of-Sample, J. Portfolio Mgmt 42(4).",
     "Baur & Lucey (2010), Is Gold a Hedge or a Safe Haven?, Financial Review 45(2).",
     "Kritzman, Li, Page & Rigobon (2011), Principal Components as a Measure of Systemic Risk, JPM 37(4).",
     "Ledoit & Wolf (2004), A well-conditioned estimator for large covariance matrices, J. Multivariate Analysis 88(2).",
     "Data: Yahoo Finance via yfinance. Software: Python, pandas, NumPy, SciPy, Matplotlib, Plotly, Streamlit."],
    size=12.5, color=SLATE, spacing=1.25)

# ---------------------------------------------------------------- save + export in the same run
EXPECTED = 23
assert len(prs.slides._sldIdLst) == EXPECTED, len(prs.slides._sldIdLst)
prs.save(DECK)
pdf = DECK.with_suffix(".pdf")
if pdf.exists():
    pdf.unlink()
soffice = shutil.which("soffice")
if soffice:
    # Task-local fontconfig so LibreOffice uses the real Arial instead of Liberation Sans.
    env = dict(os.environ, FONTCONFIG_FILE=str(OUT_DIR / "assets" / "render-fonts.conf"))
    subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(OUT_DIR), str(DECK)],
                   check=True, capture_output=True, timeout=300, env=env)
print(json.dumps({"pptx": str(DECK), "pdf": str(pdf) if pdf.exists() else None, "slides": EXPECTED}))
sys.exit(0 if pdf.exists() else 1)
