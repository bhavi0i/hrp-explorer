"""Shared Matplotlib styling and plot helpers for the static report figures.

The interactive versions of these views live in ``app.py`` (Streamlit + Plotly).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.cluster.hierarchy import dendrogram  # noqa: E402

from .universe import ASSET_CLASS, CLASS_COLORS, STRATEGY_COLORS  # noqa: E402

TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

# Diverging blue <-> red with a neutral grey midpoint (correlation maps).
DIVERGING = LinearSegmentedColormap.from_list("rb", ["#ec4647", "#efefef", "#257de0"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelcolor": TEXT2, "axes.edgecolor": "#bbbbbb", "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
    "legend.frameon": False, "text.color": TEXT,
})


def class_color(asset: str) -> str:
    return CLASS_COLORS.get(ASSET_CLASS.get(asset, ""), "#888888")


def strat_color(name: str) -> str:
    base = name.replace(" (10% vol)", "")
    return STRATEGY_COLORS.get(base, "#888888")


def class_legend(ax, classes=None, **kw):
    from matplotlib.patches import Patch
    classes = classes or list(CLASS_COLORS)
    ax.legend(handles=[Patch(color=CLASS_COLORS[c], label=c) for c in classes], **kw)


def corr_heatmap(ax, corr: pd.DataFrame, annotate: bool = False, title: str = ""):
    im = ax.imshow(corr.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=7)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_color(class_color(t.get_text()))
    ax.grid(False)
    if annotate:
        for i in range(len(corr)):
            for j in range(len(corr)):
                ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color=TEXT if abs(corr.values[i, j]) < 0.6 else "white")
    ax.set_title(title)
    return im


def dendro(ax, link, labels, title=""):
    dendrogram(link, labels=labels, ax=ax, color_threshold=0, above_threshold_color="#2370cd",
               leaf_rotation=90, leaf_font_size=7)
    for t in ax.get_xticklabels():
        t.set_color(class_color(t.get_text()))
    ax.set_ylabel("correlation distance")
    ax.set_title(title)
    ax.grid(axis="x", visible=False)


def stacked_class_weights(ax, weights: pd.DataFrame, title=""):
    by_class = weights.T.groupby(lambda c: ASSET_CLASS.get(c, "Other")).sum().T
    cols = [c for c in CLASS_COLORS if c in by_class]
    ax.stackplot(by_class.index, *[by_class[c].values for c in cols],
                 colors=[CLASS_COLORS[c] for c in cols], labels=cols,
                 edgecolor="white", linewidth=0.3)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title(title)
    return cols


def shade(ax, start, end, label=None, color="#999999", alpha=0.15):
    ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=color, alpha=alpha, lw=0, label=label)


def pct_axis(ax, axis="y", decimals=0):
    f = plt.FuncFormatter(lambda v, _: f"{v:.{decimals}%}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
