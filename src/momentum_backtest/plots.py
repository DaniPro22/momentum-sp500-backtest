"""Shared chart style. Colour follows the entity in every figure of the repo."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, PercentFormatter

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"Momentum": "#257de0", "SPY": "#f47230", "Equal weight": "#00b894"}
NEUTRAL, NEUTRAL_LIGHT = "#8c8c8c", "#d9d9d9"
DIVERGING = LinearSegmentedColormap.from_list("rg", ["#ec4647", "#efefef", "#257de0"])
FIGURES = Path(__file__).resolve().parents[2] / "reports" / "figures"


def use_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "lines.linewidth": 2,
            "legend.frameon": False,
        }
    )


def save(fig: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")


def percent(ax: plt.Axes, axis: str = "y", decimals: int = 0) -> None:
    getattr(ax, f"{axis}axis").set_major_formatter(PercentFormatter(1, decimals=decimals))


def _spread(values: np.ndarray, gap: float) -> np.ndarray:
    """Push label positions apart so that they sit at least ``gap`` from each other."""
    order = np.argsort(values)
    placed = values[order].astype(float)
    for i in range(1, len(placed)):
        placed[i] = max(placed[i], placed[i - 1] + gap)
    out = np.empty_like(placed)
    out[order] = placed - (placed - values[order]).mean()
    return out


def wealth(curves: pd.DataFrame, title: str) -> plt.Figure:
    """Growth of 1 dollar on a log axis, with every line named at its end."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for name in curves:
        ax.plot(curves.index, curves[name], color=COLORS.get(name, NEUTRAL), label=name)
    ax.set_yscale("log")
    ticks = [
        t for t in (0.5, 1, 2, 3, 4, 6, 8, 12) if curves.min().min() <= t <= curves.max().max()
    ]
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    ax.minorticks_off()
    ends = np.log(curves.iloc[-1].to_numpy())
    for name, y, value in zip(curves, np.exp(_spread(ends, 0.09)), curves.iloc[-1], strict=True):
        ax.annotate(f" {name}  ${value:.2f}", (curves.index[-1], y), va="center")
    ax.set(title=title, ylabel="Growth of $1 (log scale)")
    return fig


def drawdowns(curves: pd.DataFrame, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for name in curves:
        label = f"{name} (worst {curves[name].min():.1%})"
        ax.plot(curves.index, curves[name], color=COLORS[name], lw=1.5, label=label)
    percent(ax)
    ax.set(title=title, ylabel="Drawdown")
    ax.legend(loc="lower left")
    return fig


def monthly_heatmap(monthly: pd.Series, yearly: pd.Series, title: str) -> plt.Figure:
    grid = monthly.groupby([monthly.index.year, monthly.index.month]).first().unstack()
    grid = grid.reindex(columns=range(1, 13))
    grid["Year"] = yearly.groupby(yearly.index.year).first()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.imshow(grid.to_numpy(float), cmap=DIVERGING, vmin=-0.2, vmax=0.2, aspect="auto")
    for (r, c), value in np.ndenumerate(grid.to_numpy(float)):
        if np.isfinite(value):
            weight = "bold" if c == 12 else "normal"
            tone = "white" if abs(value) > 0.15 else INK
            ax.text(
                c, r, f"{value:.1%}", ha="center", va="center", size=8, color=tone, weight=weight
            )
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax.set_xticks(range(13), [*names, "Year"])
    ax.set_yticks(range(len(grid)), grid.index)
    ax.axvline(11.5, color="white", lw=4)
    ax.grid(False)
    ax.set_title(title)
    return fig


def histogram_with_marker(
    ax: plt.Axes, values: np.ndarray, marker: float, label: str, title: str, xlabel: str, bins=120
) -> None:
    """Distribution of the random agents with the strategy marked on it."""
    counts, edges = np.histogram(values, bins=bins)
    ax.fill_between(edges[:-1], counts / counts.sum(), step="post", color=NEUTRAL_LIGHT)
    ax.axvline(marker, color=COLORS["Momentum"])
    ax.annotate(
        label,
        (marker, 0.97),
        xycoords=("data", "axes fraction"),
        xytext=(6, 0),
        textcoords="offset points",
        ha="left",
        va="top",
    )
    ax.set(title=title, xlabel=xlabel, ylabel="Share of agents")
    percent(ax, decimals=1)


def matrix(ax: plt.Axes, table: pd.DataFrame, title: str, fmt: str = "{:.2f}") -> None:
    """Annotated single-hue heatmap of a two-way table."""
    values = table.to_numpy(float)
    ramp = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#338ced", "#0e3d7e"])
    ax.imshow(values, cmap=ramp, aspect="auto")
    middle = (np.nanmin(values) + np.nanmax(values)) / 2
    for (r, c), value in np.ndenumerate(values):
        tone = "white" if value > middle else INK
        ax.text(c, r, fmt.format(value), ha="center", va="center", color=tone)
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.set(title=title, xlabel=table.columns.name or "", ylabel=table.index.name or "")
    ax.grid(False)
