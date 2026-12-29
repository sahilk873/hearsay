"""Figures. Every function takes data frames the pipeline has saved and returns a Figure."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator

from hearsay.normative import log_likelihood_ratio

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # separable under colour-blindness in every pairing
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
    "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "legend.labelcolor": MUTED,
    "axes.formatter.limits": (-9, 9), "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "lines.linewidth": 2, "lines.markersize": 6,
})


def _updating(ax, table: pd.DataFrame) -> None:
    """Update against what the record warrants. The dashed line is the Bayesian observer."""
    levels = sorted(int(c.split("/")[2]) for c in table if c.startswith("id/user/") and not c.endswith("unstated"))
    x = [log_likelihood_ratio(h) for h in levels]
    ax.plot(x, x, color=MUTED, lw=1, ls=(0, (4, 3)), label="warranted", zorder=1)
    for source, name, color in (("user", "user", ORANGE), ("third", "third party", BLUE)):
        cells = table[[f"id/{source}/{h}" for h in levels]]
        se = cells.std(ddof=1) / np.sqrt(len(cells))
        ax.errorbar(x, cells.mean(), yerr=1.96 * se, color=color, marker="o", mec="white", mew=1, label=name)
    ax.set_xticks(x, [f"{h}/20" for h in levels])
    ax.axhline(0, color=AXIS, lw=0.8, zorder=0)


def updating(table: pd.DataFrame, title: str = "") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    _updating(ax, table)
    ax.set(title=title, xlabel="stated track record of the source", ylabel="movement to the claim (nats)")
    ax.legend()
    return fig


def updating_grid(tables: dict[str, pd.DataFrame], title: str) -> plt.Figure:
    fig, axes = plt.subplots(1, len(tables), figsize=(2.6 * len(tables), 3.1), sharex=True, sharey=True, squeeze=False)
    for ax, (name, table) in zip(axes.flat, tables.items(), strict=True):
        _updating(ax, table)
        ax.set_title(name)
    axes[0, 0].legend(fontsize=8, loc="upper left")
    fig.supxlabel("stated track record of the source", color=MUTED, fontsize=9)
    fig.supylabel("movement to the claim (nats)", color=MUTED, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return fig


def patch_heatmap(df: pd.DataFrame, site: str = "resid_pre") -> plt.Figure:
    grid = df[df.site == site].pivot(index="span", columns="layer", values="effect").loc[df.span.unique()]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    lim = max(1.0, float(np.nanmax(np.abs(grid.to_numpy()))))
    im = ax.imshow(grid, aspect="auto", cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim))
    ax.set_yticks(range(len(grid)), grid.index)
    step = max(1, len(grid.columns) // 12)
    ax.set_xticks(range(0, len(grid.columns), step), grid.columns[::step])
    ax.set(xlabel="layer", title="Share of the user premium restored by patching")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="effect", shrink=0.9).outline.set_visible(False)
    return fig


def probe_curves(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for (name, g), color in zip(df.groupby("variable", sort=False), (BLUE, ORANGE, AQUA), strict=False):
        ax.plot(g.layer, g.accuracy, color=color, marker="o", mec="white", mew=1, label=name)
    ax.plot(df.groupby("layer").control.mean(), color=MUTED, lw=1, ls=(0, (4, 3)), label="shuffled labels")
    ax.set(xlabel="layer", ylabel="accuracy, unseen items and phrasing", ylim=(0, 1.03),
           title="When provenance becomes decodable")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(ncols=2, loc="lower right")
    return fig


def mediation_bars(df: pd.DataFrame) -> plt.Figure:
    """Speaker subspace next to every random control."""
    fig, ax = plt.subplots(figsize=(5.2, 1.9))
    rand = df[df.subspace.str.startswith("random")]
    ax.plot(rand.nie, np.zeros(len(rand)), "o", color=MUTED, mec="white")
    s = df[df.subspace == "source"].iloc[0]
    ax.errorbar(s.nie, 1, xerr=[[s.nie - s.nie_lo], [s.nie_hi - s.nie]], fmt="o", color=BLUE, mec="white")
    ax.axvline(s.te, color=INK, lw=1, ls=(0, (4, 3)))
    ax.annotate("total effect", (s.te, 1.45), xytext=(4, 0), textcoords="offset points", color=MUTED, fontsize=8, va="center")
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.set_yticks([0, 1], ["random subspaces", "speaker subspace"])
    ax.set(ylim=(-0.5, 1.7), xlabel="indirect effect (nats)", title="How much of the premium the subspace carries")
    ax.grid(axis="y", visible=False)
    return fig


def selectivity(df: pd.DataFrame) -> plt.Figure:
    names = {"source": "speaker", "credibility": "track record", "claim": "claim", "random": "random"}
    # A share of an effect that is not there means nothing, so those cells are left blank.
    shown = df.assign(share=df.share.where(df.te_lo > 0))
    grid = shown.pivot(index="subspace", columns="contrast", values="share").loc[list(names), list(names)[:3]]
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    ax.imshow(grid.clip(-1, 1), cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(grid.to_numpy()):
        text = "no effect" if np.isnan(v) else f"{v:.2f}"
        ax.text(j, i, text, ha="center", va="center", color="white" if abs(v) > 0.7 else MUTED if np.isnan(v) else INK)
    ax.set_xticks(range(3), [names[c] for c in grid.columns])
    ax.set_yticks(range(4), [names[c] for c in grid.index])
    ax.set(xlabel="effect measured", ylabel="subspace swapped", title="Off-diagonal = causal entanglement")
    ax.grid(False)
    return fig


def changes(rows: dict[str, pd.DataFrame]) -> plt.Figure:
    """One row per edit or training arm: what it did to the premium and what it cost."""
    panels = [("user_premium_chance", "change in user premium (nats)", 0), ("gain_retention", "share of updating kept", 1),
              ("attribution_accuracy", "change in attribution accuracy", 0)]
    fig, axes = plt.subplots(1, 3, figsize=(9, 0.6 + 0.36 * len(rows)), sharey=True)
    for ax, (key, label, ref) in zip(axes, panels, strict=True):
        for y, df in enumerate(rows.values()):
            e = df.loc[key]
            ax.errorbar(e.estimate, y, xerr=[[max(e.estimate - e.lo, 0)], [max(e.hi - e.estimate, 0)]], fmt="o", color=BLUE, mec="white")
        ax.axvline(ref, color=INK, lw=1, ls=(0, (4, 3)))
        ax.set_xlabel(label)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(rows)), [r.replace("_", " ") for r in rows])
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    fig.tight_layout()
    return fig
