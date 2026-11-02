"""The coverage decision itself, with no projection: each reference point's k-NN radius (x)
against its distance to the nearest synthetic point (y). Points under y = x are covered; the
height above the line says whether a miss is a near miss or nowhere close.

With a random floor (run.metrics.random_floor), each reference point is also drawn against its
nearest random direction, as hollow circles: where a contentless set of the same size lands.
Synthetic points need to sit below that band to count for anything."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import style

FLOOR = style.MUTED   # hollow neutral rings: told apart from the filled, margin-coloured points by fill


def decision_plot(out, cfg: dict, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    d = cfg["decision"]
    x, y = out.radius, out.nearest_distance
    fy = out.floor_distance
    col = style.reference_colours(out.margin, out.covered, cfg)
    o = col.order
    fig, ax = plt.subplots(figsize=(8.4, 7.4), dpi=cfg["figure"]["dpi"])
    fig.patch.set_facecolor(style.SURFACE)
    if fy is not None:
        ax.scatter(x, fy, s=d["marker_size"] * 0.6, facecolors="none", edgecolors=FLOOR, linewidths=0.6, zorder=2)
    sc = ax.scatter(x[o], y[o], c=col.values[o], cmap=col.cmap, norm=col.norm, s=d["marker_size"],
                    edgecolors=style.SURFACE, linewidths=0.5, zorder=3)
    ys = np.concatenate([y, fy]) if fy is not None else y
    positive = np.concatenate([x[x > 0], ys[ys > 0]])
    if d["scale"] == "log":
        lo, hi = positive.min() / 1.15, positive.max() * 1.15
        ax.set_xscale("log")
        ax.set_yscale("log")
    else:
        lo, hi = 0.0, max(x.max(), ys.max()) * 1.05
    ax.plot([lo, hi], [lo, hi], color=style.INK2, linewidth=1.0, zorder=2.5)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    style.chrome(ax)
    k = out.report["k"]
    ax.set_xlabel(f"radius: distance to the {k}th nearest other reference point", color=style.INK2)
    ax.set_ylabel("distance to the nearest synthetic point (or random direction)", color=style.INK2)
    # region labels in the two corners the diagonal leaves empty: near the origin above the line
    # (a reference point there would need a tiny radius) and bottom right below it
    n_cov = int(out.covered.sum())
    by_floor = f"\nby random directions: {int(out.floor_covered.sum())}" if fy is not None else ""
    ax.text(0.04, 0.34, f"above the line:\nnot covered ({len(x) - n_cov})", transform=ax.transAxes, ha="left",
            va="center", fontsize=9, color=style.INK)
    ax.text(0.96, 0.05, f"below the line:\ncovered ({n_cov}){by_floor}", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=9, color=style.INK)
    if fy is not None:
        n_floor = out.report["floor"]["n"]
        handles = [Line2D([], [], marker="o", ls="", color=style.MIDPOINT, ms=6,
                          label="reference point vs its nearest synthetic point (filled, coloured by margin)"),
                   Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=FLOOR, ms=5,
                          label=f"reference point vs its nearest of {n_floor} random directions (hollow: the floor)")]
        leg = ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.0, -0.09))
        for t in leg.get_texts():
            t.set_color(style.INK)
    if cfg["colour"]["by"] == "margin":
        style.margin_colourbar(fig, ax, sc, col)
    syn_name, ref_name = Path(out.report["synthetic"]["dir"]).name, Path(out.report["reference"]["dir"]).name
    med = float(np.median(out.margin))
    style.titles(fig, ax, f"{syn_name} vs {ref_name}: the coverage decision per reference point",
                 style.headline(out.report) + f"\nmedian margin {med:.2f}; a point is covered when it lies under y = x")
    style.save(fig, path)
    plt.close(fig)
    return Path(path)
