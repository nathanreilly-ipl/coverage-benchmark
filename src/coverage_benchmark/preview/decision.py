"""The coverage decision itself, with no projection: each reference point's k-NN radius (x)
against its distance to the nearest synthetic point (y). Points under y = x are covered; the
height above the line says whether a miss is a near miss or nowhere close."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import style


def decision_plot(out, cfg: dict, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = cfg["decision"]
    x, y = out.radius, out.nearest_distance
    col = style.reference_colours(out.margin, out.covered, cfg)
    o = col.order
    fig, ax = plt.subplots(figsize=(8.4, 7.4), dpi=cfg["figure"]["dpi"])
    fig.patch.set_facecolor(style.SURFACE)
    sc = ax.scatter(x[o], y[o], c=col.values[o], cmap=col.cmap, norm=col.norm, s=d["marker_size"],
                    edgecolors=style.SURFACE, linewidths=0.5, zorder=3)
    positive = np.concatenate([x[x > 0], y[y > 0]])
    if d["scale"] == "log":
        lo, hi = positive.min() / 1.15, positive.max() * 1.15
        ax.set_xscale("log")
        ax.set_yscale("log")
    else:
        lo, hi = 0.0, max(x.max(), y.max()) * 1.05
    ax.plot([lo, hi], [lo, hi], color=style.INK2, linewidth=1.0, zorder=2)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    style.chrome(ax)
    k = out.report["k"]
    ax.set_xlabel(f"radius: distance to the {k}th nearest other reference point", color=style.INK2)
    ax.set_ylabel("distance to the nearest synthetic point", color=style.INK2)
    # region labels in the two corners the diagonal leaves empty: near the origin above the line
    # (a reference point there would need a tiny radius) and bottom right below it
    n_cov = int(out.covered.sum())
    ax.text(0.04, 0.34, f"above the line:\nnot covered ({len(x) - n_cov})", transform=ax.transAxes, ha="left",
            va="center", fontsize=9, color=style.INK)
    ax.text(0.96, 0.05, f"below the line:\ncovered ({n_cov})", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=9, color=style.INK)
    if cfg["colour"]["by"] == "margin":
        style.margin_colourbar(fig, ax, sc, col)
    syn_name, ref_name = Path(out.report["synthetic"]["dir"]).name, Path(out.report["reference"]["dir"]).name
    med = float(np.median(out.margin))
    style.titles(fig, ax, f"{syn_name} vs {ref_name}: the coverage decision per reference point",
                 style.headline(out.report) + f"\nmedian margin {med:.2f}; a point is covered when it lies under y = x")
    style.save(fig, path)
    plt.close(fig)
    return Path(path)
