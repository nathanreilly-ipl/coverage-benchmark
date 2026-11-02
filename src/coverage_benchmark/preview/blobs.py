"""The blob style of the projection (preview.projection.style: blobs), also behind the coverage
sheet's diagrams: each category's reference rows as a wash of one colour whose opacity follows their
density in the plane, the synthetic rows on top in the same colours and shapes.

Categories that synthetic rows have take the palette's categorical slots in vocabulary order (at
most eight, each with its own marker shape); every other reference row (other categories, n/a) is
one grey wash underneath. A pixel's opacity in a category's wash is `opacity` times the category's
density there over its densest point (a 2D KDE of its rows), and a line in its colour marks half
that peak, so overlapping categories stay apart. Without categories the reference is one grey wash.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from ..categories import NA
from . import style

SLOTS = [("#2a78d6", "D"), ("#eb6834", "o"), ("#1baf7a", "s"), ("#eda100", "^"),     # light-surface categorical
         ("#e87ba4", "v"), ("#008300", "P"), ("#6250d6", "X"), ("#e34948", "h")]     # slots, fixed order
OTHER = "#9a9890"
DARK = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"]   # the same slots,
                                                                                               # dark-surface steps
KDE_ROWS = 3000                                              # rows per wash fitted by the KDE (seeded sample)


def vocabulary(report: dict) -> list[str] | None:
    """The shared vocabulary's order, from the categories file the run recorded."""
    from ..categories import load
    for side in ("synthetic", "reference"):
        f = report.get(side, {}).get("provenance", {}).get("categories", {}).get("file")
        if f and Path(f).exists():
            return load(Path(f)).names
    return None


def styles(syn_cats, vocab: list[str] | None) -> dict[str, tuple[str, str]]:
    """{category: (colour, marker)} for the synthetic rows' categories, in vocabulary order."""
    present = {c for c in syn_cats if c and c != NA}
    order = [c for c in (vocab or []) if c in present] + sorted(present - set(vocab or []))
    return {c: SLOTS[i] for i, c in enumerate(order[:len(SLOTS)])}


def _rgb(hex_: str) -> np.ndarray:
    return np.array([int(hex_[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def wash(yr: np.ndarray, ref_cats, sty: dict, extent, raster, opacity: float) -> tuple[np.ndarray, list]:
    """(RGBA image, rows from the bottom, of every wash composited: other rows first, then the
    categories from most reference rows to fewest, so small ones stay on top; [(colour, density over
    its peak)] per category, for the half-peak lines)."""
    from scipy.stats import gaussian_kde
    (x0, x1), (y0, y1) = extent
    gx, gy = np.meshgrid(np.linspace(x0, x1, raster[0]), np.linspace(y0, y1, raster[1]))
    grid = np.vstack([gx.ravel(), gy.ravel()])
    cats = np.asarray(["" if c is None else c for c in ref_cats], dtype=object) if ref_cats is not None else None
    layers = []
    if cats is None:
        layers.append((OTHER, np.ones(len(yr), dtype=bool)))
    else:
        layers.append((OTHER, ~np.isin(cats, list(sty))))
        counts = Counter(c for c in cats if c in sty)
        layers += [(sty[c][0], cats == c) for c, _ in counts.most_common()]
    rgb, a = np.zeros((raster[1], raster[0], 3)), np.zeros((raster[1], raster[0]))
    rng = np.random.default_rng(0)
    lines = []
    for n, (colour, rows) in enumerate(layers):
        pts = yr[rows]
        if len(pts) < 3:
            continue
        if len(pts) > KDE_ROWS:
            pts = pts[rng.choice(len(pts), KDE_ROWS, replace=False)]
        try:
            kde = gaussian_kde(pts.T)
        except np.linalg.LinAlgError:                         # rows on a line: no 2D density
            continue
        dens = kde(grid).reshape(gx.shape)
        t = dens / dens.max()
        if n and cats is not None:
            lines.append((colour, t))
        alpha = opacity * t
        rgb = _rgb(colour)[None, None] * alpha[..., None] + rgb * (1 - alpha[..., None])   # premultiplied "over"
        a = alpha + a * (1 - alpha)
    out = np.zeros((raster[1], raster[0], 4))
    out[..., :3] = np.where(a[..., None] > 0, rgb / np.maximum(a[..., None], 1e-9), 1.0)
    out[..., 3] = a
    return out, lines


def extent(*sets: np.ndarray, pad: float = 0.05):
    pts = np.vstack(sets)
    lo, hi = pts.min(0), pts.max(0)
    p = (hi - lo) * pad
    return (lo[0] - p[0], hi[0] + p[0]), (lo[1] - p[1], hi[1] + p[1])


def draw(ax, ys, yr, syn_cats, ref_cats, sty, ext, raster, opacity, marker_size, syn_alpha: float = 1.0,
         washed=None, line_width: float = 1.0):
    """The washes (or `washed`, wash()'s result, precomputed) and the synthetic rows, on `ax`.
    Returns wash()'s result."""
    washed = wash(yr, ref_cats, sty, ext, raster, opacity) if washed is None else washed
    img, lines = washed
    (x0, x1), (y0, y1) = ext
    ax.imshow(img, origin="lower", extent=(x0, x1, y0, y1), aspect="auto", interpolation="bilinear", zorder=0)
    if lines:
        gx, gy = np.linspace(x0, x1, img.shape[1]), np.linspace(y0, y1, img.shape[0])
        for colour, t in lines:
            ax.contour(gx, gy, t, levels=[0.5], colors=[colour], linewidths=line_width, zorder=1)
    cats = np.asarray(["" if c is None else c for c in syn_cats], dtype=object) if syn_cats is not None else None
    plain = np.ones(len(ys), dtype=bool) if cats is None else ~np.isin(cats, list(sty))
    ax.scatter(ys[plain, 0], ys[plain, 1], marker="D", s=marker_size * 0.8, color=style.SYNTHETIC, alpha=syn_alpha,
               edgecolors=style.SURFACE, linewidths=0.5, zorder=3)
    for c, (colour, marker) in sty.items():
        m = cats == c
        ax.scatter(ys[m, 0], ys[m, 1], marker=marker, s=marker_size, color=colour, alpha=syn_alpha,
                   edgecolors=style.INK, linewidths=0.6, zorder=3)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    return washed


def legend_handles(sty, syn_cats, ref_cats, opacity: float) -> list:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    sc = Counter(syn_cats or [])
    rc = Counter(ref_cats or [])
    handles = []
    for c, (colour, marker) in sty.items():
        handles.append(Line2D([], [], marker=marker, ls="", color=colour, markeredgecolor=style.INK, ms=6,
                              label=f"{c.replace('_', ' ')}: {sc[c]} synthetic, {rc[c]} reference (wash)"))
    n_other = sum(v for c, v in rc.items() if c not in sty) if ref_cats is not None else None
    if ref_cats is None:
        handles.append(Patch(facecolor=OTHER, alpha=opacity, label="reference rows (wash)"))
    elif n_other:
        handles.append(Patch(facecolor=OTHER, alpha=opacity, label=f"every other reference row ({n_other})"))
    n_plain = sum(v for c, v in sc.items() if c not in sty) if syn_cats is not None else None
    if syn_cats is None or n_plain:
        handles.append(Line2D([], [], marker="D", ls="", color=style.SYNTHETIC, ms=5,
                              label="synthetic rows" + (f" of other categories ({n_plain})" if syn_cats is not None else "")))
    return handles
