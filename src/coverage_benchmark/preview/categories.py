"""Shared categories on the projection, one small multiple per category: that category's reference
rows (circles) and synthetic rows (darker diamonds) in one hue, every other row as gray context,
so each panel shows whether the two sets' rooms of a kind sit together. Panel titles carry the
category's like-with-like numbers from the report (metrics/categories.py). Settings:
preview.categories (columns, panel cap, marker size) and preview.projection (the coordinates)."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np

from ..categories import NA
from . import style
from .projection import coordinates

REFERENCE, SYNTHETIC, CONTEXT = style.COVERED, "#104281", "#d4d2ca"     # blue 450 and 650; light neutral


def _order(syn_cat, ref_cat) -> list[str]:
    """Categories in both sets first (most reference rows first), then reference only, then synthetic only."""
    s, r = Counter(c for c in syn_cat if c != NA), Counter(c for c in ref_cat if c != NA)
    both = sorted((c for c in r if c in s), key=lambda c: (-r[c], c))
    return both + sorted((c for c in r if c not in s), key=lambda c: (-r[c], c)) + sorted(c for c in s if c not in r)


def _numbers(entry: dict | None) -> str:
    if not entry:
        return ""
    parts = []
    if entry.get("coverage"):
        extra = [f"floor {entry['floor']['mean']:.2f}"] if entry.get("floor") else []
        extra += [f"ceiling {entry['ceiling']['mean']:.2f}"] if entry.get("ceiling") else []
        parts.append(f"coverage {entry['coverage']['mean']:.2f}" + (f" ({', '.join(extra)})" if extra else ""))
    if entry.get("agreement") is not None:
        parts.append(f"agreement {entry['agreement']:.2f} (base {entry['base_rate']:.2f})")
    return " · ".join(parts)


def category_panels(out, cfg: dict, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    c = cfg["categories"]
    ys, yr, idx, axis_labels, method = coordinates(out, cfg)
    syn_cat = np.asarray(out.syn.categories, dtype=object)
    ref_cat = np.asarray(out.ref.categories, dtype=object)[idx]
    cats = _order(syn_cat, ref_cat)
    dropped = cats[c["max_panels"]:]
    cats = cats[:c["max_panels"]] or ["(none mapped)"]
    cols = min(c["cols"], len(cats))
    rows = math.ceil(len(cats) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.7 * cols, 3.4 * rows + 1.1), dpi=cfg["figure"]["dpi"],
                             sharex=True, sharey=True, squeeze=False)
    fig.patch.set_facecolor(style.SURFACE)
    per = (out.report.get("categories") or {}).get("per_category", {})
    ms = c["marker_size"]
    for k, ax in enumerate(axes.ravel()):
        if k >= len(cats):
            ax.set_visible(False)
            continue
        cat = cats[k]
        r_in, s_in = ref_cat == cat, syn_cat == cat
        ax.scatter(*np.vstack([yr[~r_in], ys[~s_in]]).T, s=ms * 0.35, color=CONTEXT, linewidths=0, zorder=1)
        ax.scatter(*yr[r_in].T, s=ms, color=REFERENCE, edgecolors=style.SURFACE, linewidths=0.4, zorder=2)
        ax.scatter(*ys[s_in].T, s=ms * 1.1, marker="D", color=SYNTHETIC, edgecolors=style.SURFACE, linewidths=0.5, zorder=3)
        style.chrome(ax, ticks=False)
        ax.set_title(f"{cat}\nsynthetic {int(s_in.sum())} · reference {int(r_in.sum())}", loc="left", fontsize=9,
                     color=style.INK, pad=4)
        numbers = _numbers(per.get(cat))
        if numbers:
            ax.text(0.02, 0.02, numbers, transform=ax.transAxes, fontsize=6.8, color=style.INK2, va="bottom", ha="left")
    handles = [Line2D([], [], marker="o", ls="", color=REFERENCE, ms=6, label="reference rows of the panel's category"),
               Line2D([], [], marker="D", ls="", color=SYNTHETIC, ms=5, label="synthetic rows of the panel's category"),
               Line2D([], [], marker="o", ls="", color=CONTEXT, ms=4, label="every other row (incl. n/a)")]
    leg = fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    for t in leg.get_texts():
        t.set_color(style.INK)
    syn_name, ref_name = Path(out.report["synthetic"]["dir"]).name, Path(out.report["reference"]["dir"]).name
    n_na = (int((syn_cat == NA).sum()), int((ref_cat == NA).sum()))
    variant = f" [{out.report['variant']}]" if out.report.get("variant") else ""
    fig.suptitle(f"{syn_name} vs {ref_name}: shared categories on the {method}{variant}", x=0.01, ha="left",
                 fontsize=11, color=style.INK)
    note = (f"{axis_labels[0]} vs {axis_labels[1]}. n/a (context only): {n_na[0]} synthetic, {n_na[1]} reference rows. "
            "Coverage: the category's reference rows by its synthetic rows at matched n; agreement: share of its synthetic "
            "rows whose nearest mapped reference row is of the category.")
    if dropped:
        note += f" Not shown (panel cap): {', '.join(dropped)}."
    fig.text(0.01, 1 - 0.55 / fig.get_figheight(), note, fontsize=7.5, color=style.INK2, ha="left", va="top", wrap=True)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.7 / fig.get_figheight(), top=1 - 1.15 / fig.get_figheight(),
                        hspace=0.32, wspace=0.06)
    style.save(fig, path)
    plt.close(fig)
    return Path(path)
