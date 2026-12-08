"""Shared look of the preview figures: palette tokens, the margin colour scale, axes chrome.

Reference points use a diverging scale (blue covered, red not covered) around a neutral gray at
margin 1. The gray is darker than the palette's diverging midpoint so points on the boundary stay
visible on the light surface. Synthetic points are dark ink diamonds, told apart by shape as well.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SURFACE, INK, INK2, MUTED, GRID, BASELINE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COVERED, MIDPOINT, MISSED = "#2a78d6", "#aeada5", "#e34948"
SYNTHETIC = INK


def font_path(bold: bool = False) -> str:
    from matplotlib import font_manager
    return font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))


@dataclass
class Colours:
    values: np.ndarray            # scatter's c=
    cmap: object
    norm: object | None
    order: np.ndarray             # draw order: covered last, so the few covered points sit on top
    lo: float = 0.0               # margin scale limits (colour.by = margin)
    hi: float = 0.0


def margin_limits(margin: np.ndarray, setting) -> tuple[float, float]:
    """`setting` is [lo, hi], or 'auto': each arm spans its own side of 1 in the data (the 2nd
    percentile of the covered margins, the 98th of the rest), so a gradient shows on both sides
    however few points one side holds."""
    if setting != "auto":
        return float(setting[0]), float(setting[1])
    finite = margin[np.isfinite(margin) & (margin > 0)]
    below, above = finite[finite < 1], finite[finite > 1]
    lo = min(float(np.percentile(below, 2)), 0.95) if len(below) else 0.5
    hi = max(float(np.percentile(above, 98)), 1.05) if len(above) else 2.0
    return lo, hi


def reference_colours(margin: np.ndarray, covered: np.ndarray, cfg: dict) -> Colours:
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm
    if cfg["colour"]["by"] == "covered":
        return Colours(covered.astype(float), ListedColormap([MISSED, COVERED]), None, np.argsort(covered, kind="stable"))
    lo, hi = margin_limits(margin, cfg["colour"]["margin_range"])
    logm = np.log(np.clip(margin, lo, hi))
    cmap = LinearSegmentedColormap.from_list("margin", [COVERED, MIDPOINT, MISSED])
    norm = TwoSlopeNorm(vmin=np.log(lo), vcenter=0.0, vmax=np.log(hi))
    return Colours(logm, cmap, norm, np.argsort(-logm, kind="stable"), lo, hi)


def margin_colourbar(fig, ax, mappable, colours: Colours) -> None:
    lo, hi = colours.lo, colours.hi
    inner = [t for t in (0.5, 0.67, 0.8, 0.9, 1.25, 1.5, 2.0, 3.0) if lo * 1.08 < t < hi / 1.08 and abs(np.log(t)) > 0.05]
    ticks = sorted({lo, 1.0, hi, *inner})
    cb = fig.colorbar(mappable, ax=ax, fraction=0.04, pad=0.02, ticks=np.log(ticks), extend="both")
    cb.ax.set_yticklabels([f"{t:.2g}" for t in ticks])
    cb.set_label("margin = nearest synthetic / radius   (below 1: covered)", color=INK2, fontsize=8)
    cb.ax.tick_params(colors=MUTED, labelsize=7.5)
    cb.outline.set_visible(False)


def reference_legend(ax, cfg: dict, n_syn: int, n_ref: int, n_cov: int, ms: float) -> None:
    """Synthetic diamonds, then the reference: one neutral entry under margin colouring (the
    colourbar carries the colours), covered and not covered under binary colouring."""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="D", ls="", color=SYNTHETIC, ms=ms * 0.85, label=f"synthetic (n={n_syn})")]
    if cfg["colour"]["by"] == "covered":
        handles += [Line2D([], [], marker="o", ls="", color=COVERED, ms=ms, label=f"reference, covered (n={n_cov})"),
                    Line2D([], [], marker="o", ls="", color=MISSED, ms=ms, label=f"reference, not covered (n={n_ref - n_cov})")]
    else:
        handles.append(Line2D([], [], marker="o", ls="", color=MIDPOINT, ms=ms,
                              label=f"reference (n={n_ref}, {n_cov} covered), coloured by margin"))
    legend(ax, handles)


def chrome(ax, ticks: bool = True) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax.tick_params(colors=MUTED, labelsize=8)
    if not ticks:
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.tick_params(length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)


def legend(ax, handles) -> None:
    leg = ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="best")
    for t in leg.get_texts():
        t.set_color(INK)


def titles(fig, ax, title: str, subtitle: str) -> None:
    fig.suptitle(title, x=0.06, y=0.975, ha="left", fontsize=11, color=INK)
    ax.set_title(subtitle, loc="left", fontsize=8.5, color=INK2, pad=10)


def save(fig, path) -> None:
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.2)


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def decision_of(report: dict, side: str | None = None) -> dict:
    """The per-photo decision record of the run (or of its `side`, e.g. "floor"); runs from before
    run.metrics.decision used the full reference."""
    r = report[side] if side else report
    return r.get("decision") or {"rule": "full", "k": report["k"], "ref_sample": None,
                                 "n_ref": report["reference"]["n"], "coverage": r["full_reference"]["coverage"],
                                 "chance": None}


def decision_phrase(report: dict) -> str:
    """How each photo drawn was decided, for captions."""
    d = decision_of(report)
    if d["rule"] == "matched":
        return f"per photo, as a draw of {d['ref_sample']} decides it at even odds"
    return "on the full reference"


def radius_phrase(report: dict) -> str:
    d = decision_of(report)
    if d["rule"] == "matched" and d["k"] != report["k"]:
        return (f"distance to the {ordinal(d['k'])} nearest other reference point (the {ordinal(report['k'])} "
                f"in a draw of {d['ref_sample']}, scaled to {d['n_ref']})")
    return f"distance to the {ordinal(d['k'])} nearest other reference point"


def headline(report: dict) -> str:
    """The subtitle's coverage line, after the run's variant (a secondary output) when it has one."""
    m = report["matched"]
    cov = m["metrics"]["coverage"]
    ceil = f", ceiling {m['ceiling']['coverage']['mean']:.3f}" if m["ceiling"] else ""
    d = decision_of(report)
    variant = f"{report['variant']}\n" if report.get("variant") else ""
    fl = report.get("floor")
    floor = f", random floor {fl['matched']['coverage']['mean']:.3f}" if fl else ""
    full_floor = f" (floor {decision_of(report, 'floor')['coverage']:.3f})" if fl else ""
    kk = f", k'={d['k']}" if d["k"] != report["k"] else ""
    return (f"{variant}coverage at matched n={m['ref_sample']}: {cov['mean']:.3f} ± {cov['std']:.3f}{floor}{ceil}; "
            f"{decision_phrase(report)} (drawn here): {d['coverage']:.3f}{full_floor}  (k={report['k']}{kk})")
