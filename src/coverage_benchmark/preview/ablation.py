"""The ablation figure (coverage-bench ablate): for each ablated category, coverage of its own
reference rows at matched size by the full run, without the category's synthetic rows, and without as
many random synthetic rows (the control), labelled with the same rows' counts on the full reference;
beside it, the coverage each ablation takes from every reference category, so a category's own rows
can be told from the rest."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..categories import NA
from . import style

RUN, CONTROL, ABLATED = style.INK, style.MUTED, style.MISSED


def _name(c: str) -> str:
    return "other (no category)" if c == NA else c.replace("_", " ")


def ablation_plot(s: dict, cfg: dict, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D

    cats = list(s["ablations"])
    n_ref, run, run_m = s["reference_categories"], s["run_covered"], s["run_matched"]
    cols = [c for c in cats if c in n_ref] + [c for c in sorted(n_ref) if c not in cats and c != NA]
    cols += [NA] if NA in n_ref else []
    n = len(cats)
    fig, (ax, hx) = plt.subplots(2, 1, figsize=(10.4, 3.6 + 1.15 * n), dpi=cfg["figure"]["dpi"],
                                 gridspec_kw={"height_ratios": [0.55 * n + 0.2, 0.55 * n + 0.6], "hspace": 0.62})
    fig.patch.set_facecolor(style.SURFACE)
    y = np.arange(len(cats))[::-1]
    for yi, c in zip(y, cats, strict=True):
        a = s["ablations"][c]
        if c not in run_m:
            continue
        before, after = run_m[c], a["matched_by_category"][c]
        ax.plot([after, before], [yi, yi], color=style.BASELINE, linewidth=2, zorder=1, solid_capstyle="round")
        if a["control"]:
            ax.scatter([a["control"]["matched_by_category"][c]], [yi], s=80, facecolors="none", edgecolors=CONTROL,
                       linewidths=1.6, zorder=3)
        ax.scatter([before], [yi], s=64, color=RUN, edgecolors=style.SURFACE, linewidths=1.5, zorder=4)
        ax.scatter([after], [yi], s=64, color=ABLATED, edgecolors=style.SURFACE, linewidths=1.5, zorder=4)
        ax.text(1.03, yi, f"{before:.2f} → {after:.2f}   ({int(run.get(c, 0))} → {int(a['covered'].get(c, 0))} of "
                f"{n_ref[c]} rows on the full reference)", va="center", ha="left", fontsize=8, color=style.INK2,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(y, [_name(c) for c in cats], color=style.INK, fontsize=9)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.6, len(cats) - 0.4)
    style.chrome(ax)
    ax.grid(False, axis="y")
    ax.set_xlabel(f"coverage of the category's reference rows at matched n={s['ref_sample']}", color=style.INK2)
    ax.set_title("each category's own reference rows", loc="left", fontsize=9.5, color=style.INK, pad=8)
    handles = [Line2D([], [], marker="o", ls="", color=RUN, ms=7, label=f"full run ({s['n_synthetic']} synthetic rows)"),
               Line2D([], [], marker="o", ls="", color=ABLATED, ms=7, label="without the category's synthetic rows")]
    if s["controls"]:
        handles.append(Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=CONTROL, ms=7.5,
                              markeredgewidth=1.6, label=f"without as many random rows (mean of {s['controls']})"))
    leg = ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.0, -0.02),
                    handletextpad=0.3, borderaxespad=0)
    for t in leg.get_texts():
        t.set_color(style.INK)

    lost = np.array([[run_m[g] - s["ablations"][c]["matched_by_category"][g] for g in cols] for c in cats])
    cmap = LinearSegmentedColormap.from_list("lost", [style.SURFACE, style.MISSED])
    top = max(float(lost.max()), 1e-9)
    hx.imshow(np.clip(lost, 0, None), cmap=cmap, vmin=0, vmax=top, aspect="auto")
    for i in range(len(cats)):
        for j in range(len(cols)):
            v = lost[i, j]
            hx.text(j, i, f"{v:.2f}" if abs(v) >= 0.005 else "·", ha="center", va="center", fontsize=8.5,
                    color=style.INK if v < 0.6 * top else style.SURFACE,
                    fontweight="bold" if cats[i] == cols[j] else "normal")
    hx.set_xticks(range(len(cols)), [_name(g).replace(" (", "\n(") + f"\n{n_ref[g]} rows" for g in cols],
                  fontsize=8, color=style.INK)
    hx.set_yticks(range(len(cats)), [f"without {_name(c)}" for c in cats], fontsize=8.5, color=style.INK)
    hx.tick_params(length=0)
    for side in hx.spines.values():
        side.set_visible(False)
    hx.set_title("coverage each ablation takes, by reference category", loc="left", fontsize=9.5, color=style.INK, pad=8)

    rc = s["run_coverage"]
    sub = (f"{s['variant']}\n" if s.get("variant") else "") + (
        f"full run: coverage {rc['matched']:.3f} at matched n={s['ref_sample']}, {rc['full_reference']:.3f} on the full "
        "reference.\nEach ablation is measured in the run's own space, on the run's reference subsamples and radii.")
    fig.suptitle("Coverage without each synthetic category", x=0.02, y=0.995, ha="left", fontsize=11, color=style.INK)
    fig.text(0.02, 0.965, sub, ha="left", va="top", fontsize=8, color=style.INK2, wrap=True)
    fig.subplots_adjust(top=0.87, bottom=0.08, left=0.17, right=0.66)
    style.save(fig, path)
    plt.close(fig)
    return Path(path)
