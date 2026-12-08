"""Chart of the phase-0 selection: scenes per group and source, against what is available.

uv run python src/proxy-model/plot_selection.py   # reads selection/summary.json, writes selection/selection.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
SURFACE, INK, INK2, TRACK = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
SOURCE_COLOUR = {"scannetpp": "#2a78d6", "dl3dv": "#eb6834"}   # categorical slots 1 and 2
SCANNETPP_GB = 58.6   # measured from S3 listings of the selected files


def main():
    s = json.loads((HERE / "selection" / "summary.json").read_text())
    panels = {
        "scannetpp": (s["scannetpp"]["chosen_per_group"], s["scannetpp"]["available_per_group"],
                      f"ScanNet++ (indoor; S3)\n{s['scannetpp']['total']} scenes, {SCANNETPP_GB:.0f} GB to pull",
                      "chosen"),
        "dl3dv": (s["dl3dv"]["quota_per_group"], s["dl3dv"]["available_per_group"],
                  f"DL3DV-10K (all scene types; already on the cluster)\n{s['dl3dv']['total_quota']} scenes kept after the depth check, nothing to pull",
                  "to keep"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.75})
    for ax, (src, (chosen, avail, title, label)) in zip(axes, panels.items()):
        groups = sorted(chosen, key=lambda g: chosen[g])
        y = range(len(groups))
        ax.set_facecolor(SURFACE)
        ax.barh(y, [avail.get(g, 0) for g in groups], color=TRACK, height=0.62, label="available")
        ax.barh(y, [chosen[g] for g in groups], color=SOURCE_COLOUR[src], height=0.62, label=label)
        for i, g in enumerate(groups):
            ax.text(avail.get(g, 0) + max(avail.values()) * 0.015, i, f"{chosen[g]} of {avail.get(g, 0)}",
                    va="center", fontsize=8.5, color=INK2)
        ax.set_yticks(list(y), [g.replace("_", " ") for g in groups], fontsize=9.5, color=INK)
        ax.set_xlim(0, max(avail.values()) * 1.3)
        ax.tick_params(axis="x", colors=INK2, labelsize=9)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(TRACK)
        ax.grid(axis="x", color=TRACK, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("scenes", color=INK2, fontsize=9)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK2)
    fig.suptitle("Phase 0 reference selection (proof of concept): scenes per group, seeded",
                 x=0.02, y=1.04, ha="left", fontsize=13, color=INK)
    out = HERE / "selection" / "selection.png"
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
