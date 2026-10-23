"""Joint PCA of the synthetic and reference embeddings, as a reading aid (PCA is Euclidean; the
metrics use the reference format's own distance)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

SURFACE, INK, INK2, MUTED, GRID, BASELINE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SYNTHETIC, COVERED, MISSED = "#2a78d6", "#eb6834", BASELINE      # categorical slots 1, 2; context gray


def pca2(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Xc = X - X.mean(axis=0)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    ratio = S[:2] ** 2 / max(float((S ** 2).sum()), 1e-12)
    return U[:, :2] * S[:2], ratio


def plot_pca(syn: np.ndarray, ref: np.ndarray, covered: np.ndarray, title: str, subtitle: str, out: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scores, ratio = pca2(np.vstack([syn, ref]).astype(np.float64))
    s_sc, r_sc = scores[:len(syn)], scores[len(syn):]
    fig, ax = plt.subplots(figsize=(8.5, 7.2), dpi=140)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    mark = dict(s=18, edgecolors=SURFACE, linewidths=0.6)
    ax.scatter(*r_sc[~covered].T, color=MISSED, label=f"reference, not covered (n={int((~covered).sum())})", zorder=2, **mark)
    ax.scatter(*r_sc[covered].T, color=COVERED, label=f"reference, covered (n={int(covered.sum())})", zorder=3, **mark)
    ax.scatter(*s_sc.T, color=SYNTHETIC, label=f"synthetic (n={len(syn)})", zorder=4, **mark)
    ax.set_xlabel(f"PC1 ({100 * ratio[0]:.0f}% of variance)", color=INK2)
    ax.set_ylabel(f"PC2 ({100 * ratio[1]:.0f}% of variance)", color=INK2)
    ax.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    leg = ax.legend(frameon=False, fontsize=8.5, loc="best")
    for t in leg.get_texts():
        t.set_color(INK)
    fig.suptitle(title, x=0.07, ha="left", fontsize=11, color=INK)
    ax.set_title(subtitle, loc="left", fontsize=8.5, color=INK2)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.08, top=0.87)
    out = Path(out)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out
