"""2D map of both sets: UMAP (keeps local neighbourhoods, under any metric) or PCA (linear,
Euclidean). Either way a reading aid: distances between clusters and the overall layout carry
little meaning, and no 2D map reproduces the embedding's neighbourhoods exactly."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import style


def _pca(X: np.ndarray, fit: np.ndarray, components: list[int], fit_name: str) -> tuple[np.ndarray, list[str]]:
    """Fit on the rows `fit` selects, project every row onto the chosen components (numbered
    from 1); axis labels give each component's share of the fitted rows' variance."""
    F = X[fit]
    mu = F.mean(axis=0)
    _, S, Vt = np.linalg.svd(F - mu, full_matrices=False)
    if max(components) > len(S):
        raise ValueError(f"preview.projection.pca.components {components}: only {len(S)} components")
    ratio = S ** 2 / max(float((S ** 2).sum()), 1e-12)
    idx = [c - 1 for c in components]
    of = "" if fit_name == "pooled" else f" {fit_name}"
    return (X - mu) @ Vt[idx].T, [f"PC{c} ({100 * ratio[c - 1]:.0f}% of{of} variance)" for c in components]


def _umap(X: np.ndarray, p: dict, seed: int) -> tuple[np.ndarray, list[str]]:
    import warnings

    import umap
    u = p["umap"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                  # n_jobs is 1 with a fixed random_state
        Y = umap.UMAP(n_components=2, metric=u["metric"], n_neighbors=min(int(u["n_neighbors"]), len(X) - 1),
                      min_dist=float(u["min_dist"]), random_state=seed).fit_transform(X)
    return Y, ["UMAP 1", "UMAP 2"]


def projection_map(out, cfg: dict, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = cfg["projection"]
    rng = np.random.default_rng(p["seed"])
    n_ref = len(out.ref.ids)
    cap = p["max_reference_points"]
    idx = np.sort(rng.choice(n_ref, cap, replace=False)) if cap and cap < n_ref else np.arange(n_ref)
    X = np.vstack([out.syn.X, out.ref.X[idx]]).astype(np.float64)
    if p["method"] == "umap":
        Y, axis_labels = _umap(X, p, p["seed"])
        method = f"UMAP ({p['umap']['metric']}, {p['umap']['n_neighbors']} neighbours)"
    else:
        fit_on = p["pca"]["fit_on"]
        fit = np.ones(len(X), dtype=bool) if fit_on == "pooled" else np.arange(len(X)) >= len(out.syn.X)
        Y, axis_labels = _pca(X, fit, p["pca"]["components"], fit_on)
        method = f"PCA fitted on {'both sets' if fit_on == 'pooled' else 'the reference'}"
    ys, yr = Y[:len(out.syn.X)], Y[len(out.syn.X):]

    col = style.reference_colours(out.margin[idx], out.covered[idx], cfg)
    o = col.order
    fig, ax = plt.subplots(figsize=(9.2, 7.4), dpi=cfg["figure"]["dpi"])
    fig.patch.set_facecolor(style.SURFACE)
    sc = ax.scatter(yr[o, 0], yr[o, 1], c=col.values[o], cmap=col.cmap, norm=col.norm, s=p["marker_size"],
                    edgecolors=style.SURFACE, linewidths=0.5, zorder=2)
    ax.scatter(ys[:, 0], ys[:, 1], marker="D", color=style.SYNTHETIC, s=p["marker_size"] * 0.8,
               edgecolors=style.SURFACE, linewidths=0.6, zorder=3)
    style.chrome(ax, ticks=p["method"] == "pca")
    ax.set_xlabel(axis_labels[0], color=style.INK2)
    ax.set_ylabel(axis_labels[1], color=style.INK2)
    style.reference_legend(ax, cfg, len(ys), len(idx), int(out.covered[idx].sum()), ms=6)
    if cfg["colour"]["by"] == "margin":
        style.margin_colourbar(fig, ax, sc, col)
    shown = f"; {len(idx)} of {n_ref} reference points shown" if len(idx) < n_ref else ""
    syn_name, ref_name = Path(out.report["synthetic"]["dir"]).name, Path(out.report["reference"]["dir"]).name
    style.titles(fig, ax, f"{syn_name} ({len(ys)}) vs {ref_name} ({n_ref}): {method}",
                 style.headline(out.report) + shown)
    style.save(fig, path)
    plt.close(fig)
    return Path(path)
