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


def coordinates(out, cfg: dict):
    """(synthetic xy, reference xy, reference rows drawn, axis labels, method name) under
    preview.projection; shared by the projection and the categories previews."""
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
    return Y[:len(out.syn.X)], Y[len(out.syn.X):], idx, axis_labels, method


def projection_map(out, cfg: dict, path: Path) -> Path:
    """projection.png in the style preview.projection.style names: blobs (category washes and the
    synthetic rows by category), margin (reference points coloured by coverage) or density (the
    reference as a black-to-red density field)."""
    return {"blobs": _blobs_map, "margin": _margin_map, "density": _density_map}[cfg["projection"]["style"]](out, cfg, path)


def _header(out, ys, n_shown, method):
    n_ref = len(out.ref.ids)
    shown = f"; {n_shown} of {n_ref} reference points shown" if n_shown < n_ref else ""
    syn_name, ref_name = Path(out.report["synthetic"]["dir"]).name, Path(out.report["reference"]["dir"]).name
    return f"{syn_name} ({len(ys)}) vs {ref_name} ({n_ref}): {method}", style.headline(out.report) + shown


def _blobs_map(out, cfg: dict, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from . import blobs
    p = cfg["projection"]
    ys, yr, idx, axis_labels, method = coordinates(out, cfg)
    syn_cats = out.syn.categories
    ref_cats = [out.ref.categories[i] for i in idx] if out.ref.categories is not None else None
    sty = blobs.styles(syn_cats or [], blobs.vocabulary(out.report))
    fig, ax = plt.subplots(figsize=(9.6, 7.6), dpi=cfg["figure"]["dpi"])
    fig.patch.set_facecolor(style.SURFACE)
    blobs.draw(ax, ys, yr, syn_cats, ref_cats, sty, blobs.extent(ys, yr), p["raster"], p["blobs"]["opacity"],
               p["marker_size"])
    style.chrome(ax, ticks=p["method"] == "pca")
    ax.grid(False)
    ax.set_xlabel(axis_labels[0], color=style.INK2)
    ax.set_ylabel(axis_labels[1], color=style.INK2)
    leg = ax.legend(handles=blobs.legend_handles(sty, syn_cats, ref_cats, p["blobs"]["opacity"]), frameon=True,
                    fontsize=8, loc="best", facecolor=style.SURFACE, edgecolor=style.GRID, framealpha=0.9)
    for t in leg.get_texts():
        t.set_color(style.INK)
    title, sub = _header(out, ys, len(idx), method)
    style.titles(fig, ax, title, sub + "\nwashes: each category's reference rows, opacity following their density "
                 "(line: half its peak); markers: synthetic rows, same colours")
    style.save(fig, path)
    plt.close(fig)
    return Path(path)


def _density_map(out, cfg: dict, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from scipy.stats import gaussian_kde

    from . import blobs
    p = cfg["projection"]
    ys, yr, idx, axis_labels, method = coordinates(out, cfg)
    (x0, x1), (y0, y1) = ext = blobs.extent(ys, yr)
    black, red = np.array([0.04, 0.04, 0.04]), np.array([0xe3, 0x49, 0x48]) / 255
    gx, gy = np.meshgrid(np.linspace(x0, x1, p["raster"][0]), np.linspace(y0, y1, p["raster"][1]))
    kde = gaussian_kde(yr.T)
    at_ref = np.sort(kde(yr.T))
    t = np.searchsorted(at_ref, kde(np.vstack([gx.ravel(), gy.ravel()])), side="right").reshape(gx.shape) / len(at_ref)
    fig, ax = plt.subplots(figsize=(9.6, 7.4), dpi=cfg["figure"]["dpi"])
    fig.patch.set_facecolor(style.SURFACE)
    image = (np.dstack([black[None, None] + t[..., None] * (red - black)[None, None], np.ones_like(t)]), [])
    sty = blobs.styles(out.syn.categories or [], blobs.vocabulary(out.report))
    dark = {c: (blobs.DARK[[s for s, _ in blobs.SLOTS].index(col)], m) for c, (col, m) in sty.items()}
    blobs.draw(ax, ys, yr, out.syn.categories, None, dark, ext, p["raster"], 1.0, p["marker_size"], washed=image)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(colors=style.MUTED, labelsize=8)
    ax.set_xlabel(axis_labels[0], color=style.INK2)
    ax.set_ylabel(axis_labels[1], color=style.INK2)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=LinearSegmentedColormap.from_list("d", [black, red])), ax=ax,
                      fraction=0.04, pad=0.02, ticks=[0, 1])
    cb.ax.set_yticklabels(["sparser than any\nreference row", "densest"])
    cb.set_label("reference density in this projection (rank)", color=style.INK2, fontsize=8)
    cb.ax.tick_params(colors=style.MUTED, labelsize=7.5)
    cb.outline.set_visible(False)
    handles = [h for h in blobs.legend_handles(dark, out.syn.categories, None, 1.0) if h.get_label() != "reference rows (wash)"]
    leg = ax.legend(handles=handles, frameon=True, fontsize=8, loc="upper left", facecolor="#1a1a19", edgecolor="none",
                    framealpha=0.85)
    for t_ in leg.get_texts():
        t_.set_color("#f0efec")
    title, sub = _header(out, ys, len(idx), method)
    style.titles(fig, ax, title, sub + "\nbackground: reference density (black none, red dense); markers: synthetic rows")
    style.save(fig, path)
    plt.close(fig)
    return Path(path)


def _margin_map(out, cfg: dict, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = cfg["projection"]
    n_ref = len(out.ref.ids)
    ys, yr, idx, axis_labels, method = coordinates(out, cfg)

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
