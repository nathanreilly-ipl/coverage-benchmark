"""Training sets drawn with a smooth random field over the embedding, so designs are not tied to room types.

**Idea (2026-11-24).** Give every pool photo a draw probability that varies smoothly over the embedding,
like Perlin noise over a map: nearby photos are kept or dropped together, so two designs differ by whole
regions of the embedding, at a scale we choose.

**The field.** Perlin noise needs a low-dimensional grid, and a smooth random function taken directly in
the 768-dimensional space is nearly independent between a photo and its nearest neighbour at every length
scale (neighbours are almost as far apart as random pairs). So the field is made on the embedding's own
neighbour graph instead: start from independent noise per photo and average it over graph neighbours
`steps` times (a lazy random walk on the symmetric 15-nearest-neighbour graph, iterated DINOv2). `steps`
is the scale: 0 is no structure, 8 gives patches within room types, 150 gives regions the size of room types.

**The draw.** Standardise the field g, then keep the 15,000 photos with the largest beta * g + Gumbel noise
(sampling without replacement with weights exp(beta * g)). beta 1.5 thins regions gradually; beta 4 removes
the low regions almost entirely. The pool has 21,370 photos, so a design drops 30% of it.

**Designs (NOISE_SPEC).** 4 scales x 6 draws (3 at each beta), plus 2 uniform draws (steps 0) as the
control for which photos were drawn. Total, steps and seed as in every other run.

**Distance-weighted variant (2026-11-26, designs nw_NN).** The same starting noise, scales, contrasts and
draws, but a neighbour's share of each averaging step is weighted by exp(-cosine distance / sigma) instead
of being equal. sigma is set so that an edge of median length gets the share one neighbour has in the
unweighted walk: exp(-median edge distance / sigma) = 0.5 / median degree. Each photo's weights are then
rescaled to total 0.5, as in the unweighted walk. Without that rescaling a photo whose neighbours are all
far barely changes per step and keeps its starting noise (10% of photos would move by under 0.08 per step),
and the field comes out rough: neighbour correlation 0.2 to 0.4 instead of 0.9.

.venv/bin/python src/image-proxy/noise_designs.py make [nw]      # once: noise_designs.json, noise_members.npz, fields
.venv/bin/python src/image-proxy/noise_designs.py preview [nw]   # ROOT/report/img/noise_designs.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import data as D  # noqa: E402

META = HERE / "noise_designs.json"
MEMBERS = HERE / "noise_members.npz"                       # name -> bool [10 categories, N_POOL_MAX]
FIELDS = D.ROOT / "designs" / "noise_fields.npz"           # name -> standardised field [10, N_POOL_MAX]; "xy": 2-D map
KNN = 15
SCALES = (8, 20, 50, 150)
BETAS = (1.5, 4.0)
NOISE_SPEC = [(0, 0.0, d) for d in range(2)] + [(s, b, d) for s in SCALES for b in BETAS for d in range(3)]
VARIANTS = {            # prefix -> files and designs; "nw" is the distance-weighted walk, without new uniform draws
    "nz": {"weighted": False, "meta": META, "members": MEMBERS, "fields": FIELDS, "spec": NOISE_SPEC, "png": "noise_designs.png"},
    "nw": {"weighted": True, "meta": HERE / "noise_w_designs.json", "members": HERE / "noise_w_members.npz",
           "fields": D.ROOT / "designs" / "noise_w_fields.npz", "spec": NOISE_SPEC[2:], "png": "noise_w_designs.png"},
}


def pool_vectors() -> np.ndarray:
    import mix_predictor as P
    _, pool = P.vectors("dinov2_iter")
    return np.concatenate([pool[c] for c in D.TRAIN]).astype(np.float32)


def walk(X: np.ndarray, weighted: bool = False):
    """The lazy random-walk matrix of the symmetric KNN graph, each photo's nearest neighbour, and sigma
    (None for the unweighted walk)."""
    import scipy.sparse as sp
    N = len(X)
    cols = []
    for s in range(0, N, 2000):
        sim = X[s:s + 2000] @ X.T
        sim[np.arange(len(sim)), np.arange(s, s + len(sim))] = -9
        top = np.argpartition(-sim, KNN, 1)[:, :KNN]
        cols.append(top[np.arange(len(sim))[:, None], np.argsort(-np.take_along_axis(sim, top, 1), 1)])
    cols = np.concatenate(cols)
    A = sp.csr_matrix((np.ones(N * KNN, np.float32), (np.repeat(np.arange(N), KNN), cols.ravel())), shape=(N, N))
    A = ((A + A.T) > 0).astype(np.float32)
    sigma = None
    if weighted:
        A = A.tocoo()
        dist = np.clip(1.0 - np.einsum("ij,ij->i", X[A.row], X[A.col]), 1e-6, None).astype(np.float64)
        sigma = float(np.median(dist) / np.log(2 * np.median(np.bincount(A.row, minlength=N))))
        A = sp.csr_matrix((np.exp(-dist / sigma), (A.row, A.col)), shape=(N, N))
    P_ = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
    return (0.5 * (sp.identity(N, format="csr") + P_)).astype(np.float32).tocsr(), cols[:, 0], sigma


def make(prefix: str = "nz"):
    V = VARIANTS[prefix]
    assert not V["meta"].exists(), f"{V['meta'].name} exists: the designs are fixed"
    X = pool_vectors()
    N = len(X)
    cat = np.repeat(np.arange(len(D.TRAIN)), D.N_POOL_MAX)
    W, nn, sigma = walk(X, V["weighted"])
    print("sigma", sigma)
    meta, members, fields = {}, {}, {}
    for i, (steps, beta, draw) in enumerate(V["spec"]):
        name = f"{prefix}_{i:02d}"
        rng = np.random.default_rng([20261124, steps, int(beta * 10), draw])
        g = rng.normal(size=N).astype(np.float32)
        for _ in range(steps):
            g = W @ g
        g = (g - g.mean()) / g.std()
        keep = np.zeros(N, bool)
        keep[np.argsort(-(beta * g + rng.gumbel(size=N)))[:D.SET_SIZE]] = True
        per = {c: int(keep[cat == k].sum()) for k, c in enumerate(D.TRAIN)}
        meta[name] = {"leave_out": [], "seed": 0, "noise": {"steps": steps, "beta": beta, "draw": draw, **({"sigma": round(sigma, 4)} if sigma else {})},
                      "per_category": per,
                      "between_room_types": round(float(np.var([g[cat == k].mean() for k in range(len(D.TRAIN))])), 3),
                      "neighbours_kept_together": round(float(np.corrcoef(keep, keep[nn])[0, 1]), 3)}
        members[name] = keep.reshape(len(D.TRAIN), D.N_POOL_MAX)
        fields[name] = g.reshape(len(D.TRAIN), D.N_POOL_MAX)
        print(name, meta[name]["noise"], "per room type", min(per.values()), "-", max(per.values()),
              "| between room types", meta[name]["between_room_types"], "| neighbours together", meta[name]["neighbours_kept_together"], flush=True)
    if FIELDS.exists():
        xy = np.load(FIELDS)["xy"]                             # one 2-D map for every variant
    else:
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
        xy = TSNE(2, init="pca", perplexity=40, random_state=0, n_jobs=16).fit_transform(PCA(50, random_state=0).fit_transform(X))
    V["fields"].parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(V["fields"], xy=xy.astype(np.float32), **fields)
    np.savez_compressed(V["members"], **members)
    V["meta"].write_text(json.dumps(meta, indent=1))


def preview(prefix: str = "nz"):
    V = VARIANTS[prefix]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
    BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#c9c8c2"
    meta = json.loads(V["meta"].read_text())
    F, M = np.load(V["fields"]), np.load(V["members"])
    key = lambda m: {k: m["noise"][k] for k in ("steps", "beta", "draw")}          # noqa: E731
    xy = F["xy"]
    cat = np.repeat(np.arange(len(D.TRAIN)), D.N_POOL_MAX)
    cmap = LinearSegmentedColormap.from_list("div", [ORANGE, "#dddcd6", BLUE])
    rows = [(f"{s} steps", next(n for n, m in meta.items() if key(m) == {"steps": s, "beta": 1.5, "draw": 0}),
             next(n for n, m in meta.items() if key(m) == {"steps": s, "beta": 4.0, "draw": 0})) for s in SCALES]
    if prefix == "nz":
        rows = [("uniform draw", "nz_00", None)] + rows
    fig, axs = plt.subplots(len(rows), 3, figsize=(13.5, 4.3 * len(rows)))
    for ax in axs.ravel():
        ax.set_facecolor(SURFACE)
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

    def centroids(ax):
        for k, c in enumerate(D.TRAIN):
            x, y = np.median(xy[cat == k], 0)
            ax.text(x, y, c.replace("_", " "), fontsize=8, color=INK, ha="center", va="center",
                    bbox={"boxstyle": "round,pad=0.15", "fc": SURFACE, "ec": "none", "alpha": 0.75})

    for r, (label, a, b) in enumerate(rows):
        ax = axs[r, 0]
        ax.scatter(xy[:, 0], xy[:, 1], c=F[a].ravel(), cmap=cmap, vmin=-2.5, vmax=2.5, s=1.2, linewidths=0)
        centroids(ax)
        ax.set_title(f"{label}: the field (blue = more likely kept)", fontsize=10, color=INK, loc="left")
        for ax, n in ((axs[r, 1], a), (axs[r, 2], b)):
            if n is None:
                continue
            keep = M[n].ravel()
            ax.scatter(xy[keep, 0], xy[keep, 1], color=GREY, s=1.0, linewidths=0)
            ax.scatter(xy[~keep, 0], xy[~keep, 1], color=ORANGE, s=1.6, linewidths=0)
            per = meta[n]["per_category"]
            beta = meta[n]["noise"]["beta"]
            ax.set_title(f"{n}{'' if not beta else f', contrast {beta:g}'}: dropped photos in orange\nper room type {min(per.values()):,} to {max(per.values()):,}",
                         fontsize=10, color=INK, loc="left")
    fig.suptitle(("Distance-weighted noise-field designs" if V["weighted"] else "Noise-field designs")
                 + " on a 2-D map of the training pool (21,370 photos, iterated DINOv2, t-SNE)", fontsize=12, color=INK2, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out = D.ROOT / "report" / "img" / V["png"]
    fig.savefig(out, dpi=110, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    {"make": make, "preview": preview}[sys.argv[1]](*sys.argv[2:3])
