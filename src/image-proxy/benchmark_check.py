"""Does the coverage benchmark's score predict the image proxy's leave-out effects?

**Ground truth (the proxy):** for the run that left category c out, each test photo's change minus its
mean change in the three full runs, in points. Positive means the photo lost gain when c was left out.

**Prediction (the benchmark):** the benchmark's own k-NN decision (coverage_benchmark.metrics.knn.decide,
k = 5, cosine distance), with the proxy's test photos as the reference set and a design's training
photos as the other set. A photo's predicted loss when c is left out is how much further its nearest
training photo gets:

- `d_dist`: nearest-training-photo distance without c, minus the same with the full set;
- `d_margin`: the same on the benchmark's margin (distance over the photo's k-NN radius);
- `uncovered`: 1 when the photo is covered by the full set and not without c;
- `share`: the share of the photo's SHARE_K nearest full-set training photos that are of category c.

A label-only baseline predicts 1 for photos of category c and 0 for the rest.

**Embeddings:** read from the benchmark's own cache (nothing is embedded or written there):
- `dinov2`: DINOv2-base CLS, unit length, as the benchmark embeds;
- `dinov2_iter`: the same with the learned direction of iteration round 1 removed (LEARNED), the
  embedding of the latest benchmark runs. Those runs also remove per-category synthetic-to-real offsets,
  which don't apply here: both sets are real photos;
- `clip`, `siglip`: the benchmark's other two embedders.

**Checks (fixed before looking at any result):**
1. Cells: over the 10 x 15 table (category left out x test category), the correlation between the
   proxy's mean effect and the benchmark's mean prediction: all cells, off-diagonal cells only, and
   the never-trained test categories only.
2. Photos: per leave-out run, the rank correlation between prediction and effect across test photos:
   all photos, the left-out category's own photos, and the other categories' photos. The ceiling is the
   square root of the effect's reliability across the two noise draws.

.venv/bin/python src/image-proxy/benchmark_check.py extract|analyse|report
Out: ROOT/benchmark_check/{emb_<name>.npz, results.json}; ROOT/report/benchmark_check.html and img/bc_*
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))                       # coverage_benchmark, read-only
import data as D  # noqa: E402
import designs as G  # noqa: E402

ROOT = Path("/mnt/data/nathan.reilly/image-proxy")
OUT = ROOT / "benchmark_check"
REPO = HERE.parents[1]
CACHE = Path.home() / ".cache" / "coverage-benchmark"
TAGS = {"dinov2": "dinov2-base@f9e44c81", "clip": "DFN5B-CLIP-ViT-H-14-378@01b771ed", "siglip": "siglip2-so400m-patch14-384@e8e48729"}
LEARNED = REPO / "runs/scene_corpus_center_best_vs_places365_indoor_s20_dinov2/iterations/places365/round_01/directions.npz"
K = 5
SHARE_K = 10
CATS = D.TRAIN + D.TEST_ONLY


def photos() -> list[dict]:
    """Every photo the proxy uses: id, path, category, role (test or pool) and its rank within the pool."""
    s = D.splits()
    out = []
    for c in CATS:
        out += [{**p, "cat": c, "role": "test", "rank": -1} for p in s[c]["test"]]
        out += [{**p, "cat": c, "role": "pool", "rank": i} for i, p in enumerate(s[c]["pool"])]
    return out


def _rel(key: str) -> str:
    """A cache key without its mount prefix: the dataset's path below places365/, size and mtime.
    The dataset directory now resolves to a different mount than when the cache was written, so the
    benchmark's full keys no longer match; the file's relative path, size and mtime still identify it."""
    return key.split("/places365/", 1)[1]


def extract():
    """Copy the proxy photos' vectors out of the benchmark's cache."""
    from coverage_benchmark.embedders.cache import EmbeddingCache, image_keys
    OUT.mkdir(parents=True, exist_ok=True)
    ph = photos()
    keys = [_rel(k) for k in image_keys([Path(p["path"]) for p in ph])]
    for name, tag in TAGS.items():
        stored = {}
        for ns in ("places365_train_indoor", "places365_val_indoor"):
            stored.update({_rel(k): v for k, v in EmbeddingCache(CACHE, tag, REPO / "data" / ns).load().items()})
        missing = [k for k in keys if k not in stored]
        print(f"{name}: {len(keys) - len(missing)} of {len(keys)} photos in the benchmark's cache", flush=True)
        if missing:
            raise SystemExit(f"{len(missing)} photos are not cached for {name}; embed them with the benchmark first")
        np.savez(OUT / f"emb_{name}.npz", X=np.stack([stored[k] for k in keys]).astype(np.float32),
                 ids=np.array([p["id"] for p in ph]))
        del stored


def unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def embedding(name: str) -> np.ndarray:
    if name == "dinov2_iter":
        X = np.load(OUT / "emb_dinov2.npz")["X"].astype(np.float64)
        L = np.load(LEARNED)["L"]
        return unit(X - (X @ L.T) @ L).astype(np.float32)
    return np.load(OUT / f"emb_{name}.npz")["X"]


def cosine(A, B):
    return 1.0 - A @ B.T


def proxy_effects():
    """effect[c] per test photo in points (all draws, and each draw alone), ids and categories."""
    base = np.load(ROOT / "scores" / "pretrained.npz")
    sc = lambda z, dr: np.log(z["hidden"][..., dr]).mean(axis=(1, 2, 3))          # noqa: E731
    draws = {"all": slice(None), "d0": slice(0, 1), "d1": slice(1, 2)}
    load = lambda r: np.load(ROOT / "scores" / f"{r}.npz")                         # noqa: E731
    full = [load(r) for r in G.DESIGNS if not G.DESIGNS[r]["leave_out"]]
    eff = {}
    for c in D.TRAIN:
        z = load(f"no_{c}_s0")
        eff[c] = {k: 100 * ((sc(z, dr) - sc(base, dr)) - np.mean([sc(f, dr) - sc(base, dr) for f in full], 0)) for k, dr in draws.items()}
    return eff, base["ids"], base["category"]


def analyse():
    from scipy.stats import pearsonr, spearmanr
    from coverage_benchmark.metrics import knn
    ph = photos()
    eff, ids, cat = proxy_effects()
    idx = {p["id"]: i for i, p in enumerate(ph) if p["role"] == "test"}
    t_rows = np.array([idx[i] for i in ids])                                       # test photos, in score order
    pool = [(i, p) for i, p in enumerate(ph) if p["role"] == "pool"]
    pool_cat = np.array([p["cat"] for _, p in pool])
    pool_rank = np.array([p["rank"] for _, p in pool])
    pool_rows = np.array([i for i, _ in pool])
    n_full, n_lo = D.per_category([]), D.per_category([D.TRAIN[0]])
    full_set = pool_rank < n_full
    is_cat = {c: cat == c for c in CATS}
    trained = np.isin(cat, D.TRAIN)

    # the proxy's table and the effect's reliability across draws
    E = np.array([[eff[c]["all"][is_cat[j]].mean() for j in CATS] for c in D.TRAIN])
    diag = np.eye(len(D.TRAIN), len(CATS), dtype=bool)
    rel = {}
    for c in D.TRAIN:
        r_all = spearmanr(eff[c]["d0"], eff[c]["d1"])[0]
        r_own = spearmanr(eff[c]["d0"][is_cat[c]], eff[c]["d1"][is_cat[c]])[0]
        rel[c] = {"all": 2 * r_all / (1 + r_all), "own": 2 * r_own / (1 + r_own)}
    out = {"cats": CATS, "train": D.TRAIN, "proxy_table": E.round(4).tolist(), "embeddings": {},
           "effect_reliability": {"all": float(np.mean([v["all"] for v in rel.values()])), "own": float(np.mean([v["own"] for v in rel.values()]))}}
    keep = {}
    for name in ("dinov2", "dinov2_iter", "clip", "siglip"):
        X = embedding(name)
        T, P = X[t_rows], X[pool_rows]
        dec_full = knn.decide(T, P[full_set], cosine, k=K, rule="full")
        Dfull = cosine(T, P[full_set])
        order = np.argsort(Dfull, axis=1)[:, :SHARE_K]
        nn_cat = pool_cat[full_set][order]                                          # test photo x SHARE_K
        preds = {c: {} for c in D.TRAIN}
        for c in D.TRAIN:
            lo_set = (pool_cat != c) & (pool_rank < n_lo)
            dec = knn.decide(T, P[lo_set], cosine, k=K, rule="full")
            preds[c] = {"d_dist": dec.nearest_distance - dec_full.nearest_distance,
                        "d_margin": dec.nearest_distance / dec.radius - dec_full.nearest_distance / dec_full.radius,
                        "uncovered": (dec_full.covered & ~dec.covered).astype(float),
                        "share": (nn_cat == c).mean(1),
                        "label": (cat == c).astype(float)}
        res = {"coverage_full": float(dec_full.covered.mean()), "predictors": {}}
        for pn in ("d_dist", "d_margin", "uncovered", "share", "label"):
            B = np.array([[preds[c][pn][is_cat[j]].mean() for j in CATS] for c in D.TRAIN])
            cells = {}
            for nm, m in (("all", np.ones_like(diag)), ("off_diagonal", ~diag), ("never_trained", np.tile(~np.isin(CATS, D.TRAIN), (len(D.TRAIN), 1)))):
                if B[m].std() == 0:
                    cells[nm] = {"pearson": None, "spearman": None}
                else:
                    cells[nm] = {"pearson": float(pearsonr(B[m], E[m])[0]), "spearman": float(spearmanr(B[m], E[m])[0])}
            ph_corr = {"all": [], "own": [], "others": [], "never_trained": []}
            for c in D.TRAIN:
                p, e = preds[c][pn], eff[c]["all"]
                for nm, m in (("all", np.ones(len(e), bool)), ("own", is_cat[c]), ("others", ~is_cat[c]), ("never_trained", ~trained)):
                    ph_corr[nm].append(float(spearmanr(p[m], e[m])[0]) if p[m].std() > 0 else float("nan"))
            res["predictors"][pn] = {"table": B.round(5).tolist(), "cells": cells,
                                     "photos": {k: float(np.nanmean(v)) for k, v in ph_corr.items()},
                                     "photos_by_run": ph_corr}
        out["embeddings"][name] = res
        keep[name] = (preds, dec_full, order, T, P[full_set])
        print(name, "coverage of test photos by the full training set: %.3f" % res["coverage_full"],
              "| d_dist cells:", res["predictors"]["d_dist"]["cells"], flush=True)
    out["ceiling"] = {k: float(np.sqrt(v)) for k, v in out["effect_reliability"].items()}
    (OUT / "results.json").write_text(json.dumps(out, indent=1))
    return out, keep, eff, ids, cat, ph, pool_rows, full_set


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "analyse"
    if cmd == "extract":
        extract()
    elif cmd == "analyse":
        analyse()


# ---------------------------------------------------------------------------------------------------
# Report: charts, an example sheet and a page (ROOT/report/benchmark_check.html)

def report():
    import html as H
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from scipy.stats import pearsonr
    from coverage_benchmark.metrics import knn
    SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
    out, keep, eff, ids, cat, ph, pool_rows, full_set = analyse()
    rep = ROOT / "report"
    img = rep / "img"
    img.mkdir(parents=True, exist_ok=True)
    MAIN, PRED = "dinov2_iter", "d_dist"
    E = np.array(out["proxy_table"])
    Bt = np.array(out["embeddings"][MAIN]["predictors"][PRED]["table"])
    nT = len(D.TRAIN)
    diag = np.eye(nT, len(CATS), dtype=bool)
    never = np.tile(~np.isin(CATS, D.TRAIN), (nT, 1))
    out["diagonal_pearson"] = {e: float(pearsonr(np.array(v["predictors"][PRED]["table"])[diag], E[diag])[0]) for e, v in out["embeddings"].items()}
    (OUT / "results.json").write_text(json.dumps(out, indent=1))

    # 1. the two tables side by side
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    for ax, M, title, fmt in ((axes[0], E, "Proxy: gain lost when the row's category is left out (points)", "{:+.2f}"),
                              (axes[1], 100 * Bt, "Benchmark: how much further the nearest training photo gets (cosine distance × 100)", "{:+.1f}")):
        v = np.abs(M).max()
        ax.imshow(M, cmap="RdBu_r", vmin=-v, vmax=v)
        ax.set_xticks(range(len(CATS)), [c.replace("_", " ") + ("" if c in D.TRAIN else " *") for c in CATS], fontsize=8, rotation=40, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(nT), [c.replace("_", " ") for c in D.TRAIN], fontsize=8)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=6.5, color=INK if abs(M[i, j]) < 0.6 * v else "white")
        ax.set_title(title, fontsize=9.5, color=INK)
    axes[0].set_ylabel("category left out", color=INK2)
    fig.tight_layout()
    fig.savefig(img / "bc_tables.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)

    # 2. cell scatter
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    groups = (("another trained category", ~diag & ~never, "#9a9a94"), ("a never-trained category", never, "#eb6834"), ("the left-out category itself", diag, "#2a78d6"))
    for name, m, col in groups:
        ax.scatter(100 * Bt[m], E[m], s=28, color=col, label=name, edgecolor=SURFACE, linewidth=0.8, zorder=3)
    for i, c in enumerate(D.TRAIN):
        for j, t in enumerate(CATS):
            if E[i, j] > 0.07 and not diag[i, j]:
                ax.annotate(f"{c.replace('_', ' ')} → {t.replace('_', ' ')}", (100 * Bt[i, j], E[i, j]), xytext=(6, 4), textcoords="offset points", fontsize=8, color=INK2)
            elif diag[i, j]:
                ax.annotate(c.replace("_", " "), (100 * Bt[i, j], E[i, j]), xytext=(6, -3), textcoords="offset points", fontsize=7.5, color=INK2)
    ax.set_xlabel("benchmark: increase in nearest-training-photo distance (cosine × 100)", color=INK2)
    ax.set_ylabel("proxy: gain lost (points)", color=INK2)
    ax.legend(fontsize=8, frameon=False, title="test photos are of", title_fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(img / "bc_scatter.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)

    # 3. by embedding
    names = {"dinov2": "DINOv2", "dinov2_iter": "DINOv2, iterated", "clip": "CLIP", "siglip": "SigLIP 2"}
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, linewidth=0.6, axis="y")
    ax.set_axisbelow(True)
    kinds = (("all", "all 150 cells", "#2a78d6"), ("off_diagonal", "off-diagonal cells", "#eb6834"), ("never_trained", "never-trained categories", "#1baf7a"))
    for k, (key, lab, col) in enumerate(kinds):
        vals = [out["embeddings"][e]["predictors"][PRED]["cells"][key]["pearson"] for e in names]
        xs = np.arange(len(names)) + (k - 1) * 0.26
        ax.bar(xs, vals, 0.24, color=col, label=lab)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.012, f"{v:.2f}", ha="center", fontsize=8, color=INK)
    lab_all = out["embeddings"]["dinov2"]["predictors"]["label"]["cells"]["all"]["pearson"]
    ax.axhline(lab_all, color=INK2, lw=1, ls="--")
    ax.text(len(names) - 0.55, lab_all + 0.012, f"labels only, all cells: {lab_all:.2f}", fontsize=8, color=INK2, ha="right")
    ax.set_xticks(range(len(names)), list(names.values()))
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("correlation with the proxy's table", color=INK2)
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    fig.tight_layout()
    fig.savefig(img / "bc_embeddings.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)

    # 4. examples: bedroom left out, hotel-room test photos the benchmark says lose the most
    X = embedding(MAIN)
    idx = {p["id"]: i for i, p in enumerate(ph) if p["role"] == "test"}
    t_rows = np.array([idx[i] for i in ids])
    pool = [(i, p) for i, p in enumerate(ph) if p["role"] == "pool"]
    pool_cat = np.array([p["cat"] for _, p in pool])
    pool_rank = np.array([p["rank"] for _, p in pool])
    prow = np.array([i for i, _ in pool])
    fs = np.where(pool_rank < D.per_category([]))[0]
    ls = np.where((pool_cat != "bedroom") & (pool_rank < D.per_category(["bedroom"])))[0]
    hot = np.where(cat == "hotel_room")[0]
    T = X[t_rows[hot]]
    Df, Dl = cosine(T, X[prow[fs]]), cosine(T, X[prow[ls]])
    jf, jl = Df.argmin(1), Dl.argmin(1)
    gap = Dl.min(1) - Df.min(1)
    top = np.argsort(-gap)[:6]

    def tile(path):
        im = Image.open(path).convert("RGB")
        w, h = im.size
        s = min(w, h)
        return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((224, 224), Image.LANCZOS)

    from PIL import ImageDraw
    sheet = Image.new("RGB", (224 * 3 + 16, (224 + 34) * len(top) + 22), "white")
    dr = ImageDraw.Draw(sheet)
    for x, t in zip((0, 232, 464), ("hotel-room test photo", "nearest training photo, full set", "nearest without bedrooms")):
        dr.text((x + 2, 4), t, fill="black")
    rows_html = []
    for r, k in enumerate(top):
        y = 22 + r * (224 + 34)
        a = ph[t_rows[hot[k]]]
        b = ph[prow[fs[jf[k]]]]
        c = ph[prow[ls[jl[k]]]]
        for x, p in zip((0, 232, 464), (a, b, c)):
            sheet.paste(tile(p["path"]), (x, y))
        e = eff["bedroom"]["all"][hot[k]]
        dr.text((2, y + 226), f"proxy: lost {e:+.2f} points", fill="black")
        dr.text((234, y + 226), f"{b['cat']}, distance {Df[k].min():.3f}", fill="black")
        dr.text((466, y + 226), f"{c['cat']}, distance {Dl[k].min():.3f}", fill="black")
        rows_html.append((e, b["cat"], c["cat"]))
    sheet.save(img / "bc_examples.jpg", quality=88)

    em = out["embeddings"]
    f = lambda x: "–" if x is None or x != x else f"{x:+.2f}"                       # noqa: E731
    cell_rows = "".join(
        f"<tr><td>{names[e]}</td>" + "".join(f"<td>{f(em[e]['predictors'][PRED]['cells'][k]['pearson'])}</td>" for k in ("all", "off_diagonal", "never_trained"))
        + f"<td>{f(out['diagonal_pearson'][e])}</td></tr>" for e in names)
    cell_rows += ("<tr><td>Labels only</td>" + f"<td>{f(em['dinov2']['predictors']['label']['cells']['all']['pearson'])}</td><td>–</td><td>–</td><td>–</td></tr>")
    pred_names = {"d_dist": "increase in nearest distance", "d_margin": "increase in margin (distance over radius)", "uncovered": "covered before, not after",
                  "share": f"share of the {SHARE_K} nearest training photos that are of the left-out category", "label": "labels only"}
    photo_rows = "".join(
        f"<tr><td>{pred_names[p]}</td>" + "".join(f"<td>{f(em[MAIN]['predictors'][p]['photos'][k])}</td>" for k in ("all", "own", "others")) + "</tr>"
        for p in pred_names)
    css = """body{font:15px/1.5 system-ui,sans-serif;max-width:1250px;margin:0 auto;padding:20px 16px;background:#fcfcfb;color:#0b0b0b}
h2{border-top:1px solid #e4e3de;padding-top:18px;margin-top:32px} img{max-width:100%;border-radius:4px}
table{border-collapse:collapse} td,th{padding:4px 9px;border-bottom:1px solid #e4e3de;font-size:13px;text-align:right}
td:first-child,th:first-child{text-align:left} p,li{color:#52514e;max-width:85ch}"""
    page = f"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Benchmark check</title><style>{css}</style></head><body>
<h1>Does the coverage benchmark predict the proxy's leave-out effects?</h1>
<p>Ground truth: the image proxy's step 1 table, how much gain each test category loses when a category is left out of training.
Prediction: the benchmark's own k-NN decision on the same photos, in its own embeddings. When a category is left out, a test
photo's nearest training photo gets further away; the prediction is by how much.</p>
<h2>Category by category</h2>
<img src="img/bc_tables.png"><img src="img/bc_scatter.png">
<table><tr><th>Embedding</th><th>all 150 cells</th><th>off-diagonal cells</th><th>never-trained categories</th><th>diagonal only</th></tr>{cell_rows}</table>
<p>Pearson correlation between the benchmark's table and the proxy's. Off-diagonal cells are where labels say nothing.</p>
<img src="img/bc_embeddings.png">
<h2>Photo by photo</h2>
<p>Rank correlation between prediction and effect across test photos, averaged over the 10 leave-out runs, in the
iterated DINOv2 embedding. The most any predictor could reach is about {out['ceiling']['own']:.2f}, because a single photo's
effect is noisy (its reliability across noise draws is {out['effect_reliability']['own']:.2f}).</p>
<table><tr><th>Predictor</th><th>all test photos</th><th>the left-out category's photos</th><th>other categories' photos</th></tr>{photo_rows}</table>
<h2>Why hotel rooms lose when bedrooms are left out</h2>
<p>The six hotel-room test photos whose nearest training photo moves furthest when bedrooms are removed.</p>
<img src="img/bc_examples.jpg">
</body></html>"""
    (rep / "benchmark_check.html").write_text(page)
    print(rep / "benchmark_check.html", "| diagonal:", {k: round(v, 2) for k, v in out["diagonal_pearson"].items()})


# ---------------------------------------------------------------------------------------------------
# Case A on the existing runs: does the loss depend on the training set through the neighbourhood in T?

def dose():
    """Dose-response of the proxy's leave-out effect against the benchmark's local quantities, a local
    predictor fitted on half the leave-out runs and tested on the rest, and whether absolute loss marks
    where data helps. Writes OUT/dose.json and ROOT/report/img/bc_dose.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import pearsonr, spearmanr
    eff, ids, cat = proxy_effects()
    base = np.load(ROOT / "scores" / "pretrained.npz")
    sc = lambda z: np.log(z["hidden"]).mean(axis=(1, 2, 3))                        # noqa: E731
    full = [np.load(ROOT / "scores" / f"{r}.npz") for r in G.DESIGNS if not G.DESIGNS[r]["leave_out"]]
    s0, sfull = sc(base), np.mean([sc(f) for f in full], 0)
    gain = -100 * (sfull - s0)
    ph = photos()
    X = embedding("dinov2_iter")
    idx = {p["id"]: i for i, p in enumerate(ph) if p["role"] == "test"}
    T = X[np.array([idx[i] for i in ids])]
    pool = [(i, p) for i, p in enumerate(ph) if p["role"] == "pool"]
    pc = np.array([p["cat"] for _, p in pool])
    pr = np.array([p["rank"] for _, p in pool])
    prow = np.array([i for i, _ in pool])
    fs = pr < D.per_category([])
    Dfull = cosine(T, X[prow[fs]])
    nn_cat = pc[fs][np.argsort(Dfull, 1)[:, :50]]
    xs, ys, s10, s50 = [], [], [], []
    for c in D.TRAIN:
        lo = (pc != c) & (pr < D.per_category([c]))
        xs.append(cosine(T, X[prow[lo]]).min(1) - Dfull.min(1))
        ys.append(eff[c]["all"])
        s10.append((nn_cat[:, :10] == c).mean(1))
        s50.append((nn_cat == c).mean(1))
    xs, ys, s10, s50 = map(np.concatenate, (xs, ys, s10, s50))
    by_share = [{"share": float(s), "n": int(np.isclose(s10, s).sum()), "effect": float(ys[np.isclose(s10, s)].mean()),
                 "se": float(ys[np.isclose(s10, s)].std() / np.sqrt(np.isclose(s10, s).sum()))} for s in np.unique(s10.round(1))]
    edges = [-1, 0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 1]
    by_dist = [{"from": a, "to": b, "n": int(((xs > a) & (xs <= b)).sum()), "effect": float(ys[(xs > a) & (xs <= b)].mean()),
                "se": float(ys[(xs > a) & (xs <= b)].std() / np.sqrt(((xs > a) & (xs <= b)).sum()))} for a, b in zip(edges[:-1], edges[1:])]
    n = len(ids)
    runs = np.repeat(np.arange(len(D.TRAIN)), n)
    fit = np.isin(runs, [0, 2, 4, 6, 8])
    A = np.c_[np.ones(len(xs)), s50, s10, np.clip(xs, 0, None)]
    pred = A @ np.linalg.lstsq(A[fit], ys[fit], rcond=None)[0]
    cats_rep = np.tile(cat, len(D.TRAIN))
    cp, ce = [], []
    for r in (1, 3, 5, 7, 9):
        for j in CATS:
            m = (runs == r) & (cats_rep == j)
            cp.append(pred[m].mean())
            ce.append(ys[m].mean())
    cl = [100 * sfull[cat == c].mean() for c in D.TRAIN]
    ce_own = [eff[c]["all"][cat == c].mean() for c in D.TRAIN]
    d10 = np.sort(Dfull, 1)[:, 9]
    out = {"by_share": by_share, "by_distance": by_dist,
           "held_out": {"cells_pearson": float(pearsonr(cp, ce)[0]), "photos_spearman": float(spearmanr(pred[~fit], ys[~fit])[0]),
                        "photos_pearson": float(pearsonr(pred[~fit], ys[~fit])[0])},
           "sizes_points": {"photo_loss_sd": float(100 * s0.std()), "photo_loss_sd_within_category": float(100 * np.mean([s0[cat == c].std() for c in CATS])),
                            "category_mean_loss_sd": float(100 * np.std([s0[cat == c].mean() for c in CATS])), "mean_gain": float(gain.mean()),
                            "own_effect_range": [float(min(ce_own)), float(max(ce_own))]},
           "absolute_loss_vs_effect": {"pearson": float(pearsonr(cl, ce_own)[0]), "spearman": float(spearmanr(cl, ce_own)[0]),
                                       "by_category": {c: {"loss_points": float(a), "effect": float(b)} for c, a, b in zip(D.TRAIN, cl, ce_own)}},
           "gain_vs": {"proximity_spearman": float(spearmanr(gain, -d10)[0]), "pretrained_loss_spearman": float(spearmanr(gain, s0)[0])}}
    (OUT / "dose.json").write_text(json.dumps(out, indent=1))
    SURFACE, INK2, GRID = "#fcfcfb", "#52514e", "#e4e3de"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax in axes:
        ax.set_facecolor(SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    ax = axes[0]
    ax.errorbar([b["share"] for b in by_share], [b["effect"] for b in by_share], yerr=[1.96 * b["se"] for b in by_share], fmt="o-", color="#2a78d6", lw=2, ms=5, capsize=3)
    ax.set_xlabel("share of a test photo's 10 nearest training photos that were left out", color=INK2)
    ax.set_ylabel("gain lost (points)", color=INK2)
    ax.set_title("More of a photo's neighbours removed, more gain lost", fontsize=10)
    ax = axes[1]
    ax.scatter(np.array(cl) - np.mean(cl), ce_own, s=36, color="#eb6834", zorder=3)
    for c, a, b in zip(D.TRAIN, cl, ce_own):
        ax.annotate(c.replace("_", " "), (a - np.mean(cl), b), xytext=(5, 3), textcoords="offset points", fontsize=8, color=INK2)
    ax.set_xlabel("category's absolute loss, relative to the average category (points)", color=INK2)
    ax.set_ylabel("gain lost when it is left out (points)", color=INK2)
    ax.set_title("Absolute loss does not mark where data helps", fontsize=10)
    fig.tight_layout()
    (ROOT / "report" / "img").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "report" / "img" / "bc_dose.png", dpi=130, facecolor=SURFACE)
    print(json.dumps({k: out[k] for k in ("held_out", "sizes_points", "gain_vs")}), out["absolute_loss_vs_effect"]["pearson"])


if __name__ == "__main__":
    {"report": report, "dose": dose}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
