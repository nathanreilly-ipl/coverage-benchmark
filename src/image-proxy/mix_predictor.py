"""Predict a training set's gaps from image embeddings alone, for any training set.

predictor.py predicted the effect of leaving one labelled category out. This version takes a training
set as a list of photos, so it applies to the mixed designs (and later to synthetic sets), and never
uses a category label.

**What it predicts:** a test photo's gap under a run (score minus the floor runs' mean score, points).

**Predictors,** each from the embeddings of the test photo x, the run's training photos S and the floor
runs' training photos F (the first 1,500 of each category's pool):

- `knn`: the benchmark's quantity. d_k(x, S) - d_k(x, F), the change in cosine distance to the k-th
  nearest training photo (k = 5). One fitted scale.
- `density`: n(x, S) = sum over training photos j of exp(-d(x, j) / tau), a soft count of the training
  photos near x. Prediction = a * [log(eps + n(x, F)) - log(eps + n(x, S))] + b. tau and eps are picked
  from small grids on the fitting runs, a and b by least squares.

**Tests (fixed before the mixed designs were scored):**
- fit on the mixed designs, test on step 1's leave-out runs (seed 0), and the other way round;
- reported on the test runs: correlation over cells (run x test category), over photos, and over the
  photos of the reduced or left-out categories only.

.venv/bin/python src/image-proxy/mix_predictor.py extract     # the extra pool photos' vectors, from the benchmark's cache
.venv/bin/python src/image-proxy/mix_predictor.py             # fit, test, write ROOT/predictor/mix_results.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import benchmark_check as B  # noqa: E402
import data as D  # noqa: E402
import designs as G  # noqa: E402
import mix_report as R  # noqa: E402
import score as S  # noqa: E402

OUT = B.ROOT / "predictor"
EMBEDDINGS = ("dinov2_iter", "dinov2", "clip", "siglip")
K = 5
TAUS = (0.02, 0.05, 0.1, 0.2)
EPSS = (0.01, 0.1, 1.0, 10.0)


def extract():
    """The extra pool photos' vectors, matched in the benchmark's cache as benchmark_check.extract() does."""
    from coverage_benchmark.embedders.cache import EmbeddingCache, image_keys
    extra = D.extra_pool()
    ph = [p for c in D.TRAIN for p in extra[c]]
    keys = [B._rel(k) for k in image_keys([Path(p["path"]) for p in ph])]
    for name, tag in B.TAGS.items():
        stored = {B._rel(k): v for k, v in EmbeddingCache(B.CACHE, tag, B.REPO / "data" / "places365_train_indoor").load().items()}
        missing = [k for k in keys if k not in stored]
        print(f"{name}: {len(keys) - len(missing)} of {len(keys)} extra photos in the benchmark's cache", flush=True)
        if missing:
            raise SystemExit(f"{len(missing)} photos are not cached for {name}")
        np.savez(B.OUT / f"emb_{name}_extra.npz", X=np.stack([stored[k] for k in keys]).astype(np.float32), ids=np.array([p["id"] for p in ph]))


def vectors(name: str):
    """Test vectors in score order, and each trained category's pool vectors in pool order (N_POOL_MAX rows)."""
    def load(suffix):
        if name == "dinov2_iter":
            X = np.load(B.OUT / f"emb_dinov2{suffix}.npz")["X"].astype(np.float64)
            L = np.load(B.LEARNED)["L"]
            return B.unit(X - (X @ L.T) @ L).astype(np.float32)
        return B.unit(np.load(B.OUT / f"emb_{name}{suffix}.npz")["X"].astype(np.float64)).astype(np.float32)
    X, Xe = load(""), load("_extra")
    ph = B.photos()
    row = {p["id"]: i for i, p in enumerate(ph)}
    ids = np.load(S.scores_dir("a") / "pretrained.npz")["ids"]
    T = X[[row[i] for i in ids]]
    n_extra = D.N_POOL_MAX - D.N_POOL
    pool = {}
    for k, c in enumerate(D.TRAIN):
        base = X[[i for i, p in enumerate(ph) if p["cat"] == c and p["role"] == "pool"]]
        pool[c] = np.concatenate([base, Xe[k * n_extra:(k + 1) * n_extra]])
        assert len(pool[c]) == D.N_POOL_MAX, (c, len(pool[c]))
    return T, pool


def members(run: str) -> dict:
    """{category: pool indices} of a run's training photos."""
    d = G.design(run)
    return {c: G.pool_indices(d, c) for c in D.TRAIN}


def features(T, pool, runs: list[str], dist: dict | None = None, taus=TAUS) -> dict:
    """Per run: knn [photo] and density [tau][photo] differences against the floor's training set.
    `dist` ({category: [test, pool] distances}) replaces the cosine distance of T and pool when given."""
    if dist is None:
        dist = {c: 1.0 - T @ pool[c].T for c in D.TRAIN}                           # [test, pool] per category
    kern = {t: {c: np.exp(-dist[c] / t) for c in D.TRAIN} for t in taus}

    def of(mem: dict):
        d = np.concatenate([dist[c][:, mem[c]] for c in D.TRAIN], 1)
        dk = np.partition(d, K - 1, 1)[:, K - 1]
        n = {t: sum(kern[t][c][:, mem[c]].sum(1) for c in D.TRAIN) for t in taus}
        return dk, n

    fk, fn = of({c: np.arange(D.per_category([])) for c in D.TRAIN})
    out = {}
    for r in runs:
        dk, n = of(members(r))
        out[r] = {"knn": dk - fk, "n": n, "n_floor": fn}
    return out


def gaps(runs: list[str], blocks: str) -> dict:
    floor = np.mean([R.scores(r, blocks) for r in R.FULL], 0)
    return {r: 100 * (R.scores(r, blocks) - floor) for r in runs}


def reduced(run: str) -> list[str]:
    d = G.design(run)
    return list(d["reduced"]) if "counts" in d else d["leave_out"]


def evaluate(pred: dict, gap: dict, cat: np.ndarray) -> dict:
    """Correlations of predicted with observed gaps over the given runs."""
    runs = list(pred)
    cp = [pred[r][cat == c].mean() for r in runs for c in R.CATS]
    co = [gap[r][cat == c].mean() for r in runs for c in R.CATS]
    p, o = np.concatenate([pred[r] for r in runs]), np.concatenate([gap[r] for r in runs])
    own = np.concatenate([np.isin(cat, reduced(r)) for r in runs])
    rank = lambda v: np.argsort(np.argsort(v))                                     # noqa: E731
    return {"cells": len(cp), "cells_r": float(np.corrcoef(cp, co)[0, 1]),
            "photos_r": float(np.corrcoef(p, o)[0, 1]), "photos_rank_r": float(np.corrcoef(rank(p), rank(o))[0, 1]),
            "own_photos_r": float(np.corrcoef(p[own], o[own])[0, 1])}


def fit_predict(feat: dict, gap: dict, fit: list[str], test: list[str]) -> dict:
    """{model: ({run: prediction}, fitted settings)} with every setting chosen on the fitting runs only."""
    y = np.concatenate([gap[r] for r in fit])

    def ls(x_fit, x_test):
        A = np.c_[x_fit, np.ones(len(x_fit))]
        w = np.linalg.lstsq(A, y, rcond=None)[0]
        return float(((A @ w - y) ** 2).mean()), w, {r: w[0] * x + w[1] for r, x in x_test.items()}

    out = {}
    mse, w, pred = ls(np.concatenate([feat[r]["knn"] for r in fit]), {r: feat[r]["knn"] for r in test})
    out["knn"] = (pred, {"scale": float(w[0]), "fit_mse": mse})
    best = None
    for t in feat[fit[0]]["n"]:
        for e in EPSS:
            x = lambda r: np.log(e + feat[r]["n_floor"][t]) - np.log(e + feat[r]["n"][t])     # noqa: E731, B023
            mse, w, pred = ls(np.concatenate([x(r) for r in fit]), {r: x(r) for r in test})
            if best is None or mse < best[0]:
                best = (mse, pred, {"tau": t, "eps": e, "scale": float(w[0]), "fit_mse": mse})
    out["density"] = (best[1], best[2])
    return out


def main():
    cat = np.load(S.scores_dir("a") / "pretrained.npz")["category"]
    blocks = "ab" if all((S.scores_dir("b") / f"{r}.npz").exists() for r in R.FULL) else "a"
    done = lambda r: R.scores(r, blocks) is not None                               # noqa: E731
    leave = [r for r in R.LEAVE.values() if done(r)]
    mix = [r for r in G.MIX if done(r)]
    gap = gaps(leave + mix, blocks)
    splits = {"fit on mixed designs, test on leave-outs": (mix, leave), "fit on leave-outs, test on mixed designs": (leave, mix)}
    if len(mix) < 4:                                                               # before the batch: the dose check's split
        splits = {"fit on 5 leave-outs, test on the other 5": (leave[0::2], leave[1::2])}
    res = {"blocks": blocks, "mixed_designs": len(mix), "results": {}}
    for name in EMBEDDINGS:
        T, pool = vectors(name)
        feat = features(T, pool, leave + mix)
        for split, (fit, test) in splits.items():
            for model, (pred, cfg) in fit_predict(feat, gap, fit, test).items():
                e = evaluate(pred, gap, cat)
                res["results"].setdefault(split, {})[f"{name} / {model}"] = {**e, **cfg}
                if name == EMBEDDINGS[0] and model == "density" and test is mix:
                    res["chart_cells"] = [{"run": r, "category": c, "predicted": float(pred[r][cat == c].mean()), "observed": float(gap[r][cat == c].mean()),
                                           "kind": "reduced" if c in reduced(r) else "full share" if c in D.TRAIN else "never trained"}
                                          for r in test for c in R.CATS]
                print(f"{split} | {name:11s} {model:8s} cells {e['cells_r']:.2f}  photos {e['photos_r']:.2f}  own photos {e['own_photos_r']:.2f}  {cfg}", flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / "mix_results.json").write_text(json.dumps(res, indent=1))
    if res.get("chart_cells"):
        chart(res["chart_cells"])


def chart(rows: list[dict]):
    """Observed against predicted cells of the mixed designs (first embedding, density, fitted on the leave-outs)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    R.axes(ax)
    for kind, col, label in (("full share", R.GREY, "a trained category at its full share"), ("never trained", R.AQUA, "a never-trained category"),
                             ("reduced", R.BLUE, "a reduced category")):
        sel = [x for x in rows if x["kind"] == kind]
        ax.scatter([x["predicted"] for x in sel], [x["observed"] for x in sel], s=20, color=col, alpha=0.8, linewidths=0, label=label)
    lim = [min(min(x["predicted"], x["observed"]) for x in rows) - 0.02, max(max(x["predicted"], x["observed"]) for x in rows) + 0.02]
    ax.plot(lim, lim, color=R.INK2, lw=0.8, ls="--")
    ax.set_xlabel("predicted from embeddings alone: change in the soft count\nof nearby training photos (points)", color=R.INK2)
    ax.set_ylabel("observed gap of the cell (points)", color=R.INK2)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(B.ROOT / "report" / "img" / "mix_predictor.png", dpi=130, facecolor=R.SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    extract() if sys.argv[1:] == ["extract"] else main()
