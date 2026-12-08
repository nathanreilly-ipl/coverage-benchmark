"""Adaptation (run.adapt): the space a run measures in, its headline. Both sets' embeddings are
moved so that synthetic and reference rows differ by what they show, not by how they were made.

1. Centring (adapt.centre): subtract the reference rows' mean from every vector, then rescale to
   unit length, so cosine distance measures how an image differs from the typical reference image
   rather than a component every image shares. `auto` is the reference format's own choice: on for
   CLIP and SigLIP 2, whose embeddings sit in a narrow cone (a set at the reference mean otherwise
   covers most of the reference), off for DINOv2.
2. Room-type offsets (adapt.offsets): every shared category (run.categories) with at least
   min_synthetic synthetic rows and min_pool pool rows gets one offset, its average synthetic row
   minus its average pool row; the offsets, made orthonormal, are removed from every vector, so each
   such category's average synthetic and pool rows coincide.
3. Stripping (adapt.strip): a render-vs-photo logistic regression, with every (category, side) group
   carrying the same weight, on the synthetic rows and the pool rows of those categories; its
   direction is removed, and again, until its weights vanish or max_directions are gone. After the
   offsets it usually finds nothing; it matters for rows whose category got no offset.

The pool (adapt.pool) is a prepared directory the reference format reads, disjoint from the
reference: directions are fitted against it, never against the images being measured. Fitting
uses at most pool_per_category pool rows per category (a seeded sample).

Cross-fitting (adapt.folds): the synthetic rows are split into folds by category (rows sharing a
group, such as one scene's renders, in the same fold), and each fold is moved by directions fitted
without it, so no synthetic row is matched to the pool by its own
noise; the reference rows and the random floor are moved by the directions fitted on every
synthetic row. The check reports, per category with an offset, the gap between the held-out
synthetic rows' average and the pool rows' average (over the pool rows' spread), before and after,
beside the gap sampling alone gives at those counts.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .categories import NA
from .formats.base import EmbeddingSet, FormatError, RFormat

STOP = 1e-3          # stripping ends when the classifier's weights fall below this share of its first fit


def unit(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def remove(X: np.ndarray, D: np.ndarray) -> np.ndarray:
    """X without its components along the orthonormal rows of D."""
    return X - (X @ D.T) @ D if len(D) else X


def orthonormal(V: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Orthonormal rows spanning the rows of V, dropping the ones the others already span."""
    if not len(V):
        return V
    Q, R = np.linalg.qr(V.T)
    return Q[:, np.abs(np.diag(R)) > tol * max(1.0, np.abs(np.diag(R)).max())].T


def cell_weights(cs: np.ndarray, cp: np.ndarray) -> np.ndarray:
    """Sample weights: both sides the same total, and within a side every category the same share."""
    w = np.empty(len(cs) + len(cp))
    for off, cats in ((0, cs), (len(cs), cp)):
        ks = set(cats.tolist())
        for k in ks:
            m = np.flatnonzero(cats == k)
            w[off + m] = 1.0 / (len(ks) * len(m))
    return w * len(w) / w.sum()


def offsets(S: np.ndarray, cs: np.ndarray, P: np.ndarray, cp: np.ndarray, cats: list[str]) -> tuple[np.ndarray, list[str]]:
    """Orthonormal directions spanning each category's average-synthetic minus average-pool offset,
    for the categories with at least two rows on each side here."""
    used = [c for c in cats if (cs == c).sum() >= 2 and (cp == c).sum() >= 2]
    V = np.array([S[cs == c].mean(0) - P[cp == c].mean(0) for c in used]).reshape(len(used), S.shape[1])
    return orthonormal(V), used


def stripping(S: np.ndarray, cs: np.ndarray, P: np.ndarray, cp: np.ndarray, start: np.ndarray, max_directions: int):
    """`start` plus the directions of a weighted render-vs-photo logistic regression, removed one at
    a time until its weights vanish. Returns (directions, how many stripping added)."""
    from sklearn.linear_model import LogisticRegression, LogisticRegressionCV

    X = np.vstack([S, P])
    y = np.r_[np.ones(len(S)), np.zeros(len(P))]
    w = cell_weights(cs, cp)
    folds = int(min(5, len(S), len(P)))
    if folds < 2:
        return start, 0
    C = float(np.ravel(LogisticRegressionCV(Cs=[0.1, 1, 10, 100], cv=folds, max_iter=5000, scoring="accuracy",
                                            l1_ratios=(0.0,), use_legacy_attributes=False)
                       .fit(X, y, sample_weight=w).C_)[0])
    scale = np.linalg.norm(LogisticRegression(C=C, max_iter=5000).fit(X, y, sample_weight=w).coef_[0])
    B, Xp, added = start, remove(X, start), 0
    while added < max_directions and scale > 0:
        coef = LogisticRegression(C=C, max_iter=5000).fit(Xp, y, sample_weight=w).coef_[0]
        v = coef - B.T @ (B @ coef) if len(B) else coef
        n = np.linalg.norm(v)
        if n < STOP * scale:
            break
        v /= n
        B = np.vstack([B, v[None]]) if len(B) else v[None]
        Xp = Xp - np.outer(Xp @ v, v)
        added += 1
    return B, added


def fit(S, cs, P, cp, cats: list[str], a: dict) -> tuple[np.ndarray, dict]:
    """The directions for synthetic rows S against pool rows P (both already centred or not)."""
    D, used = (offsets(S, cs, P, cp, cats) if a["offsets"] and cats else (np.zeros((0, S.shape[1])), []))
    added = 0
    if a["strip"]:
        D, added = stripping(S, cs, P, cp, D, a["max_directions"])
    return D, {"offsets": used, "stripped": added}


def fold_ids(cats: np.ndarray, k: int, seed: int, groups: list[str] | None = None) -> np.ndarray:
    """A fold per row, dealt in turn within each category after a seeded shuffle; with `groups`
    (one per row, each within one category), whole groups are dealt, so a scene's renders share a fold."""
    rng = np.random.default_rng(seed)
    out = np.zeros(len(cats), dtype=int)
    g = None if groups is None else np.asarray(groups, dtype=object)
    for c in sorted(set(cats.tolist()), key=str):
        if g is None:
            rows = rng.permutation(np.flatnonzero(cats == c))
            out[rows] = np.arange(len(rows)) % k
        else:
            units = list(dict.fromkeys(g[cats == c].tolist()))
            for n, u in enumerate(rng.permutation(len(units))):
                out[(cats == c) & (g == units[u])] = n % k
    return out


def _gap(S, P):
    """(distance between the two averages over P's spread, the same expected from sampling alone)."""
    var = lambda Z: float(((Z - Z.mean(0)) ** 2).sum(1).mean())  # noqa: E731
    spread = np.sqrt(var(P))
    return (float(np.linalg.norm(S.mean(0) - P.mean(0)) / spread),
            float(np.sqrt(var(S) / len(S) + var(P) / len(P)) / spread))


@dataclass
class Adapted:
    syn: EmbeddingSet
    ref: EmbeddingSet
    floor: Callable[[np.ndarray], np.ndarray]     # moves the random floor's set (random unit directions)
    info: dict
    variant: str


def _replace(e: EmbeddingSet, X: np.ndarray, transform: dict) -> EmbeddingSet:
    return EmbeddingSet(X.astype(np.float32), e.ids, e.labels, {**e.provenance, "adaptation": transform},
                        e.sources, e.categories, e.groups)


def _pool(pool: RFormat, ref: EmbeddingSet, table, kept_for: Callable, a: dict, log: Callable):
    """The pool rows to fit against: kept categories' rows, at most pool_per_category each."""
    items = pool.reference_items()
    if items is None:
        raise FormatError(f"{pool.name} cannot list its rows, so {pool.root} cannot be an adaptation pool")
    shared = {str(Path(p).resolve()) for p in (ref.sources or [])} & {str(Path(it.path).resolve()) for it in items}
    if shared:
        raise FormatError(f"the adaptation pool {pool.root} shares {len(shared)} images with the reference; "
                          "directions must be fitted on images the run does not measure")
    cats = np.asarray(table.map(pool.label_source, [it.label for it in items]) if table else [NA] * len(items), dtype=object)
    counts = Counter(cats.tolist())
    kept = kept_for(counts)
    rng = np.random.default_rng(a["seed"])
    cap = a["pool_per_category"]
    groups = kept if kept else sorted({c for c in counts if c != NA}) or [NA]
    chosen = []
    for c in groups:
        rows = np.flatnonzero(cats == c)
        chosen += list(rng.choice(rows, cap, replace=False)) if cap and len(rows) > cap else list(rows)
    ids = {items[i].id for i in chosen}
    log(f"  pool {pool.root}: embedding {len(ids)} of {len(items)} rows ({', '.join(f'{c} {min(counts[c], cap or counts[c])}' for c in groups)})")
    P = pool.embed_reference(ids=ids)
    P.categories = (table.map(pool.label_source, P.labels) if table else [NA] * len(P))
    return P, counts, kept


def build(r: RFormat, syn: EmbeddingSet, ref: EmbeddingSet, a: dict, make_pool: Callable[[], RFormat | None],
          table, log: Callable = print) -> Adapted | None:
    """The adapted sets (run.adapt settings `a`), or None when nothing applies. `make_pool()`
    constructs the reference format over adapt.pool (None without one); `table` is the shared
    categories (None without run.categories)."""
    centre = r.centre if a["centre"] == "auto" else bool(a["centre"])
    pool = make_pool() if (a["offsets"] or a["strip"]) else None
    if not centre and pool is None:
        return None
    mu = ref.X.astype(np.float64).mean(0) if centre else None
    prep = (lambda X: unit(X.astype(np.float64) - mu)) if centre else (lambda X: X.astype(np.float64))  # noqa: E731
    S, R = prep(syn.X), prep(ref.X)
    cs = np.asarray(syn.categories if syn.categories is not None else [NA] * len(syn), dtype=object)
    info = {"centre": {"on": centre, "setting": a["centre"], "mean_of": f"{len(ref)} reference rows" if centre else None}}
    D_all = np.zeros((0, S.shape[1]))
    S_out = S
    if pool is not None:
        syn_counts = Counter(cs.tolist())
        skipped = {}

        def kept_for(pool_counts):
            kept = []
            for c in (table.names if table else []):
                n_s, n_p = syn_counts.get(c, 0), pool_counts.get(c, 0)
                if n_s and (n_s < a["min_synthetic"] or n_p < a["min_pool"]):
                    skipped[c] = f"{n_s} synthetic, {n_p} pool rows (needs {a['min_synthetic']} and {a['min_pool']})"
                elif n_s:
                    kept.append(c)
            return kept
        P_set, pool_counts, kept = _pool(pool, ref, table, kept_for, a, log)
        P, cp = prep(P_set.X), np.asarray(P_set.categories, dtype=object)
        if a["offsets"] and not table:
            log("  offsets skipped: the run has no shared categories (run.categories)")
        D_all, fit_all = fit(S, cs, P, cp, kept, a)
        folds = []
        if a["folds"] >= 2 and len(S) >= a["folds"]:
            which = fold_ids(cs, a["folds"], a["seed"], syn.groups)
            S_out = np.empty_like(S)
            check = {c: {"n": 0, "gap": 0.0, "sampling": 0.0} for c in fit_all["offsets"]}
            for f in range(a["folds"]):
                held = which == f
                D_f, fit_f = fit(S[~held], cs[~held], P, cp, kept, a)
                S_out[held] = unit(remove(S[held], D_f))
                Pf = unit(remove(P, D_f))
                for c in check:
                    m = held & (cs == c)
                    if m.sum() >= 2:
                        g, s = _gap(S_out[m], Pf[cp == c])
                        n = int(m.sum())
                        check[c]["n"] += n
                        check[c]["gap"] += n * g
                        check[c]["sampling"] += n * s
                folds.append({"fold": f, "synthetic_rows": int(held.sum()), "directions": len(D_f), **fit_f})
            after = {c: {"gap": v["gap"] / v["n"], "sampling": v["sampling"] / v["n"]} for c, v in check.items() if v["n"]}
        else:
            S_out = unit(remove(S, D_all))
            after = {c: dict(zip(("gap", "sampling"), _gap(S_out[cs == c], unit(remove(P, D_all))[cp == c])))
                     for c in fit_all["offsets"]}
        before = {c: dict(zip(("gap", "sampling"), _gap(S[cs == c], P[cp == c]))) for c in fit_all["offsets"]}
        unmapped = Counter(lab for lab, c in zip(syn.labels, cs) if c == NA)
        info["pool"] = {"dir": str(pool.root), "rows_used": len(P_set),
                        "rows_by_category": {c: int(v) for c, v in sorted(pool_counts.items(), key=lambda x: str(x[0]))}}
        info["offsets"] = {"enabled": a["offsets"], "categories": {c: {"synthetic": int(syn_counts[c]),
                                                                        "pool": int(pool_counts[c])} for c in kept},
                           "skipped": skipped, "unmapped_synthetic_labels": {str(k): v for k, v in unmapped.most_common()}}
        info["strip"] = {"enabled": a["strip"], "max_directions": a["max_directions"]}
        info["directions"] = {"all_rows": {"directions": len(D_all), **fit_all}, "folds": folds,
                              "cross_fitted": bool(folds)}
        info["check"] = {"note": ("per category with an offset: distance between the average synthetic and "
                                  "pool rows over the pool rows' spread; sampling = that distance expected "
                                  "from sampling alone at these counts; after is held out when cross-fitted"),
                         "before": before, "after": after}
    R_out = unit(remove(R, D_all))
    transform = {"centre": centre, "directions": len(D_all), "cross_fitted": bool(info.get("directions", {}).get("cross_fitted"))}
    parts = (["centred"] if centre else []) + (
        [f"offsets for {', '.join(c.replace('_', ' ') for c in info['offsets']['categories']) or 'no category'}",
         f"{info['directions']['all_rows']['stripped']} stripped direction(s)"] if pool is not None else [])
    folds_note = f" ({a['folds']} folds)" if info.get("directions", {}).get("cross_fitted") else ""
    variant = "adapted: " + "; ".join(parts) + folds_note
    log(f"adaptation: {variant}")
    return Adapted(_replace(syn, S_out, transform), _replace(ref, R_out, transform),
                   lambda X: unit(remove(X.astype(np.float64), D_all)).astype(np.float32), info, variant)
