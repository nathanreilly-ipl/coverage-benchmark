"""Like-with-like metrics over shared categories (categories.py): both sets' rows carry a shared
category, or n/a.

Per category c:
  coverage   k-NN coverage of the reference rows of c by the synthetic rows of c alone, at matched
             sample sizes and with its ceiling (knn.matched), when both sides hold more than k rows
  floor      the same coverage for as many random-floor points as c has synthetic rows (when given)
  agreement  share of synthetic rows of c whose nearest mapped reference row (category not n/a) is
             also of c, against `base_rate`, the share of mapped reference rows that are of c (what
             a nearest neighbour drawn at random would score)
"""

from __future__ import annotations

import numpy as np

from ..categories import NA
from . import knn


def per_category(ref: np.ndarray, syn: np.ndarray, ref_cat, syn_cat, dist, m: dict, null: np.ndarray | None = None) -> dict:
    """`m`: the run.metrics settings (k, repeats, seed, chunk). `null`: the random floor's set
    (at least as many rows as `syn`); a category's floor uses as many of its rows as it has
    synthetic rows."""
    ref_cat, syn_cat = np.asarray(ref_cat, dtype=object), np.asarray(syn_cat, dtype=object)
    mapped_ref = np.flatnonzero(ref_cat != NA)
    mapped_syn = np.flatnonzero(syn_cat != NA)
    nearest_cat = np.array([], dtype=object)
    if len(mapped_ref) and len(mapped_syn):
        nearest = np.concatenate([np.asarray(dist(syn[mapped_syn[s:s + m["chunk"]]], ref[mapped_ref])).argmin(axis=1)
                                  for s in range(0, len(mapped_syn), m["chunk"])])
        nearest_cat = ref_cat[mapped_ref][nearest]
    agree = dict(zip(mapped_syn.tolist(), (nearest_cat == syn_cat[mapped_syn]).tolist()))
    present = [c for c in dict.fromkeys(list(ref_cat) + list(syn_cat)) if c != NA]
    out = {}
    for c in sorted(present):
        si, ri = np.flatnonzero(syn_cat == c), np.flatnonzero(ref_cat == c)
        entry = {"n_synthetic": int(len(si)), "n_reference": int(len(ri)),
                 "base_rate": float(len(ri) / len(mapped_ref)) if len(mapped_ref) else None,
                 "agreement": float(np.mean([agree[i] for i in si])) if len(si) and len(mapped_ref) else None,
                 "coverage": None, "ceiling": None, "floor": None}
        if len(si) > m["k"] and len(ri) > m["k"]:
            res = knn.matched(ref[ri], syn[si], dist, m["k"], None, m["repeats"], m["seed"], chunk=m["chunk"])
            entry["coverage"] = res["metrics"]["coverage"]
            entry["ceiling"] = res["ceiling"]["coverage"] if res["ceiling"] else None
            entry["ref_sample"] = res["ref_sample"]
            if null is not None:
                entry["floor"] = knn.matched(ref[ri], null[:len(si)], dist, m["k"], None, m["repeats"], m["seed"],
                                             chunk=m["chunk"])["metrics"]["coverage"]
        else:
            entry["note"] = f"coverage needs more than k={m['k']} rows on both sides"
        out[c] = entry
    n_agree = [agree[i] for i in mapped_syn] if len(mapped_ref) else []
    return {"per_category": out,
            "agreement": float(np.mean(n_agree)) if n_agree else None,
            "n_synthetic_mapped": int(len(mapped_syn)), "n_reference_mapped": int(len(mapped_ref)),
            "n_synthetic_na": int(len(syn_cat) - len(mapped_syn)), "n_reference_na": int(len(ref_cat) - len(mapped_ref))}
