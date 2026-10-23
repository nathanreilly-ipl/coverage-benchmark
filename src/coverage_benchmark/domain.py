"""Domain directions: the render-vs-photo offset of an embedding space, estimated from
content-matched subsets, and its removal.

A synthetic and a reference set never show the same content, so the difference of their means
mixes the domain offset with content differences (which rooms each set holds). Estimating from rows
whose labels match on both sides cancels the content part: for each matched label c the offset is
mean(synthetic_c) - mean(reference_c), and the direction is the mean of those offsets, each label
weighted equally, at unit length. Removing it zeroes the mean offset, so further directions
(n_directions > 1) come from what differs between the labels' offsets: the leading singular vectors
of the per-label offsets once the first direction is out. They span at most one dimension per fit
label, so n_directions cannot exceed the number of fit labels.

Removal: x -> x - sum_d (x . d) d, renormalised to unit length so cosine distance still applies.

`evaluate` checks a direction on the labels it was fitted on and on held-out labels it never saw,
before and after removal:
  offset     the per-label synthetic - reference gap along the first direction (estimated on fit
             labels, so it must also be there on held-out ones for the direction to be the domain's)
  gap        the norm of the per-label mean difference
  cosine     mean synthetic-reference cosine within a label, against reference-reference
  render_nn  share of synthetic rows whose nearest neighbour, among the group's rows of both sets,
             is synthetic (1.0 = the sets are fully separated)
  category   share of synthetic rows whose nearest reference row, among reference rows of every
             matched label, carries the matching label: cross-domain content matching, which
             removal must not destroy (chance = 1 / number of labels)
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FORMAT = "coverage-benchmark-domain-directions-v1"


def _unit_rows(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def remove(X: np.ndarray, D: np.ndarray) -> np.ndarray:
    """X without its components along the (orthonormal) rows of D; not renormalised."""
    return X - (X @ D.T) @ D


def project_out(X: np.ndarray, D: np.ndarray) -> np.ndarray:
    """X without its components along D, rows back at unit length."""
    return _unit_rows(remove(np.asarray(X, dtype=np.float64), D)).astype(np.float32)


def _rows(labels, wanted: str) -> np.ndarray:
    return np.flatnonzero(np.asarray(labels, dtype=object) == wanted)


def _pairs(syn_labels, ref_labels, labels, label_map: dict) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(label, synthetic rows, reference rows) per label; every label must exist on both sides."""
    out = []
    for lab in labels:
        si, ri = _rows(syn_labels, lab), _rows(ref_labels, label_map.get(lab, lab))
        if not len(si) or not len(ri):
            raise ValueError(f"label {lab!r}: {len(si)} synthetic and {len(ri)} reference rows "
                             f"(reference label {label_map.get(lab, lab)!r}); every label needs both")
        out.append((lab, si, ri))
    return out


def estimate(Xs, syn_labels, Xr, ref_labels, fit_labels, label_map: dict | None = None,
             n_directions: int = 1) -> np.ndarray:
    """(n_directions, d) orthonormal domain directions from the content-matched fit labels."""
    label_map = label_map or {}
    if n_directions > len(fit_labels):
        raise ValueError(f"{n_directions} directions from {len(fit_labels)} fit labels: at most one per label")
    pairs = _pairs(syn_labels, ref_labels, fit_labels, label_map)
    S, R = np.asarray(Xs, dtype=np.float64), np.asarray(Xr, dtype=np.float64)
    O = np.array([S[si].mean(axis=0) - R[ri].mean(axis=0) for _, si, ri in pairs])     # (labels, d)
    d1 = O.mean(axis=0)
    D = (d1 / max(np.linalg.norm(d1), 1e-12))[None]
    if n_directions > 1:
        _, sv, Vt = np.linalg.svd(remove(O, D), full_matrices=False)     # label-specific parts of the offset
        D = np.vstack([D, Vt[:n_directions - 1]])
    return D


def _group_checks(Xs, Xr, pairs, all_ref_rows, all_ref_labels, label_map, d1) -> dict:
    gaps, offsets, cross, within = [], [], [], []
    for _, si, ri in pairs:
        diff = Xs[si].mean(axis=0) - Xr[ri].mean(axis=0)
        gaps.append(float(np.linalg.norm(diff)))
        offsets.append(float(diff @ d1))
        cross.append(float((Xs[si] @ Xr[ri].T).mean()))
        K = Xr[ri] @ Xr[ri].T
        within.append(float(K[~np.eye(len(ri), dtype=bool)].mean()) if len(ri) > 1 else float("nan"))
    si_all = np.concatenate([si for _, si, _ in pairs])
    ri_all = np.concatenate([ri for _, _, ri in pairs])
    P = np.vstack([Xs[si_all], Xr[ri_all]])
    K = P @ P.T
    np.fill_diagonal(K, -np.inf)
    render_nn = float((K[:len(si_all)].argmax(axis=1) < len(si_all)).mean())
    sims = Xs[si_all] @ Xr[all_ref_rows].T
    want = np.concatenate([[label_map.get(lab, lab)] * len(si) for lab, si, _ in pairs])
    category = float((np.asarray(all_ref_labels, dtype=object)[sims.argmax(axis=1)] == want).mean())
    return {"offset": float(np.mean(offsets)), "gap": float(np.mean(gaps)),
            "cosine_synthetic_reference": float(np.mean(cross)), "cosine_reference_reference": float(np.nanmean(within)),
            "render_nn": render_nn, "category": category}


def evaluate(Xs, syn_labels, Xr, ref_labels, D, groups: dict, label_map: dict | None = None) -> dict:
    """{group: {"labels", "n_synthetic", "n_reference", "before": checks, "after": checks}}."""
    label_map = label_map or {}
    Xs, Xr = np.asarray(Xs, dtype=np.float64), np.asarray(Xr, dtype=np.float64)
    matched = [lab for labs in groups.values() for lab in labs]
    all_ref_rows = np.concatenate([_rows(ref_labels, label_map.get(lab, lab)) for lab in matched])
    all_ref_labels = [ref_labels[i] for i in all_ref_rows]
    states = {"before": (Xs, Xr), "after": (project_out(Xs, D).astype(np.float64), project_out(Xr, D).astype(np.float64))}
    out = {"chance_category": 1.0 / len(matched)}
    for name, labs in groups.items():
        if not labs:
            continue
        pairs = _pairs(syn_labels, ref_labels, labs, label_map)
        out[name] = {"labels": list(labs), "n_synthetic": int(sum(len(si) for _, si, _ in pairs)),
                     "n_reference": int(sum(len(ri) for _, _, ri in pairs))}
        for state, (S, R) in states.items():
            out[name][state] = _group_checks(S, R, pairs, all_ref_rows, all_ref_labels, label_map, D[0])
    return out


@dataclass
class Directions:
    D: np.ndarray
    meta: dict

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, D=self.D.astype(np.float64), meta=np.array(json.dumps(self.meta)))
        path.with_suffix(".json").write_text(json.dumps(self.meta, indent=1) + "\n")
        return path

    @classmethod
    def load(cls, path: Path) -> "Directions":
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        if meta.get("format") != FORMAT:
            raise ValueError(f"{path}: not a {FORMAT} file")
        return cls(z["D"], meta)


CHECKS = (("offset", "offset along the first direction"), ("gap", "gap: norm of the per-label mean difference"),
          ("cosine_synthetic_reference", "cosine synthetic-reference, same label"),
          ("cosine_reference_reference", "cosine reference-reference, same label"),
          ("render_nn", "renders whose nearest neighbour is a render"),
          ("category", "renders whose nearest photo has their label"))


def summary(checks: dict) -> str:
    groups = [g for g in ("fit", "holdout") if g in checks]
    titles = [f"{g} ({len(checks[g]['labels'])} labels)" for g in groups]
    lines = [f"{'check':46s}" + "".join(f"{t:>26s}" for t in titles),
             f"{'':46s}" + "".join(f"{'before':>13s}{'after':>13s}" for _ in groups)]
    for key, label in CHECKS:
        row = f"{label:46s}"
        for g in groups:
            b, a = checks[g]["before"][key], checks[g]["after"][key]
            row += f"{b:13.3f}{a:13.3f}"
        lines.append(row)
    for g in groups:
        lines.append(f"{g}: {', '.join(checks[g]['labels'])} ({checks[g]['n_synthetic']} synthetic, "
                     f"{checks[g]['n_reference']} reference rows)")
    lines.append(f"category chance level: {checks['chance_category']:.3f}")
    return "\n".join(lines)


def build(syn, ref, cfg: dict, provenance: dict) -> tuple[Directions, dict]:
    """Directions from two EmbeddingSets under the domain settings, with their checks."""
    fit, hold, label_map, n = cfg["fit_labels"], cfg["holdout_labels"], cfg["label_map"], cfg["n_directions"]
    D = estimate(syn.X, syn.labels, ref.X, ref.labels, fit, label_map, n)
    checks = evaluate(syn.X, syn.labels, ref.X, ref.labels, D, {"fit": fit, "holdout": hold}, label_map)
    meta = {"format": FORMAT, "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "n_directions": int(len(D)), "dims": int(D.shape[1]), "fit_labels": list(fit), "holdout_labels": list(hold),
            "label_map": dict(label_map), **provenance, "checks": checks}
    return Directions(D, meta), checks
