"""A finished run's space for photos it never measured.

An adapted run saves its reference rows already moved: centred on the reference mean when the run
centred (CLIP, SigLIP 2), then with the run's directions (room-type offsets, stripped directions;
adapt.py) removed and rescaled to unit length. It does not save the directions. They are recovered
from the reference rows themselves: a raw row less its saved row, scaled by their dot product, lies
in the span of the removed directions, so the span of those remainders is that span. Recovery
must reproduce every saved reference row, or nothing is built on it.

Raw reference rows come from the run's unadapted/ output when it wrote one, else from the
reference format (through the embedding cache).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from coverage_benchmark.adapt import orthonormal, remove, unit

from .evalset import EvalError

TOLERANCE = 1e-4          # largest difference allowed between a reproduced and a saved reference value


@dataclass
class RunSpace:
    mu: np.ndarray | None          # the run's reference mean, when it centred
    D: np.ndarray                  # (n, d) orthonormal: the directions the run removed
    error: float = 0.0             # largest difference reproducing the run's reference rows

    def apply(self, X: np.ndarray, extra: np.ndarray | None = None) -> np.ndarray:
        """Raw vectors moved as the run moved its reference rows, less `extra` directions (orthonormal,
        and orthogonal to D) as well; unit length."""
        P = X.astype(np.float64)
        if self.mu is not None:
            P = unit(P - self.mu)
        D = self.D if extra is None or not len(extra) else np.vstack([self.D, extra])
        return unit(remove(P, D)).astype(np.float32)

    def save(self, path: Path) -> None:
        np.savez(path, mu=np.zeros(0) if self.mu is None else self.mu, D=self.D, error=self.error)

    @classmethod
    def load(cls, path: Path) -> "RunSpace":
        z = np.load(path)
        return cls(z["mu"] if len(z["mu"]) else None, z["D"], float(z["error"]))


def _raw_reference(run_dir: Path, rep: dict, ids: list[str], log: Callable) -> np.ndarray:
    un = run_dir / "unadapted" / "embeddings" / "reference.npz"
    if un.exists():
        z = np.load(un)
        if z["ids"].tolist() == ids:
            return z["X"]
    log("  raw reference vectors from the reference format (embedding cache)")
    fmt = reference_format(rep, Path(rep["reference"]["dir"]), (rep["reference"]["options"] or {}).get("where"), log)
    e = fmt.embed_reference(ids=set(ids))
    order = {i: n for n, i in enumerate(e.ids)}
    return e.X[[order[i] for i in ids]]


def recover(run_dir: Path, rep: dict, log: Callable = print) -> RunSpace:
    """The run's reference-side transform, checked against its saved reference rows."""
    run_dir = Path(run_dir)
    z = np.load(run_dir / "embeddings" / "reference.npz")
    ids, A = z["ids"].tolist(), z["X"].astype(np.float64)
    t = (rep["reference"].get("provenance") or {}).get("adaptation") if rep.get("adaptation") else None
    raw = _raw_reference(run_dir, rep, ids, log).astype(np.float64)
    centre, n = (bool(t["centre"]), int(t["directions"])) if t else (False, 0)
    mu = raw.mean(0) if centre else None
    P = unit(raw - mu) if centre else raw
    D = np.zeros((0, raw.shape[1]))
    if n:
        rest = P - (A * P).sum(1, keepdims=True) * A     # each row's part along the removed directions
        D = orthonormal(np.linalg.svd(rest, full_matrices=False)[2][:n])
    space = RunSpace(mu, D)
    err = float(np.abs(space.apply(raw) - unit(A)).max())
    if err > TOLERANCE:
        raise EvalError(f"{run_dir}: cannot reproduce the run's reference vectors from the raw ones "
                        f"(largest difference {err:.2g}); measure the run again")
    space.error = err
    return space


def reference_format(rep: dict, root: Path, where: str | None, log: Callable = print):
    """The run's reference format over `root` (the run's reference options, `where` as the row filter)."""
    from coverage_benchmark import config as configlib
    from coverage_benchmark.formats import registry
    from coverage_benchmark.formats.base import construct
    cls = registry._by_name(rep["reference"]["format"], registry.RFORMATS)
    opts = {k: v for k, v in (rep["reference"]["options"] or {}).items() if k != "where"}
    if where:
        opts["where"] = where
    return construct(cls, Path(root), opts, cache_dir=configlib.cache_dir(rep["config"]), log=log,
                     embed=rep["config"]["embed"])
