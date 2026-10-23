"""Preview images of a finished run, drawn from what the run wrote (report.json,
reference_coverage.csv, closest_pairs.csv, embeddings/), so they can be redrawn with other
settings (config/preview.yaml) without recomputing anything:

    projection.png        2D map of both sets (UMAP or PCA), reference points coloured by coverage
    decision.png          each reference point's radius against its nearest-synthetic distance: the
                          coverage decision itself, no projection
    comparison_sheet.jpg  random synthetic and reference images, then the closest pairs

Colour by margin: a reference point's nearest-synthetic distance divided by its k-NN radius, so
below 1 is covered and near misses read as a gradient. Everything is on the full reference.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


@dataclass
class Embeddings:
    X: np.ndarray
    ids: list[str]
    labels: list[str]
    sources: list[str] | None

    @classmethod
    def load(cls, path: Path) -> "Embeddings":
        z = np.load(path)
        sources = z["sources"].tolist() if "sources" in z.files else None
        return cls(z["X"], z["ids"].tolist(), z["labels"].tolist(), sources)


@dataclass
class RunOutputs:
    run_dir: Path
    report: dict
    syn: Embeddings
    ref: Embeddings
    radius: np.ndarray            # per reference row, in ref order
    nearest_distance: np.ndarray
    covered: np.ndarray
    pairs: list[tuple[str, str, float]]   # (synthetic id, reference id, distance), closest first

    @property
    def margin(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            m = self.nearest_distance / self.radius
        return np.where(self.radius > 0, m, np.where(self.nearest_distance > 0, np.inf, 0.0))

    @classmethod
    def load(cls, run_dir: Path) -> "RunOutputs":
        run_dir = Path(run_dir)
        report = json.loads((run_dir / "report.json").read_text())
        syn = Embeddings.load(run_dir / "embeddings" / "synthetic.npz")
        ref = Embeddings.load(run_dir / "embeddings" / "reference.npz")
        with open(run_dir / "reference_coverage.csv", newline="") as fh:
            rows = {r["id"]: r for r in csv.DictReader(fh)}
        aligned = [rows[i] for i in ref.ids]
        pairs = []
        if (run_dir / "closest_pairs.csv").exists():
            with open(run_dir / "closest_pairs.csv", newline="") as fh:
                pairs = [(r["synthetic_id"], r["reference_id"], float(r["distance"])) for r in csv.DictReader(fh)]
        return cls(run_dir, report, syn, ref,
                   np.array([float(r["radius"]) for r in aligned]),
                   np.array([float(r["distance"]) for r in aligned]),
                   np.array([r["covered"] == "1" for r in aligned]), pairs)


def make_all(run_dir: Path, cfg: dict, log: Callable = print, which=("projection", "decision", "sheet")) -> list[Path]:
    """Write the previews named in `which` into `run_dir`; `cfg` is the preview step's settings."""
    from .decision import decision_plot
    from .projection import projection_map
    from .sheet import comparison_sheet
    out = RunOutputs.load(run_dir)
    written = []
    if "projection" in which:
        written.append(projection_map(out, cfg, out.run_dir / "projection.png"))
    if "decision" in which:
        written.append(decision_plot(out, cfg, out.run_dir / "decision.png"))
    if "sheet" in which:
        if out.syn.sources is None or out.ref.sources is None:
            log("  comparison sheet skipped: the run's embeddings record no image files")
        else:
            written.append(comparison_sheet(out, cfg, out.run_dir / "comparison_sheet.jpg"))
    return written
