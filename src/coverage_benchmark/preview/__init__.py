"""Preview images of a finished run, drawn from what the run wrote (report.json,
reference_coverage.csv, closest_pairs.csv, embeddings/), so they can be redrawn with other
settings (config/preview.yaml) without recomputing anything:

    projection.png        2D map of both sets (PCA or UMAP); by default each category's reference rows as a
                          wash of its colour (opacity following their density) under the synthetic rows
    decision.png          each reference point's radius against its nearest-synthetic distance: the
                          coverage decision itself, no projection
    coverage_sheet.jpg    (sheet mode coverage, the default) uncovered areas with example images, then
                          covered pairs, each beside the projection with its rows highlighted
    comparison_sheet.jpg  (sheet mode pairs) random synthetic and reference images, then the closest pairs
    categories.png        one panel per shared category: that category's synthetic and reference
                          rows in the same colour on the projection, every other row as context

Colour by margin: a reference point's nearest-synthetic distance divided by its k-NN radius, so
below 1 is covered and near misses read as a gradient. Every reference row is drawn, with its
decision and radius as reference_coverage.csv records them (run.metrics.decision).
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
    categories: list[str] | None = None

    @classmethod
    def load(cls, path: Path) -> "Embeddings":
        z = np.load(path)
        get = lambda name: z[name].tolist() if name in z.files else None  # noqa: E731
        return cls(z["X"], z["ids"].tolist(), z["labels"].tolist(), get("sources"), get("categories"))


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
    nearest_synthetic: list[str] | None = None   # per reference row: the nearest synthetic row's id
    floor_distance: np.ndarray | None = None   # per reference row: nearest random-floor point (None: no floor)
    floor_covered: np.ndarray | None = None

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
        has_floor = bool(aligned) and aligned[0].get("floor_distance", "") != ""
        return cls(run_dir, report, syn, ref,
                   np.array([float(r["radius"]) for r in aligned]),
                   np.array([float(r["distance"]) for r in aligned]),
                   np.array([r["covered"] == "1" for r in aligned]), pairs,
                   [r["nearest_synthetic"] for r in aligned],
                   np.array([float(r["floor_distance"]) for r in aligned]) if has_floor else None,
                   np.array([r["floor_covered"] == "1" for r in aligned]) if has_floor else None)


def make_all(run_dir: Path, cfg: dict, log: Callable = print,
             which=("projection", "decision", "sheet", "categories")) -> list[Path]:
    """Write the previews named in `which` into `run_dir`; `cfg` is the preview step's settings."""
    from .categories import category_panels
    from .coverage_sheet import coverage_sheet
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
            log("  sheet skipped: the run's embeddings record no image files")
        elif cfg["sheet"]["mode"] == "coverage":
            written.append(coverage_sheet(out, cfg, out.run_dir / "coverage_sheet.jpg"))
        else:
            written.append(comparison_sheet(out, cfg, out.run_dir / "comparison_sheet.jpg"))
    if "categories" in which:
        if out.syn.categories is None or out.ref.categories is None:
            log("  categories preview skipped: the run has no shared categories (run.categories)")
        else:
            written.append(category_panels(out, cfg, out.run_dir / "categories.png"))
    return written
