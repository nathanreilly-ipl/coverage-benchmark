"""One comparison: pick the formats, convert the synthetic set into the reference space through
the visitor, measure there, and write the report.

Outputs in the run directory: report.json, reference_coverage.csv (per reference item, against
the full reference), embeddings/{synthetic,reference}.npz and pca.png.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path
from typing import Callable

import numpy as np

from .formats import registry
from .formats.base import EmbeddingSet, RFormat, construct
from .metrics import knn, vendi


def measure(r: RFormat, syn: EmbeddingSet, ref: EmbeddingSet, k: int = 5, ref_sample: int | None = None,
            repeats: int = 10, seed: int = 0) -> tuple[dict, knn.PRDC]:
    dist = r.distance
    full = knn.prdc(ref.X, syn.X, dist, k)
    labels = ref.labels if any(lab is not None for lab in ref.labels) else None
    kern = {"similarity": r.similarity, "kernel_features": r.kernel_features}
    out = {
        "k": k,
        "matched": knn.matched(ref.X, syn.X, dist, k, ref_sample, repeats, seed, labels),
        "full_reference": full.summary(),
        "vendi": {"synthetic": vendi.vendi(syn.X, **kern), "reference": vendi.vendi(ref.X, **kern),
                  "reference_at_synthetic_n": vendi.matched(ref.X, len(syn), repeats, seed, **kern),
                  "pooled": vendi.vendi(np.vstack([syn.X, ref.X]), **kern)},
        "nearest_neighbour": {
            "reference_to_synthetic": knn.nn_summary(full.ref_nearest_distance),
            "within_reference": knn.nn_summary(knn.kth_neighbour_distance(ref.X, dist, 1)),
            "within_synthetic": knn.nn_summary(knn.kth_neighbour_distance(syn.X, dist, 1)),
        },
    }
    return out, full


def _save_embeddings(path: Path, e: EmbeddingSet) -> None:
    np.savez(path, X=e.X, ids=np.array(e.ids), labels=np.array(["" if lab is None else lab for lab in e.labels]))


def _write_coverage_csv(path: Path, ref: EmbeddingSet, syn: EmbeddingSet, full: knn.PRDC) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "label", "radius", "nearest_synthetic", "distance", "covered"])
        for i in np.argsort(-full.ref_nearest_distance):           # worst covered first
            w.writerow([ref.ids[i], ref.labels[i] or "", f"{full.ref_radius[i]:.6f}", syn.ids[full.ref_nearest[i]],
                        f"{full.ref_nearest_distance[i]:.6f}", int(full.ref_covered[i])])


def compare(synth_dir: Path, ref_dir: Path, out_dir: Path, sformat: str = "auto", rformat: str = "auto",
            sopts: dict | None = None, ropts: dict | None = None, k: int = 5, ref_sample: int | None = None,
            repeats: int = 10, seed: int = 0, cache_dir: Path | None = None, plot: bool = True,
            log: Callable = print) -> dict:
    s_cls, s_checks = registry.select(synth_dir, sformat, registry.SFORMATS, "synthetic")
    r_cls, r_checks = registry.select(ref_dir, rformat, registry.RFORMATS, "reference")
    registry.check_pair(s_cls, r_cls)
    log(f"synthetic: {s_cls.name} ({s_checks[-1][1].reason}); reference: {r_cls.name} ({r_checks[-1][1].reason})")
    s = construct(s_cls, synth_dir, sopts or {})
    r = construct(r_cls, ref_dir, ropts or {}, cache_dir=cache_dir, log=log)

    log("converting the synthetic set into the reference space")
    syn = s.accept(r)
    log("embedding the reference set")
    ref = r.embed_reference()
    log(f"measuring: {len(syn)} synthetic vs {len(ref)} reference items, k={k}")
    metrics, full = measure(r, syn, ref, k, ref_sample, repeats, seed)

    out_dir = Path(out_dir)
    (out_dir / "embeddings").mkdir(parents=True, exist_ok=True)
    report = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "synthetic": {"dir": str(Path(synth_dir).resolve()), "format": s_cls.name, "options": sopts or {},
                      "detection": [{"format": n, "ok": v.ok, "reason": v.reason} for n, v in s_checks],
                      "n": len(syn), "provenance": syn.provenance},
        "reference": {"dir": str(Path(ref_dir).resolve()), "format": r_cls.name, "options": ropts or {},
                      "detection": [{"format": n, "ok": v.ok, "reason": v.reason} for n, v in r_checks],
                      "n": len(ref), "provenance": ref.provenance},
        **metrics,
        "outputs": {"coverage_csv": "reference_coverage.csv", "pca": "pca.png" if plot else None,
                    "embeddings": ["embeddings/synthetic.npz", "embeddings/reference.npz"]},
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    _write_coverage_csv(out_dir / "reference_coverage.csv", ref, syn, full)
    _save_embeddings(out_dir / "embeddings" / "synthetic.npz", syn)
    _save_embeddings(out_dir / "embeddings" / "reference.npz", ref)
    if plot:
        from .plots import plot_pca
        m = metrics["matched"]
        cov = m["metrics"]["coverage"]
        ceil = f", ceiling {m['ceiling']['coverage']['mean']:.3f}" if m["ceiling"] else ""
        plot_pca(syn.X, ref.X, full.ref_covered,
                 f"{Path(synth_dir).name} ({len(syn)}) vs {Path(ref_dir).name} ({len(ref)}): joint PCA",
                 f"coverage at matched n={m['ref_sample']}: {cov['mean']:.3f} ± {cov['std']:.3f}{ceil} (k={k}); "
                 f"colours use the full reference",
                 out_dir / "pca.png")
    return report


def summary(report: dict) -> str:
    m = report["matched"]
    lines = [f"{report['synthetic']['format']} ({report['synthetic']['n']}) -> {report['reference']['format']} "
             f"({report['reference']['n']}), k={report['k']}, reference subsample {m['ref_sample']} x {m['repeats']}"]
    lines.append(f"{'metric':10s} {'synthetic':>16s} {'ceiling':>16s}")
    for name in knn.METRICS:
        a = m["metrics"][name]
        c = m["ceiling"][name] if m["ceiling"] else None
        lines.append(f"{name:10s} {a['mean']:9.3f} ± {a['std']:.3f}"
                     + (f" {c['mean']:9.3f} ± {c['std']:.3f}" if c else f" {'-':>16s}"))
    if not m["ceiling"]:
        lines.append(f"  no ceiling: {m['ceiling_note']}")
    v = report["vendi"]
    lines.append(f"Vendi: synthetic {v['synthetic']:.2f}, reference {v['reference']:.2f} "
                 f"(at n={v['reference_at_synthetic_n']['n']}: {v['reference_at_synthetic_n']['mean']:.2f}), "
                 f"pooled {v['pooled']:.2f}")
    nn = report["nearest_neighbour"]
    lines.append(f"distance, reference -> nearest synthetic: median {nn['reference_to_synthetic']['median']:.3f}, "
                 f"p90 {nn['reference_to_synthetic']['p90']:.3f}; within reference: median "
                 f"{nn['within_reference']['median']:.3f}")
    return "\n".join(lines)
