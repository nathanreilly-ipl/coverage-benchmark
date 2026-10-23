"""One comparison: pick the formats, convert the synthetic set into the reference space through
the visitor, measure there, write the report, then draw the previews.

Outputs in the run directory: report.json, config.yaml (the settings resolved for this run),
reference_coverage.csv (per reference item, against the full reference), closest_pairs.csv,
embeddings/{synthetic,reference}.npz, and the previews (projection.png, decision.png,
comparison_sheet.jpg; see preview/).
"""

from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path
from typing import Callable

import numpy as np

from . import config as configlib
from .formats import registry
from .formats.base import EmbeddingSet, RFormat, construct
from .metrics import knn, vendi


def measure(r: RFormat, syn: EmbeddingSet, ref: EmbeddingSet, m: dict) -> tuple[dict, knn.PRDC]:
    """`m`: the run.metrics settings (k, ref_sample, repeats, seed, chunk)."""
    dist, k, chunk = r.distance, m["k"], m["chunk"]
    full = knn.prdc(ref.X, syn.X, dist, k, chunk)
    labels = ref.labels if any(lab is not None for lab in ref.labels) else None
    kern = {"similarity": r.similarity, "kernel_features": r.kernel_features}
    out = {
        "k": k,
        "matched": knn.matched(ref.X, syn.X, dist, k, m["ref_sample"], m["repeats"], m["seed"], labels, chunk),
        "full_reference": full.summary(),
        "vendi": {"synthetic": vendi.vendi(syn.X, **kern), "reference": vendi.vendi(ref.X, **kern),
                  "reference_at_synthetic_n": vendi.matched(ref.X, len(syn), m["repeats"], m["seed"], **kern),
                  "pooled": vendi.vendi(np.vstack([syn.X, ref.X]), **kern)},
        "nearest_neighbour": {
            "reference_to_synthetic": knn.nn_summary(full.ref_nearest_distance),
            "within_reference": knn.nn_summary(knn.kth_neighbour_distance(ref.X, dist, 1, chunk)),
            "within_synthetic": knn.nn_summary(knn.kth_neighbour_distance(syn.X, dist, 1, chunk)),
        },
    }
    return out, full


def _save_embeddings(path: Path, e: EmbeddingSet) -> None:
    extra = {"sources": np.array(e.sources)} if e.sources is not None else {}
    np.savez(path, X=e.X, ids=np.array(e.ids), labels=np.array(["" if lab is None else lab for lab in e.labels]), **extra)


def _write_coverage_csv(path: Path, ref: EmbeddingSet, syn: EmbeddingSet, full: knn.PRDC) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "label", "radius", "nearest_synthetic", "distance", "margin", "covered"])
        for i in np.argsort(-full.ref_nearest_distance):           # worst covered first
            r, d = full.ref_radius[i], full.ref_nearest_distance[i]
            w.writerow([ref.ids[i], ref.labels[i] or "", f"{r:.6f}", syn.ids[full.ref_nearest[i]], f"{d:.6f}",
                        f"{d / r:.6f}" if r > 0 else "inf", int(full.ref_covered[i])])


def _write_pairs_csv(path: Path, syn: EmbeddingSet, ref: EmbeddingSet, pairs) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "synthetic_id", "reference_id", "distance", "synthetic_label", "reference_label"])
        for rank, (i, j, d) in enumerate(pairs, 1):
            w.writerow([rank, syn.ids[i], ref.ids[j], f"{d:.6f}", syn.labels[i] or "", ref.labels[j] or ""])


def _options(d: dict) -> dict[str, str]:
    """Format options are strings, as on the command line; YAML may have given numbers."""
    return {k: (v if v is None else str(v)) for k, v in d.items()}


def compare(synth_dir: Path, ref_dir: Path, out_dir: Path, cfg: dict | None = None, log: Callable = print) -> dict:
    """`cfg`: settings for every step, from config.load(); None loads the defaults."""
    cfg = configlib.load() if cfg is None else configlib.validate(cfg)
    f, m, o = cfg["run"]["formats"], cfg["run"]["metrics"], cfg["run"]["outputs"]
    sopts, ropts = _options(f["sopt"]), _options(f["ropt"])
    s_cls, s_checks = registry.select(synth_dir, f["sformat"], registry.SFORMATS, "synthetic")
    r_cls, r_checks = registry.select(ref_dir, f["rformat"], registry.RFORMATS, "reference")
    registry.check_pair(s_cls, r_cls)
    log(f"synthetic: {s_cls.name} ({s_checks[-1][1].reason}); reference: {r_cls.name} ({r_checks[-1][1].reason})")
    s = construct(s_cls, synth_dir, sopts)
    r = construct(r_cls, ref_dir, ropts, cache_dir=configlib.cache_dir(cfg), log=log, embed=cfg["embed"])

    log("converting the synthetic set into the reference space")
    syn = s.accept(r)
    log("embedding the reference set")
    ref = r.embed_reference()
    log(f"measuring: {len(syn)} synthetic vs {len(ref)} reference items, k={m['k']}")
    metrics, full = measure(r, syn, ref, m)
    pairs = knn.closest_pairs(syn.X, ref.X, r.distance, o["closest_pairs"], m["chunk"])

    out_dir = Path(out_dir)
    (out_dir / "embeddings").mkdir(parents=True, exist_ok=True)
    used = {step: cfg[step] for step in ("run", "embed", "preview")}
    report = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "synthetic": {"dir": str(Path(synth_dir).resolve()), "format": s_cls.name, "options": sopts,
                      "detection": [{"format": n, "ok": v.ok, "reason": v.reason} for n, v in s_checks],
                      "n": len(syn), "provenance": syn.provenance},
        "reference": {"dir": str(Path(ref_dir).resolve()), "format": r_cls.name, "options": ropts,
                      "detection": [{"format": n, "ok": v.ok, "reason": v.reason} for n, v in r_checks],
                      "n": len(ref), "provenance": ref.provenance},
        **metrics,
        "config": used,
        "outputs": {"coverage_csv": "reference_coverage.csv", "closest_pairs": "closest_pairs.csv",
                    "embeddings": ["embeddings/synthetic.npz", "embeddings/reference.npz"]},
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    (out_dir / "config.yaml").write_text(configlib.dump(used))
    _write_coverage_csv(out_dir / "reference_coverage.csv", ref, syn, full)
    _write_pairs_csv(out_dir / "closest_pairs.csv", syn, ref, pairs)
    _save_embeddings(out_dir / "embeddings" / "synthetic.npz", syn)
    _save_embeddings(out_dir / "embeddings" / "reference.npz", ref)
    if o["previews"]:
        from .preview import make_all
        log("drawing previews")
        report["outputs"]["previews"] = [p.name for p in make_all(out_dir, cfg["preview"], log)]
        (out_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n")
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
