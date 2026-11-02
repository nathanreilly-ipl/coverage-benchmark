"""One comparison: pick the formats, convert the synthetic set into the reference space through
the visitor, adapt both sets (run.adapt, adapt.py), measure there, write the report, then draw the
previews.

Outputs in the run directory: report.json, config.yaml (the settings resolved for this run),
reference_coverage.csv (per reference item, against the full reference), closest_pairs.csv,
embeddings/{synthetic,reference}.npz (the adapted vectors measured), and the previews
(projection.png, decision.png, coverage_sheet.jpg or comparison_sheet.jpg, categories.png; see
preview/). With shared categories (run.categories) the report also holds like-with-like numbers per
category (metrics/categories.py). An adapted run also writes the run without adaptation to
unadapted/ (run.outputs.unadapted).
"""

from __future__ import annotations

import csv
import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import config as configlib
from .formats import registry
from .formats.base import EmbeddingSet, RFormat, construct
from .metrics import knn, vendi


def measure(r: RFormat, syn: EmbeddingSet, ref: EmbeddingSet, m: dict,
            null: np.ndarray | None = None) -> tuple[dict, knn.PRDC, knn.PRDC | None]:
    """`m`: the run.metrics settings (k, ref_sample, repeats, seed, chunk, mean_floor). `null`: the
    random floor's set (as many contentless points as synthetic rows), scored exactly like the
    synthetic set: same reference subsamples (same seed), same k; with mean_floor, near-copies of
    the reference mean are scored the same way. Returns the report block, the full-reference PRDC of
    the synthetic set, and that of the null set."""
    dist, k, chunk = r.distance, m["k"], m["chunk"]
    full = knn.prdc(ref.X, syn.X, dist, k, chunk)
    groups = {}
    if any(lab is not None for lab in ref.labels):
        groups["label"] = ref.labels
    if ref.categories is not None:
        groups["category"] = ref.categories
    kern = {"similarity": r.similarity, "kernel_features": r.kernel_features}
    out = {
        "k": k,
        "matched": knn.matched(ref.X, syn.X, dist, k, m["ref_sample"], m["repeats"], m["seed"], groups or None, chunk),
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
    null_full = None
    if null is not None:
        null_full = knn.prdc(ref.X, null, dist, k, chunk)
        out["floor"] = {"kind": "random_directions", "n": int(len(null)),
                        "matched": knn.matched(ref.X, null, dist, k, m["ref_sample"], m["repeats"], m["seed"],
                                               None, chunk)["metrics"],
                        "full_reference": null_full.summary()}
    copies = r.mean_samples(ref.X, len(syn), np.random.default_rng(m["seed"] + 1)) if m["mean_floor"] else None
    if copies is not None:
        out["mean_floor"] = {"kind": "near_copies_of_the_reference_mean", "n": int(len(copies)),
                             "matched": knn.matched(ref.X, copies, dist, k, m["ref_sample"], m["repeats"], m["seed"],
                                                    None, chunk)["metrics"],
                             "full_reference": knn.prdc(ref.X, copies, dist, k, chunk).summary()}
    if syn.categories is not None and ref.categories is not None:
        from .metrics.categories import per_category
        out["categories"] = per_category(ref.X, syn.X, ref.categories, syn.categories, dist, m, null)
    return out, full, null_full


def _save_embeddings(path: Path, e: EmbeddingSet) -> None:
    arrays: dict[str, Any] = {"X": e.X, "ids": np.array(e.ids),
                              "labels": np.array(["" if lab is None else lab for lab in e.labels])}
    if e.sources is not None:
        arrays["sources"] = np.array(e.sources)
    if e.categories is not None:
        arrays["categories"] = np.array(e.categories)
    np.savez(path, **arrays)


def _write_coverage_csv(path: Path, ref: EmbeddingSet, syn: EmbeddingSet, full: knn.PRDC,
                        null_full: knn.PRDC | None = None) -> None:
    """One row per reference item, worst covered first; floor_distance / floor_covered are the
    same decision against the random floor's set (empty without one)."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "label", "category", "radius", "nearest_synthetic", "distance", "margin", "covered",
                    "floor_distance", "floor_covered"])
        for i in np.argsort(-full.ref_nearest_distance):
            r, d = full.ref_radius[i], full.ref_nearest_distance[i]
            floor = ([f"{null_full.ref_nearest_distance[i]:.6f}", int(null_full.ref_covered[i])]
                     if null_full is not None else ["", ""])
            w.writerow([ref.ids[i], ref.labels[i] or "", ref.categories[i] if ref.categories else "", f"{r:.6f}",
                        syn.ids[full.ref_nearest[i]], f"{d:.6f}", f"{d / r:.6f}" if r > 0 else "inf",
                        int(full.ref_covered[i]), *floor])


def _write_pairs_csv(path: Path, syn: EmbeddingSet, ref: EmbeddingSet, pairs) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "synthetic_id", "reference_id", "distance", "synthetic_label", "reference_label"])
        for rank, (i, j, d) in enumerate(pairs, 1):
            w.writerow([rank, syn.ids[i], ref.ids[j], f"{d:.6f}", syn.labels[i] or "", ref.labels[j] or ""])


def _options(d: dict) -> dict[str, str | None]:
    """Format options are strings, as on the command line; YAML may have given numbers."""
    return {k: (v if v is None else str(v)) for k, v in d.items()}


@dataclass
class Embedded:
    """Both sets in the reference space, with the formats and detection that produced them."""
    r: RFormat
    syn: EmbeddingSet
    ref: EmbeddingSet
    s_name: str
    r_name: str
    s_checks: list
    r_checks: list
    sopts: dict
    ropts: dict


def embed_sets(synth_dir: Path, ref_dir: Path, cfg: dict, log: Callable = print) -> Embedded:
    """Pick the formats (run.formats), then convert the synthetic set into the reference space
    through the visitor and embed the reference."""
    f = cfg["run"]["formats"]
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
    if cfg["run"]["categories"]:
        _attach_categories(syn, ref, s.label_source, r.label_source, configlib.resolve_path(cfg["run"]["categories"]), log)
    return Embedded(r, syn, ref, s_cls.name, r_cls.name, s_checks, r_checks, sopts, ropts)


def _attach_categories(syn: EmbeddingSet, ref: EmbeddingSet, s_source, r_source, path: Path, log: Callable) -> None:
    """Shared category per row of both sets (categories.py), recorded in their provenance."""
    from . import categories
    table = categories.load(path)
    for e, source, side in ((syn, s_source, "synthetic"), (ref, r_source, "reference")):
        e.categories = table.map(source, e.labels)
        e.provenance["categories"] = table.provenance(source)
        if (source or "") not in table.maps:
            log(f"  categories: no table for the {side} labels (source {source!r}); every {side} row is n/a")


SECONDARY_DIR = "unadapted"


def _pool_format(e: Embedded, cfg: dict, log: Callable) -> RFormat | None:
    """The reference format over run.adapt.pool (None without one), with the run's reference options
    except its row filter (`where`)."""
    pool = cfg["run"]["adapt"]["pool"]
    if not pool:
        return None
    path = configlib.resolve_path(pool)
    if not path.exists():
        raise FileNotFoundError(f"run.adapt.pool {path} not found: prepare it, or set run.adapt.pool=null "
                                "to measure without room-type offsets or stripping")
    opts = {k: v for k, v in e.ropts.items() if k != "where"}
    return construct(type(e.r), path, opts, cache_dir=configlib.cache_dir(cfg), log=log, embed=cfg["embed"])


def _measure_and_write(out_dir: Path, e: Embedded, syn: EmbeddingSet, ref: EmbeddingSet, cfg: dict,
                       synth_dir: Path, ref_dir: Path, previews, log: Callable, extra: dict | None = None,
                       null: np.ndarray | None = None) -> dict:
    """Metrics of `syn` against `ref` in e.r's space (and of `null`, the random floor's set), and
    every output file, into `out_dir`; `previews` names the preview images to draw (empty for none)."""
    m, o = cfg["run"]["metrics"], cfg["run"]["outputs"]
    log(f"measuring: {len(syn)} synthetic vs {len(ref)} reference items, k={m['k']}")
    metrics, full, null_full = measure(e.r, syn, ref, m, null)
    pairs = knn.closest_pairs(syn.X, ref.X, e.r.distance, o["closest_pairs"], m["chunk"])
    out_dir = Path(out_dir)
    (out_dir / "embeddings").mkdir(parents=True, exist_ok=True)
    used = {step: cfg[step] for step in ("run", "embed", "preview")}
    report = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        **(extra or {}),
        "synthetic": {"dir": str(Path(synth_dir).resolve()), "format": e.s_name, "options": e.sopts,
                      "detection": [{"format": n, "ok": v.ok, "reason": v.reason} for n, v in e.s_checks],
                      "n": len(syn), "provenance": syn.provenance},
        "reference": {"dir": str(Path(ref_dir).resolve()), "format": e.r_name, "options": e.ropts,
                      "detection": [{"format": n, "ok": v.ok, "reason": v.reason} for n, v in e.r_checks],
                      "n": len(ref), "provenance": ref.provenance},
        **metrics,
        "config": used,
        "outputs": {"coverage_csv": "reference_coverage.csv", "closest_pairs": "closest_pairs.csv",
                    "embeddings": ["embeddings/synthetic.npz", "embeddings/reference.npz"]},
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    (out_dir / "config.yaml").write_text(configlib.dump(used))
    _write_coverage_csv(out_dir / "reference_coverage.csv", ref, syn, full, null_full)
    _write_pairs_csv(out_dir / "closest_pairs.csv", syn, ref, pairs)
    _save_embeddings(out_dir / "embeddings" / "synthetic.npz", syn)
    _save_embeddings(out_dir / "embeddings" / "reference.npz", ref)
    if previews:
        from .preview import make_all
        log(f"drawing previews: {', '.join(previews)}")
        report["outputs"]["previews"] = [p.name for p in make_all(out_dir, cfg["preview"], log, which=previews)]
        (out_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def compare(synth_dir: Path, ref_dir: Path, out_dir: Path, cfg: dict | None = None, log: Callable = print) -> dict:
    """`cfg`: settings for every step, from config.load(); None loads the defaults."""
    from . import adapt
    from . import categories as categorieslib
    cfg = configlib.load() if cfg is None else configlib.validate(cfg)
    o, m = cfg["run"]["outputs"], cfg["run"]["metrics"]
    e = embed_sets(synth_dir, ref_dir, cfg, log)
    previews = configlib.PREVIEWS if o["previews"] is True else tuple(o["previews"] or ())
    null = (e.r.null_samples(len(e.syn), e.syn.X.shape[1], np.random.default_rng(m["seed"]))
            if m["random_floor"] else None)
    table = categorieslib.load(configlib.resolve_path(cfg["run"]["categories"])) if cfg["run"]["categories"] else None
    adapted = adapt.build(e.r, e.syn, e.ref, cfg["run"]["adapt"], lambda: _pool_format(e, cfg, log), table, log)
    if adapted is None:
        return _measure_and_write(out_dir, e, e.syn, e.ref, cfg, synth_dir, ref_dir, previews, log,
                                  extra={"adaptation": None}, null=null)
    report = _measure_and_write(out_dir, e, adapted.syn, adapted.ref, cfg, synth_dir, ref_dir, previews, log,
                                extra={"variant": adapted.variant, "adaptation": adapted.info},
                                null=adapted.floor(null) if null is not None else None)
    if o["unadapted"]["enabled"]:
        log(f"secondary output {SECONDARY_DIR}/: the run without adaptation")
        rep = _measure_and_write(Path(out_dir) / SECONDARY_DIR, e, e.syn, e.ref, cfg, synth_dir, ref_dir,
                                 o["unadapted"]["previews"] if o["previews"] else (), log,
                                 extra={"variant": "unadapted: raw embeddings", "adaptation": None}, null=null)
        report["outputs"]["unadapted"] = {"dir": SECONDARY_DIR, "previews": rep["outputs"].get("previews", []),
                                          "coverage": rep["matched"]["metrics"]["coverage"]}
        (Path(out_dir) / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def adaptation_summary(a: dict) -> list[str]:
    lines = [f"adaptation: centring {'on' if a['centre']['on'] else 'off'} ({a['centre']['setting']})"]
    if "pool" not in a:
        return lines
    o, d = a["offsets"], a["directions"]
    cats = ", ".join(f"{c} ({v['synthetic']} synthetic, {v['pool']} pool)" for c, v in o["categories"].items())
    lines.append(f"  pool {a['pool']['dir']} ({a['pool']['rows_used']} rows fitted on)")
    lines.append(f"  offsets: {cats or 'none'}" if o["enabled"] else "  offsets: off")
    for c, why in o["skipped"].items():
        lines.append(f"    no offset for {c}: {why}")
    if o["unmapped_synthetic_labels"]:
        lines.append("    synthetic labels outside the shared categories: "
                     + ", ".join(f"{k} ({v})" for k, v in o["unmapped_synthetic_labels"].items()))
    folds = ", ".join(f"{f['directions']}" for f in d["folds"])
    lines.append(f"  directions: {d['all_rows']['directions']} on every synthetic row ({d['all_rows']['stripped']} "
                 f"stripped)" + (f"; per fold {folds} (cross-fitted)" if d["cross_fitted"] else "; not cross-fitted"))
    if a["check"]["after"]:
        lines.append(f"  {'category':14s} {'gap before':>11s} {'gap after':>10s} {'sampling':>9s}   "
                     "(average synthetic vs pool row, over the pool's spread)")
        for c, v in a["check"]["after"].items():
            lines.append(f"  {c:14s} {a['check']['before'][c]['gap']:11.2f} {v['gap']:10.2f} {v['sampling']:9.2f}")
    return lines


def category_summary(c: dict) -> list[str]:
    n_s, n_r = c["n_synthetic_mapped"], c["n_reference_mapped"]
    agree = f"{c['agreement']:.2f}" if c["agreement"] is not None else "-"
    lines = [f"shared categories: {n_s} synthetic and {n_r} reference rows mapped ({c['n_synthetic_na']} and "
             f"{c['n_reference_na']} n/a); a render's nearest mapped photo is of its category: {agree}",
             f"  {'category':14s} {'synthetic':>9s} {'reference':>9s}   {'coverage (floor, ceiling)':>26s}   {'agreement (base)':>17s}"]

    def fmt(v):
        return f"{v:.2f}" if isinstance(v, float) else "-"

    for cat, e in c["per_category"].items():
        cov = (f"{e['coverage']['mean']:.2f} ({fmt(e['floor']['mean'] if e.get('floor') else None)}, "
               f"{fmt(e['ceiling']['mean'] if e['ceiling'] else None)})") if e["coverage"] else "-"
        agr = f"{fmt(e['agreement'])} ({fmt(e['base_rate'])})" if e["agreement"] is not None else "-"
        lines.append(f"  {cat:14s} {e['n_synthetic']:9d} {e['n_reference']:9d}   {cov:>26s}   {agr:>17s}")
    return lines


def summary(report: dict) -> str:
    m = report["matched"]
    lines = [f"{report['synthetic']['format']} ({report['synthetic']['n']}) -> {report['reference']['format']} "
             f"({report['reference']['n']}), k={report['k']}, reference subsample {m['ref_sample']} x {m['repeats']}"]
    if report.get("adaptation"):
        lines += adaptation_summary(report["adaptation"])
    floor = (report.get("floor") or {}).get("matched")
    mean_floor = (report.get("mean_floor") or {}).get("matched")
    lines.append(f"{'metric':10s} {'synthetic':>16s} {'random floor':>16s} {'mean floor':>16s} {'ceiling':>16s}")

    def cell(v):
        return f" {v['mean']:9.3f} ± {v['std']:.3f}" if v else f" {'-':>16s}"
    for name in knn.METRICS:
        lines.append(f"{name:10s}" + cell(m["metrics"][name]) + cell(floor[name] if floor else None)
                     + cell(mean_floor[name] if mean_floor else None) + cell(m["ceiling"][name] if m["ceiling"] else None))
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
    if report.get("categories"):
        lines += category_summary(report["categories"])
    sec = report["outputs"].get("unadapted")
    if sec:
        c = sec["coverage"]
        lines.append(f"secondary output {SECONDARY_DIR}/ (without adaptation): coverage {c['mean']:.3f} ± {c['std']:.3f}; "
                     f"{', '.join(sec['previews']) or 'no previews'}")
    return "\n".join(lines)
