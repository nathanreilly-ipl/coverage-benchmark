"""coverage-bench: coverage of reference datasets by synthetic datasets.

    coverage-bench run SYNTH_DIR REF_DIR -o OUT [--sformat auto] [--rformat auto] [--sopt K=V] [--ropt K=V]
    coverage-bench formats
    coverage-bench prepare <adapter> --src RAW --out DIR [adapter options]
    coverage-bench annotate DIR <annotator> [--all] [--force] [--opt K=V]
    coverage-bench filter DIR [--where "COLUMN OP VALUE" ...] [--sheets]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

DEFAULT_CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "coverage-benchmark"


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _kv(items: list[str], flag: str) -> dict[str, str]:
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"{flag} expects KEY=VALUE, got {item!r}")
        out[key] = value
    return out


def _first_line(obj) -> str:
    return (obj.__doc__ or "").strip().splitlines()[0] if obj.__doc__ else ""


def cmd_run(a) -> int:
    from .run import compare, summary
    report = compare(a.synth_dir, a.ref_dir, a.out_dir, a.sformat, a.rformat, _kv(a.sopt, "--sopt"),
                     _kv(a.ropt, "--ropt"), k=a.k, ref_sample=a.ref_sample, repeats=a.repeats, seed=a.seed,
                     cache_dir=None if a.no_cache else a.cache_dir, plot=not a.no_plot, log=_log)
    print(summary(report))
    print(f"-> {a.out_dir / 'report.json'}")
    return 0


def cmd_formats(a) -> int:
    from . import embedders
    from .formats import registry
    from .prepare.registry import ADAPTERS, ANNOTATORS
    import importlib
    print("synthetic formats, in detection order:")
    for c in registry.SFORMATS:
        print(f"  {c.name:24s} {_first_line(importlib.import_module(c.__module__))}")
    print("reference formats, in detection order:")
    for c in registry.RFORMATS:
        print(f"  {c.name:24s} {_first_line(importlib.import_module(c.__module__))}")
    print("conversions (synthetic -> reference):")
    for s in registry.SFORMATS:
        for r in registry.RFORMATS:
            if r.supports(s):
                print(f"  {s.name} -> {r.name}")
    print(f"adapters:   {', '.join(ADAPTERS)}")
    print(f"annotators: {', '.join(ANNOTATORS)}")
    print(f"embedders:  {', '.join(embedders.EMBEDDERS)}")
    return 0


PREPARE_COMMON = {"cmd", "fn", "adapter", "src", "out", "force"}


def cmd_prepare(a) -> int:
    from .prepare.registry import ADAPTERS
    from .prepare.stages import adapt
    opts = {k: v for k, v in vars(a).items() if k not in PREPARE_COMMON}
    m = adapt(ADAPTERS[a.adapter](a.src, **opts), a.out, force=a.force)
    print(f"{a.adapter}: {len(m.rows)} rows -> {a.out}")
    return 0


def cmd_annotate(a) -> int:
    from .prepare import layout
    from .prepare.registry import make_annotator
    from .prepare.stages import annotate
    m = layout.read(a.dir)
    counts = annotate(m, make_annotator(a.annotator, **_kv(a.opt, "--opt")), all_rows=a.all, force=a.force, log=_log)
    print(f"{a.annotator}: annotated {counts['annotated']} rows; {counts['rows_with_values']} of {len(m.rows)} hold values")
    return 0


def cmd_filter(a) -> int:
    from .prepare import filter as filt
    from .prepare import layout
    m = layout.read(a.dir)
    counts = filt.apply(m, a.where)
    layout.write(m)
    print(f"kept {counts['kept']} of {counts['rows']}")
    for why, n in counts["rejected_by"].items():
        print(f"  {n:6d}  {why}")
    if a.sheets:
        from .prepare.sheets import write_sheets
        for p in write_sheets(m):
            print(f"-> {p}")
    return 0


def parser() -> argparse.ArgumentParser:
    from .prepare.registry import ADAPTERS
    ap = argparse.ArgumentParser(prog="coverage-bench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="compare a synthetic dataset with a reference dataset")
    p.add_argument("synth_dir", type=Path)
    p.add_argument("ref_dir", type=Path)
    p.add_argument("-o", "--out-dir", type=Path, required=True)
    p.add_argument("--sformat", default="auto", help="synthetic format name, or auto (default)")
    p.add_argument("--rformat", default="auto", help="reference format name, or auto (default)")
    p.add_argument("--sopt", action="append", default=[], metavar="KEY=VALUE", help="synthetic format option")
    p.add_argument("--ropt", action="append", default=[], metavar="KEY=VALUE", help="reference format option")
    p.add_argument("-k", type=int, default=5, help="neighbours for the k-NN radii (default 5)")
    p.add_argument("--ref-sample", type=int, default=None, help="reference subsample size (default: synthetic n)")
    p.add_argument("--repeats", type=int, default=10, help="reference subsamples drawn (default 10)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE, help=f"embedding cache (default {DEFAULT_CACHE})")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--no-plot", action="store_true")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("formats", help="list formats, conversions, adapters, annotators and embedders")
    p.set_defaults(fn=cmd_formats)

    p = sub.add_parser("prepare", help="adapt a raw reference download into image-manifest-v1")
    psub = p.add_subparsers(dest="adapter", required=True)
    for name, cls in ADAPTERS.items():
        q = psub.add_parser(name, help=_first_line(sys.modules[cls.__module__]))
        q.add_argument("--src", type=Path, required=True, help="the raw download")
        q.add_argument("--out", type=Path, required=True, help="the prepared directory to create")
        q.add_argument("--force", action="store_true", help="replace an existing prepared directory")
        cls.add_arguments(q)
    p.set_defaults(fn=cmd_prepare)

    p = sub.add_parser("annotate", help="add an annotator's columns to a prepared directory")
    p.add_argument("dir", type=Path)
    p.add_argument("annotator")
    p.add_argument("--all", action="store_true", help="annotate every row, not only kept rows")
    p.add_argument("--force", action="store_true", help="replace values made by another model revision or settings")
    p.add_argument("--opt", action="append", default=[], metavar="KEY=VALUE", help="annotator option")
    p.set_defaults(fn=cmd_annotate)

    p = sub.add_parser("filter", help="recompute kept/reason from predicates over the manifest's columns")
    p.add_argument("dir", type=Path)
    p.add_argument("--where", action="append", default=[], metavar="'COLUMN OP VALUE'")
    p.add_argument("--sheets", action="store_true", help="write contact sheets of kept and rejected rows")
    p.set_defaults(fn=cmd_filter)
    return ap


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    try:
        return a.fn(a)
    except (ValueError, FileNotFoundError) as e:      # FormatError, LayoutError, FilterError, AnnotateError
        print(f"coverage-bench: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
