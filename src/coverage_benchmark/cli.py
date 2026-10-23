"""coverage-bench: coverage of reference datasets by synthetic datasets.

    coverage-bench run SYNTH_DIR REF_DIR -o OUT [--sformat auto] [--rformat auto] [--sopt K=V] [--ropt K=V]
    coverage-bench preview RUN_DIR
    coverage-bench domain SYNTH_DIR REF_DIR -o FILE [--fit a,b] [--holdout c,d]
    coverage-bench formats
    coverage-bench prepare <adapter> --src RAW --out DIR [adapter options]
    coverage-bench annotate DIR <annotator> [--all] [--force] [--opt K=V]
    coverage-bench filter DIR [--where "COLUMN OP VALUE" ...] [--sheets]
    coverage-bench config

Every command reads config/<step>.yaml; `--config FILE` (top-level keys are step names) and
`--set STEP.KEY.PATH=VALUE` override it, and flags such as -k override both.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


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


def _config(a, extra_sets=()) -> dict:
    from . import config
    return config.load(a.config, list(a.set) + list(extra_sets))


RUN_SHORTCUTS = {"sformat": "run.formats.sformat", "rformat": "run.formats.rformat", "k": "run.metrics.k",
                 "ref_sample": "run.metrics.ref_sample", "repeats": "run.metrics.repeats", "seed": "run.metrics.seed",
                 "cache_dir": "embed.cache.dir"}


def cmd_run(a) -> int:
    from .run import compare, summary
    sets = [f"{key}={getattr(a, name)}" for name, key in RUN_SHORTCUTS.items() if getattr(a, name) is not None]
    if a.no_cache:
        sets.append("embed.cache.enabled=false")
    if a.no_preview:
        sets.append("run.outputs.previews=false")
    cfg = _config(a, sets)
    cfg["run"]["formats"]["sopt"].update(_kv(a.sopt, "--sopt"))     # kept as strings, never parsed as YAML
    cfg["run"]["formats"]["ropt"].update(_kv(a.ropt, "--ropt"))
    report = compare(a.synth_dir, a.ref_dir, a.out_dir, cfg, log=_log)
    print(summary(report))
    print(f"-> {a.out_dir / 'report.json'}" + "".join(f", {a.out_dir / p}" for p in report["outputs"].get("previews", [])))
    return 0


def cmd_domain(a) -> int:
    from .domain import summary
    from .run import estimate_domain
    shortcuts = {"sformat": "run.formats.sformat", "rformat": "run.formats.rformat",
                 "n_directions": "domain.n_directions", "cache_dir": "embed.cache.dir"}
    cfg = _config(a, [f"{key}={getattr(a, name)}" for name, key in shortcuts.items() if getattr(a, name) is not None])
    if a.fit is not None:
        cfg["domain"]["fit_labels"] = [x for x in a.fit.split(",") if x]
    if a.holdout is not None:
        cfg["domain"]["holdout_labels"] = [x for x in a.holdout.split(",") if x]
    cfg["run"]["formats"]["sopt"].update(_kv(a.sopt, "--sopt"))
    cfg["run"]["formats"]["ropt"].update(_kv(a.ropt, "--ropt"))
    directions, checks = estimate_domain(a.synth_dir, a.ref_dir, a.out, cfg, log=_log)
    print(summary(checks))
    print(f"-> {a.out} ({directions.D.shape[0]} direction(s), {directions.meta['embedder_tag']}); "
          f"use with --ropt project_out={a.out}")
    return 0


def cmd_preview(a) -> int:
    from .preview import make_all
    from .run import SECONDARY_DIR
    cfg = _config(a)
    written = make_all(a.run_dir, cfg["preview"], log=_log)
    secondary = a.run_dir / SECONDARY_DIR
    if (secondary / "report.json").exists():                  # the domain-removed output, when the run made one
        written += make_all(secondary, cfg["preview"], log=_log, which=cfg["run"]["outputs"]["domain_removed"]["previews"])
    for p in written:
        print(f"-> {p}")
    return 0


def cmd_config(a) -> int:
    from . import config
    unknown = sorted(set(a.step) - set(config.STEPS))
    if unknown:
        raise ValueError(f"unknown steps {unknown}; steps are {', '.join(config.STEPS)}")
    cfg = _config(a)
    print(config.dump({s: cfg[s] for s in (a.step or config.STEPS)}), end="")
    return 0


def cmd_formats(a) -> int:
    import importlib

    from . import embedders
    from .formats import registry
    from .prepare.registry import ADAPTERS, ANNOTATORS
    def describe(c):
        return _first_line(c) if "__doc__" in vars(c) and c.__doc__ else _first_line(importlib.import_module(c.__module__))

    print("synthetic formats, in detection order:")
    for c in registry.SFORMATS:
        print(f"  {c.name:24s} {describe(c)}")
    print("reference formats, in detection order:")
    for c in registry.RFORMATS:
        print(f"  {c.name:24s} {describe(c)}")
    print("conversions (synthetic -> reference):")
    for s in registry.SFORMATS:
        for r in registry.RFORMATS:
            if r.supports(s):
                print(f"  {s.name} -> {r.name}")
    print(f"adapters:   {', '.join(ADAPTERS)}")
    print(f"annotators: {', '.join(ANNOTATORS)}")
    print(f"embedders:  {', '.join(embedders.EMBEDDERS)}")
    return 0


PREPARE_COMMON = {"cmd", "fn", "adapter", "src", "out", "force", "config", "set"}


def cmd_prepare(a) -> int:
    from .prepare.registry import ADAPTERS
    from .prepare.stages import adapt
    cfg = _config(a)
    given = {k: v for k, v in vars(a).items() if k not in PREPARE_COMMON}
    opts = {**cfg["prepare"]["adapters"].get(a.adapter, {}), **given}
    m = adapt(ADAPTERS[a.adapter](a.src, **opts), a.out, force=getattr(a, "force", False))
    print(f"{a.adapter}: {len(m.rows)} rows -> {a.out}")
    return 0


def cmd_annotate(a) -> int:
    from .prepare import layout
    from .prepare.registry import make_annotator
    from .prepare.stages import annotate
    cfg = _config(a)
    opts = {**cfg["prepare"]["annotators"].get(a.annotator, {}), **_kv(a.opt, "--opt")}
    m = layout.read(a.dir)
    counts = annotate(m, make_annotator(a.annotator, **opts), all_rows=a.all, force=a.force, log=_log)
    print(f"{a.annotator}: annotated {counts['annotated']} rows; {counts['rows_with_values']} of {len(m.rows)} hold values")
    return 0


def cmd_filter(a) -> int:
    from .prepare import filter as filt
    from .prepare import layout
    cfg = _config(a)
    m = layout.read(a.dir)
    counts = filt.apply(m, a.where)
    layout.write(m)
    print(f"kept {counts['kept']} of {counts['rows']}")
    for why, n in counts["rejected_by"].items():
        print(f"  {n:6d}  {why}")
    if a.sheets:
        from .prepare.sheets import write_sheets
        for p in write_sheets(m, cfg["prepare"]["sheets"]):
            print(f"-> {p}")
    return 0


def _config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=Path, default=None, metavar="FILE",
                   help="YAML overrides layered over config/<step>.yaml; top-level keys are step names")
    p.add_argument("--set", action="append", default=[], metavar="STEP.KEY.PATH=VALUE", help="one setting (YAML value)")


def parser() -> argparse.ArgumentParser:
    from .prepare.registry import ADAPTERS
    ap = argparse.ArgumentParser(prog="coverage-bench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="compare a synthetic dataset with a reference dataset")
    p.add_argument("synth_dir", type=Path)
    p.add_argument("ref_dir", type=Path)
    p.add_argument("-o", "--out-dir", type=Path, required=True)
    p.add_argument("--sformat", help="synthetic format name, or auto (run.formats.sformat)")
    p.add_argument("--rformat", help="reference format name, or auto (run.formats.rformat)")
    p.add_argument("--sopt", action="append", default=[], metavar="KEY=VALUE", help="synthetic format option")
    p.add_argument("--ropt", action="append", default=[], metavar="KEY=VALUE", help="reference format option")
    p.add_argument("-k", type=int, help="neighbours for the k-NN radii (run.metrics.k)")
    p.add_argument("--ref-sample", type=int, help="reference subsample size (run.metrics.ref_sample)")
    p.add_argument("--repeats", type=int, help="reference subsamples drawn (run.metrics.repeats)")
    p.add_argument("--seed", type=int, help="subsampling seed (run.metrics.seed)")
    p.add_argument("--cache-dir", type=Path, help="embedding cache directory (embed.cache.dir)")
    p.add_argument("--no-cache", action="store_true", help="embed everything again (embed.cache.enabled=false)")
    p.add_argument("--no-preview", action="store_true", help="skip the preview images (run.outputs.previews=false)")
    _config_args(p)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("domain", help="estimate the render-vs-photo direction from content-matched labels (config/domain.yaml)")
    p.add_argument("synth_dir", type=Path)
    p.add_argument("ref_dir", type=Path)
    p.add_argument("-o", "--out", type=Path, required=True, help="directions file to write (.npz, with a .json beside it)")
    p.add_argument("--fit", help="comma-separated labels to estimate from (domain.fit_labels)")
    p.add_argument("--holdout", help="comma-separated labels to check on (domain.holdout_labels); empty for none")
    p.add_argument("--n-directions", type=int, help="directions to estimate (domain.n_directions)")
    p.add_argument("--sformat", help="synthetic format name, or auto")
    p.add_argument("--rformat", help="reference format name, or auto: the space the directions live in")
    p.add_argument("--sopt", action="append", default=[], metavar="KEY=VALUE", help="synthetic format option")
    p.add_argument("--ropt", action="append", default=[], metavar="KEY=VALUE", help="reference format option")
    p.add_argument("--cache-dir", type=Path, help="embedding cache directory (embed.cache.dir)")
    _config_args(p)
    p.set_defaults(fn=cmd_domain)

    p = sub.add_parser("preview", help="draw a finished run's preview images again (config/preview.yaml)")
    p.add_argument("run_dir", type=Path)
    _config_args(p)
    p.set_defaults(fn=cmd_preview)

    p = sub.add_parser("formats", help="list formats, conversions, adapters, annotators and embedders")
    p.set_defaults(fn=cmd_formats)

    p = sub.add_parser("prepare", help="adapt a raw reference download into image-manifest-v1")
    psub = p.add_subparsers(dest="adapter", required=True)
    for name, cls in ADAPTERS.items():
        q = psub.add_parser(name, help=_first_line(sys.modules[cls.__module__]), argument_default=argparse.SUPPRESS,
                            description=f"Unset flags fall back to config/prepare.yaml adapters.{name}.")
        q.add_argument("--src", type=Path, required=True, help="the raw download")
        q.add_argument("--out", type=Path, required=True, help="the prepared directory to create")
        q.add_argument("--force", action="store_true", help="replace an existing prepared directory")
        cls.add_arguments(q)
        q.add_argument("--config", type=Path, default=None, metavar="FILE", help="YAML overrides, keys are step names")
        q.add_argument("--set", action="append", default=[], metavar="STEP.KEY.PATH=VALUE", help="one setting")
    p.set_defaults(fn=cmd_prepare)

    p = sub.add_parser("annotate", help="add an annotator's columns to a prepared directory")
    p.add_argument("dir", type=Path)
    p.add_argument("annotator")
    p.add_argument("--all", action="store_true", help="annotate every row, not only kept rows")
    p.add_argument("--force", action="store_true", help="replace values made by another model revision or settings")
    p.add_argument("--opt", action="append", default=[], metavar="KEY=VALUE",
                   help="annotator setting, over config/prepare.yaml annotators.<name>")
    _config_args(p)
    p.set_defaults(fn=cmd_annotate)

    p = sub.add_parser("filter", help="recompute kept/reason from predicates over the manifest's columns")
    p.add_argument("dir", type=Path)
    p.add_argument("--where", action="append", default=[], metavar="'COLUMN OP VALUE'")
    p.add_argument("--sheets", action="store_true", help="write contact sheets of kept and rejected rows")
    _config_args(p)
    p.set_defaults(fn=cmd_filter)

    p = sub.add_parser("config", help="print the resolved settings")
    p.add_argument("step", nargs="*", help="steps to print (default: all)")
    _config_args(p)
    p.set_defaults(fn=cmd_config)
    return ap


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    try:
        return a.fn(a)
    except (ValueError, FileNotFoundError) as e:      # FormatError, LayoutError, FilterError, ConfigError, ...
        print(f"coverage-bench: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
