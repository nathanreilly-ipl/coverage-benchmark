"""The adapt and annotate stages (filter lives in filter.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from . import layout
from .base import Adapter, Annotator


class AnnotateError(ValueError):
    pass


def adapt(adapter: Adapter, out: Path, force: bool = False) -> layout.Manifest:
    m = layout.create(out, adapter.source_root, list(adapter.rows()), adapter.columns(), force=force)
    m.record("adapt", adapter.name, options={k: v for k, v in adapter.opts.items()},
             src=str(adapter.src.resolve()), counts={"rows": len(m.rows)})
    layout.write(m)
    return m


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def annotate(m: layout.Manifest, annotator: Annotator, all_rows: bool = False, force: bool = False,
             log: Callable = print) -> dict:
    """Fill the annotator's columns for kept rows (every row with `all_rows`) that lack them.
    Values stored by a different model revision or settings are an error unless `force`, which
    clears them first."""
    cols = [f"{annotator.name}.{c}" for c in annotator.columns]
    ident = annotator.identity()
    prev = m.last_record("annotate", annotator.name)
    if prev is not None and prev["identity"] != ident:
        if not force:
            raise AnnotateError(f"{annotator.name} columns were made by {prev['identity']}, not {ident}; "
                                "pass --force to replace them")
        for r in m.rows:
            for c in cols:
                r[c] = ""
    m.add_columns(cols)
    targets = [r for r in (m.rows if all_rows else m.kept()) if any(r[c] == "" for c in cols)]
    log(f"  {annotator.name}: annotating {len(targets)} rows ({'all' if all_rows else 'kept'} rows lacking values)")
    if targets:
        annotator.bind(m.root)
        values = annotator.annotate([m.image_path(r) for r in targets])
        for r, v in zip(targets, values, strict=True):
            for c in annotator.columns:
                r[f"{annotator.name}.{c}"] = _fmt(v[c])
    counts = {"annotated": len(targets), "rows_with_values": sum(all(r[c] != "" for c in cols) for r in m.rows)}
    m.record("annotate", annotator.name, identity=ident, provenance=annotator.provenance(),
             scope="all" if all_rows else "kept", counts=counts)
    layout.write(m)
    return counts
