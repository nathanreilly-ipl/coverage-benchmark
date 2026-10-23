"""Predicates over manifest columns, and the filter stage.

A predicate is `COLUMN OP VALUE`, OP one of == != < <= > >= in. The ordering operators compare
numbers; == and != compare numbers when both sides parse as numbers and strings otherwise; `in`
takes a comma-separated list. Quotes around VALUE are stripped.

Filtering recomputes `kept` and `reason` for every row from the predicates given, so a rerun with a
new threshold replaces the previous decision. A row's reason lists every predicate it fails; an
empty value fails as `missing <column>`. A predicate naming a column the manifest lacks is an
error, never a pass.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from .layout import Manifest

_PRED = re.compile(r"^\s*(?P<col>[^\s=!<>]+)\s*(?P<op>==|!=|<=|>=|<|>|\bin\b)\s*(?P<val>.*?)\s*$")
ORDERING = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}


class FilterError(ValueError):
    pass


def _number(s: str) -> float | None:
    try:
        return float(s)
    except ValueError:
        return None


@dataclass(frozen=True)
class Predicate:
    column: str
    op: str
    value: str
    text: str

    def failure(self, row: dict[str, str]) -> str | None:
        """None when the row passes, else the reason it fails."""
        v = row.get(self.column, "")
        if v == "":
            return f"missing {self.column}"
        if self.op in ORDERING:
            a, b = _number(v), _number(self.value)
            if a is None:
                return f"non-numeric {self.column}"
            ok = ORDERING[self.op](a, b)
        elif self.op == "in":
            ok = v in {x.strip() for x in self.value.split(",")}
        else:
            a, b = _number(v), _number(self.value)
            same = (a == b) if a is not None and b is not None else (v == self.value)
            ok = same if self.op == "==" else not same
        return None if ok else f"fails {self.text}"


def parse(text: str) -> Predicate:
    m = _PRED.match(text)
    if not m or not m["val"]:
        raise FilterError(f"cannot parse predicate {text!r}; expected COLUMN OP VALUE with OP in == != < <= > >= in")
    val = m["val"]
    if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
        val = val[1:-1]
    if m["op"] in ORDERING and _number(val) is None:
        raise FilterError(f"{text!r}: {m['op']} needs a number, got {val!r}")
    return Predicate(m["col"], m["op"], val, f"{m['col']} {m['op']} {val}")


def check_columns(preds: list[Predicate], columns) -> None:
    missing = sorted({p.column for p in preds} - set(columns))
    if missing:
        raise FilterError(f"no column(s) {', '.join(missing)}; the manifest has: {', '.join(columns)}")


def failures(preds: list[Predicate], row: dict[str, str]) -> list[str]:
    return [f for p in preds if (f := p.failure(row)) is not None]


def apply(m: Manifest, wheres: list[str]) -> dict:
    """Recompute kept/reason on every row and append the filter record; returns the counts."""
    preds = [parse(w) for w in wheres]
    check_columns(preds, m.columns)
    rejected_by: Counter = Counter()
    for row in m.rows:
        why = failures(preds, row)
        row["kept"] = "0" if why else "1"
        row["reason"] = "; ".join(why)
        rejected_by.update(why)
    counts = {"rows": len(m.rows), "kept": sum(r["kept"] == "1" for r in m.rows),
              "rejected_by": dict(rejected_by.most_common())}
    m.record("filter", "filter", predicates=[p.text for p in preds], counts=counts)
    return counts
