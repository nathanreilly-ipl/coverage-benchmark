"""The run's covered/uncovered decision scored against a person's answers.

Answers are split as evalset.side does: ratings 1-2 (and the earlier scale's uncovered) are
uncovered, 4-5 (and covered) are covered; 3 (and unsure) and not-a-room-view are left out.

The headline is recall of uncovered photos: of the photos the person judged uncovered, the share
the run also calls uncovered. Finding what the synthetic set misses is what the benchmark is for,
so it is held to recall above TARGET. Precision says how many of the run's uncovered calls the
person agrees with. Intervals are Wilson 95% intervals over the photos answered. A table of each
rating against the run's decision shows where along the scale the run's calls change. Look at the
score once labelling is done: it says which answered photos the run got wrong.
"""

from __future__ import annotations

import math
from collections import Counter

from .evalset import KINDS, EvalSet, kind, rating, side

TARGET = 0.95
KIND_NAMES = {"1": "1 (not covered)", "2": "2", "3": "3 (neutral, unsure)", "4": "4", "5": "5 (fully covered)",
              "covered": "covered (earlier scale)", "uncovered": "uncovered (earlier scale)",
              "not_a_room_view": "not a room view"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion k/n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"value": k / n if n else None, "low": lo, "high": hi, "k": k, "n": n}


def score(es: EvalSet, answers: dict[str, dict] | None = None) -> dict:
    """The run scored against `answers` (photo id -> answer; default: every answer that counts now)."""
    answers = es.answers() if answers is None else answers
    cells = {(h, m): [] for h in ("uncovered", "covered") for m in ("uncovered", "covered")}
    by_kind = {k: {"run uncovered": 0, "run covered": 0} for k in KINDS}
    for ref, rec in answers.items():
        i = es.row(ref)
        run = "covered" if es.covered[i] else "uncovered"
        by_kind[kind(rec)][f"run {run}"] += 1
        if side(rec) is not None:
            cells[(side(rec), run)].append((i, rec))
    tp, fn = len(cells[("uncovered", "uncovered")]), len(cells[("uncovered", "covered")])
    fp, tn = len(cells[("covered", "uncovered")]), len(cells[("covered", "covered")])
    recall = _rate(tp, tp + fn)
    decided = "met" if recall["n"] and recall["low"] > TARGET else "not met" if recall["n"] and recall["high"] <= TARGET \
        else "not decided yet"

    def rows(entries: list, order) -> list[dict]:
        return sorted(({"ref": es.ref_ids[i], "answer": KIND_NAMES[kind(rec)], "rating": rating(rec),
                        "label": es.ref_labels[i], "category": es.ref_categories[i] if es.ref_categories else None,
                        "margin": float(es.margin[i]), "nearest": es.syn_ids[es.shown[i, 0]]} for i, rec in entries),
                      key=order)

    # the plainest disagreements first. Misses: lowest rating (the earlier scale's uncovered between 1
    # and 2), then the run's surest covered call (smallest margin). False alarms: highest rating, then
    # the run's surest uncovered call (largest margin).
    missed = rows(cells[("uncovered", "covered")], lambda r: (r["rating"] or 1.5, r["margin"]))
    false_alarms = rows(cells[("covered", "uncovered")], lambda r: (-(r["rating"] or 4.5), -r["margin"]))

    # matching images picked; for covered answers, where the match came among the images shown (1 =
    # the nearest), which says how often the nearest image could stand in for an unpicked match
    places = Counter(es.match(es.row(ref), rec)[0] + 1 for ref, rec in answers.items()
                     if rec.get("match") is not None and side(rec) == "covered")
    matches = {"picked": sum(rec.get("match") is not None for rec in answers.values()),
               "covered_picked": sum(places.values()), "covered": fp + tn,
               "place": {k: places[k] for k in sorted(places)}}

    p = es.progress()
    return {"run": str(es.run_dir), "show": es.show, "photos": p["total"], "answered": len(answers),
            "by_answer": {k: sum(kind(r) == k for r in answers.values()) for k in KINDS}, "stale": p["stale"],
            "by_rating": {k: v for k, v in by_kind.items() if sum(v.values())},
            "confusion": {"person uncovered, run uncovered": tp, "person uncovered, run covered": fn,
                          "person covered, run uncovered": fp, "person covered, run covered": tn},
            "recall": recall, "precision": _rate(tp, tp + fp), "agreement": _rate(tp + tn, tp + fn + fp + tn),
            "target": TARGET, "target_met": decided, "matches": matches,
            "missed": missed, "false_alarms": false_alarms}


def snapshot(es: EvalSet, every: int = 10) -> dict:
    """Recall and precision for the labelling page, as they stood when the number of answered photos
    last reached a multiple of `every` (EvalSet.checkpoint), so no single answer or revision moves
    them and the run's call on any one photo cannot be read off a change."""
    n, answers = es.checkpoint(every)
    answered = es.progress()["answered"]
    out = {"every": every, "at": n, "answered": answered, "next": (max(answered, n) // every + 1) * every,
           "target": TARGET, "recall": None, "precision": None, "target_met": None}
    if n:
        s = score(es, answers)
        out.update(recall=s["recall"], precision=s["precision"], target_met=s["target_met"])
    return out


def text(s: dict) -> str:
    def rate(r: dict) -> str:
        if r["value"] is None:
            return "-"
        return f"{r['value']:.3f} ({r['k']}/{r['n']}; 95% interval {r['low']:.3f}-{r['high']:.3f})"

    a, c = s["by_answer"], s["confusion"]
    lines = [f"{s['run']}: {s['show']} synthetic images shown per photo",
             f"answered {s['answered']} of {s['photos']} photos: "
             + ", ".join(f"{KIND_NAMES[k]} {a[k]}" for k in KINDS if a[k] or k[0].isdigit()),
             "  scored as uncovered: 1-2 (and uncovered); covered: 4-5 (and covered); 3, unsure and not a room "
             "view are left out"]
    if s["stale"]:
        lines.append(f"  {s['stale']} photos were answered about other images (an earlier state of the run) "
                     "and are asked again")
    lines += ["",
              f"{'':24s}{'run: uncovered':>16s}{'run: covered':>14s}",
              f"{'person: uncovered':24s}{c['person uncovered, run uncovered']:16d}{c['person uncovered, run covered']:14d}",
              f"{'person: covered':24s}{c['person covered, run uncovered']:16d}{c['person covered, run covered']:14d}",
              "",
              f"recall of uncovered photos:     {rate(s['recall'])}",
              f"  target above {s['target']:.2f}: {s['target_met']}",
              f"precision of uncovered photos:  {rate(s['precision'])}",
              f"agreement:                      {rate(s['agreement'])}",
              "",
              f"{'answer':28s}{'run: uncovered':>16s}{'run: covered':>14s}{'share uncovered':>17s}"]
    for k, v in s["by_rating"].items():
        n = v["run uncovered"] + v["run covered"]
        lines.append(f"{KIND_NAMES[k]:28s}{v['run uncovered']:16d}{v['run covered']:14d}{v['run uncovered'] / n:17.2f}")
    m = s["matches"]
    lines += ["", f"matching image picked for {m['picked']} answers, {m['covered_picked']} of the {m['covered']} "
              "judged covered" + (": its place among the images shown (1 = nearest) "
                                  + " · ".join(f"{k}: {v}" for k, v in m["place"].items()) if m["place"] else "")]
    for key, what in (("missed", "missed: judged uncovered, the run calls them covered"),
                      ("false_alarms", "false alarms: judged covered, the run calls them uncovered")):
        lines += ["", f"{what} ({len(s[key])})"]
        lines += [f"  {r['ref']:24s} {r['answer']:26s} {r['label'] or '':24s} {r['category'] or '':12s} "
                  f"margin {r['margin']:.2f}  nearest {r['nearest']}" for r in s[key]]
    return "\n".join(lines)
