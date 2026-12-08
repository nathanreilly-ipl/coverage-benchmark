"""A finished run's reference photos, each with the synthetic rows nearest to it in the run's final
space, and the answers a person has given about them.

Neighbours: the vectors the run measured (embeddings/*.npz, adapted when the run was) under the
run's reference format's distance, through the same k-NN code (metrics/knn.py). Loading checks that
every photo's nearest synthetic row and covered/uncovered decision reproduce the run's
reference_coverage.csv, so the images shown are the ones the decision was made on.

Answers: <run>/human_eval/answers.jsonl, one JSON line per answer, appended and never rewritten. A
line names the photo, the answer and the synthetic rows shown (ids, nearest first), and counts only
while those are still the rows this run shows for the photo: a run measured again with other vectors
does not inherit answers given about other images. The last line that counts is the answer, so
answering again revises.

An answer is a rating or a verdict. A rating (the default scale) runs from 1, nothing covers the
photo, to 5, a synthetic image matches it as closely as is reasonably possible; 3 is neutral, the
same as unsure. A verdict (the earlier scale) is covered, uncovered or unsure. Either side counts
the same way for scoring: ratings 1-2 and uncovered are uncovered, 4-5 and covered are covered, 3
and unsure are neither. not_a_room_view, on both scales, says the photo should not be in the
reference at all.

A line can also name the matching image, picked on the page before answering: `match`, one of the
synthetic rows shown, and for a row of several renders (a scene) `match_render`, which of them. It
is kept whatever the answer; it is a pair (photo, synthetic image) only where the answer is covered.

Order: photos come up in one fixed random order (a hash of the photo id), skipping answered ones.
The answered photos are then a uniform sample of the reference at any point, and runs on the same
reference ask about the same photos first.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

RATINGS = (1, 2, 3, 4, 5)                  # 1 not covered at all, 3 neutral (unsure), 5 fully covered
VERDICTS = ("covered", "uncovered", "unsure", "not_a_room_view")
SCALES = ("rating", "verdict")             # what the page asks for: ratings 1-5 (default) or verdicts
KINDS = ("1", "2", "3", "4", "5", "covered", "uncovered", "not_a_room_view")   # answers as counted
EVAL_DIR = "human_eval"
ANSWERS = "answers.jsonl"
DEFAULT_SHOW = 8
ORDER_KEY = "coverage-eval/0"


class EvalError(ValueError):
    """A run the tool cannot ask about, or an answer it cannot take."""


def rating(rec: dict) -> int | None:
    """The answer on the 1-5 scale, where it has one: a rating, or unsure as 3."""
    return rec["rating"] if rec.get("rating") is not None else 3 if rec.get("verdict") == "unsure" else None


def side(rec: dict) -> str | None:
    """covered or uncovered, as the answer is scored; None for neutral (3, unsure) and not a room view."""
    r = rating(rec)
    if r is not None:
        return "uncovered" if r <= 2 else "covered" if r >= 4 else None
    return rec["verdict"] if rec.get("verdict") in ("covered", "uncovered") else None


def kind(rec: dict) -> str:
    """The answer as counted and shown: "1".."5" (unsure as "3"), covered, uncovered or not_a_room_view."""
    r = rating(rec)
    return str(r) if r is not None else rec["verdict"]


def order_key(ref_id: str) -> str:
    return hashlib.sha256(f"{ORDER_KEY}:{ref_id}".encode()).hexdigest()


@dataclass
class EvalSet:
    run_dir: Path
    report: dict
    ref_ids: list[str]
    ref_labels: list[str]
    ref_categories: list[str] | None
    ref_images: list[Path]
    syn_ids: list[str]
    syn_images: list[list[Path]]     # per synthetic row: its image, or every render of its scene
    shown: np.ndarray                # (n_ref, show) synthetic rows, nearest first
    covered: np.ndarray              # the run's decision per photo: scoring only, never sent to the page
    margin: np.ndarray               # nearest-synthetic distance / radius: scoring only
    order: list[int]                 # reference rows in the order they are asked about
    fingerprint: str                 # of the run's saved vectors, recorded with every answer
    records: list[dict] = field(default_factory=list)
    answers_path: Path | None = None # where answers go (default: <run>/human_eval/answers.jsonl)
    row_tags: list[dict] | None = None   # per reference row, fields written into its answers (a batch)

    def __post_init__(self):
        self._index = {r: i for i, r in enumerate(self.ref_ids)}
        self._shown_ids = [[self.syn_ids[j] for j in row] for row in self.shown]
        self._position = {i: p for p, i in enumerate(self.order, 1)}

    @property
    def path(self) -> Path:
        return self.answers_path or self.run_dir / EVAL_DIR / ANSWERS

    @property
    def show(self) -> int:
        return self.shown.shape[1]

    def row(self, ref_id: str) -> int:
        if ref_id not in self._index:
            raise EvalError(f"{ref_id!r} is not a reference photo of this run")
        return self._index[ref_id]

    def position(self, i: int) -> int:
        """Where reference row i comes in the asking order, from 1."""
        return self._position[i]

    def shown_ids(self, i: int) -> list[str]:
        return self._shown_ids[i]

    def answers(self) -> dict[str, dict]:
        """Photo id -> its answer: the last line given about the rows this run shows for it."""
        out = {}
        for rec in self.records:
            i = self._index.get(rec["ref"])
            if i is not None and rec["shown"] == self._shown_ids[i]:
                out[rec["ref"]] = rec
        return out

    def checkpoint(self, every: int) -> tuple[int, dict[str, dict]]:
        """(n, answers) as they stood when the number of photos answered last reached a new multiple
        of `every` (n), replaying the answers in the order given; (0, {}) before the first. Answers
        given since, revisions included, show only at the next multiple."""
        now, best = {}, (0, {})
        for rec in self.records:
            i = self._index.get(rec["ref"])
            if i is None or rec["shown"] != self._shown_ids[i]:
                continue
            now[rec["ref"]] = rec
            if len(now) % every == 0 and len(now) > best[0]:
                best = (len(now), dict(now))
        return best

    def stale(self) -> int:
        """Photos answered only about other images (an earlier state of the run): asked again."""
        return len({rec["ref"] for rec in self.records} - set(self.answers()))

    def queue(self, n: int) -> list[int]:
        """The next `n` unanswered reference rows, in the asking order."""
        done = self.answers()
        return [i for i in self.order if self.ref_ids[i] not in done][:n]

    def match(self, i: int, rec: dict) -> tuple[int, int] | None:
        """Where an answer's matching image is among those shown for reference row i: (place among
        the rows shown, from 0; render within the row, from 0), or None."""
        if rec.get("match") not in self._shown_ids[i]:
            return None
        return self._shown_ids[i].index(rec["match"]), rec.get("match_render") or 0

    def answer(self, ref_id: str, verdict: str | None = None, rating: int | None = None,
               seconds: float | None = None, match: tuple[int, int] | None = None) -> dict:
        """Append one answer: a `rating` (1-5) or a `verdict` (VERDICTS), not both, and optionally
        the matching image, as (place among the rows shown, render within the row), both from 0."""
        if (verdict is None) == (rating is None):
            raise EvalError("an answer is a rating or a verdict")
        if rating is not None and (isinstance(rating, bool) or rating not in RATINGS):
            raise EvalError(f"rating {rating!r}: one of {', '.join(map(str, RATINGS))}")
        if verdict is not None and verdict not in VERDICTS:
            raise EvalError(f"verdict {verdict!r}: one of {', '.join(VERDICTS)}")
        i = self.row(ref_id)
        picked = {}
        if match is not None:
            if not (isinstance(match, (list, tuple)) and len(match) == 2
                    and all(isinstance(v, int) and not isinstance(v, bool) for v in match)):
                raise EvalError(f"match {match!r}: [place among the images shown, render], both from 0")
            t, m = match
            renders = len(self.syn_images[self.shown[i, t]]) if 0 <= t < self.show else 0
            if not 0 <= m < renders:
                raise EvalError(f"match {list(match)}: not one of the images shown for {ref_id}")
            picked = {"match": self._shown_ids[i][t], **({"match_render": m} if renders > 1 else {})}
        rec = {"ref": ref_id, **({"rating": rating} if rating is not None else {"verdict": verdict}),
               **(self.row_tags[i] if self.row_tags else {}), "shown": self._shown_ids[i], **picked,
               "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               "seconds": None if seconds is None else round(float(seconds), 1), "run": self.fingerprint}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        self.records.append(rec)
        return rec

    def progress(self) -> dict:
        a = self.answers()
        n = Counter(kind(r) for r in a.values())
        return {"total": len(self.ref_ids), "answered": len(a), "remaining": len(self.ref_ids) - len(a),
                "by_answer": {k: n[k] for k in KINDS}, "stale": self.stale()}


def read_answers(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError as e:
            raise EvalError(f"{path}:{n}: not a JSON line ({e}); fix or remove that line") from None
        if not isinstance(rec, dict) or not {"ref", "shown"} <= set(rec) or \
                not (rec.get("rating") in RATINGS or rec.get("verdict") in VERDICTS):
            raise EvalError(f"{path}:{n}: an answer needs ref, shown, and a rating (1-5) or a verdict")
        if rec.get("match") is not None and rec["match"] not in rec["shown"]:
            raise EvalError(f"{path}:{n}: the matching image {rec['match']!r} is not one of those shown")
        out.append(rec)
    return out


def _show(show: int | None, records: list[dict], path: Path) -> int:
    """How many synthetic rows to show: what earlier answers used (one number per run's answers)."""
    used = sorted({len(r["shown"]) for r in records})
    if show is None:
        show = used[0] if len(used) == 1 else DEFAULT_SHOW
    if used and used != [show]:
        raise EvalError(f"{path} holds answers given with {' and '.join(map(str, used))} synthetic images shown, "
                        f"not {show}: pass --show {used[0]} to go on with them, or move the file away to start again")
    return show


def _resolve(src: str, side: dict) -> Path:
    """An image path the run recorded: relative ones are relative to where the run was launched, so
    rebase them from the directory as the run was given it onto the directory it resolved to."""
    p = Path(src)
    if p.is_absolute():
        return p
    given = ((side.get("provenance") or {}).get("source") or {}).get("root")
    if given:
        try:
            return Path(side["dir"]) / p.relative_to(given)
        except ValueError:
            pass
    return p.resolve()


def _synthetic_images(rep: dict, ids: list[str], sources: list[str]) -> list[list[Path]]:
    """Per synthetic row, what to show: its image, or for a scene-corpus run averaged per scene
    (aggregate=mean, one row per scene) every render the scene's row was averaged from."""
    s = rep["synthetic"]
    if s["format"] == "scene-corpus" and (s["options"] or {}).get("aggregate") == "mean":
        from coverage_benchmark.formats.base import construct
        from coverage_benchmark.formats.synthetic.scene_corpus import SceneCorpus
        corpus = construct(SceneCorpus, Path(s["dir"]), s["options"])
        renders = {sc.id: [it.path for it in sc.renders] for sc in corpus.scenes}
        missing = [i for i in ids if i not in renders]
        if missing:
            raise EvalError(f"{s['dir']}: {len(missing)} scenes of the run are no longer there (first {missing[0]})")
        return [renders[i] for i in ids]
    return [[_resolve(src, s)] for src in sources]


def _distance(rep: dict) -> Callable:
    """The run's reference format's distance, from the format built as the run built it."""
    from coverage_benchmark.formats import registry
    from coverage_benchmark.formats.base import construct
    r = rep["reference"]
    cls = registry._by_name(r["format"], registry.RFORMATS)
    fmt = construct(cls, Path(r["dir"]), r["options"] or {}, cache_dir=None, log=lambda *_: None,
                    embed=rep["config"]["embed"])
    return fmt.distance


def nearest_rows(ref: np.ndarray, syn: np.ndarray, distance: Callable, n: int, chunk: int) -> np.ndarray:
    """(len(ref), n) synthetic rows nearest each reference row, nearest first, ties by row (as argmin)."""
    out = []
    for s in range(0, len(ref), chunk):
        D = np.asarray(distance(ref[s:s + chunk], syn))
        out.append(np.argsort(D, axis=1, kind="stable")[:, :n])
    return np.vstack(out)


def _fingerprint(run_dir: Path) -> str:
    h = hashlib.sha256()
    for name in ("synthetic.npz", "reference.npz"):
        h.update((run_dir / "embeddings" / name).read_bytes())
    return h.hexdigest()[:16]


def load(run_dir: Path, show: int | None = None, log: Callable = print) -> EvalSet:
    """The run in `run_dir` (a finished coverage-bench run), its answers, `show` synthetic rows per photo."""
    from coverage_benchmark import run as runlib
    from coverage_benchmark.metrics import knn
    from coverage_benchmark.preview import RunOutputs
    run_dir = Path(run_dir)
    if not (run_dir / "report.json").exists():
        raise EvalError(f"{run_dir}: no report.json; --run takes a finished coverage-bench run directory")
    out = RunOutputs.load(run_dir)
    rep = out.report
    if out.syn.sources is None or out.ref.sources is None:
        raise EvalError(f"{run_dir}: the run's embeddings record no image files")
    records = read_answers(run_dir / EVAL_DIR / ANSWERS)
    show = _show(show, records, run_dir / EVAL_DIR / ANSWERS)
    if not 1 <= show <= len(out.syn.ids):
        raise EvalError(f"--show {show}: between 1 and the run's {len(out.syn.ids)} synthetic rows")

    log(f"{run_dir.name}: nearest synthetic rows of {len(out.ref.ids)} photos in the run's space")
    distance = _distance(rep)
    k, chunk = rep["k"], rep["config"]["run"]["metrics"]["chunk"]
    full = knn.decide(out.ref.X, out.syn.X, distance, k, runlib.decision_rule(rep), rep["matched"]["ref_sample"], chunk)
    shown = nearest_rows(out.ref.X, out.syn.X, distance, show, chunk)
    nearest = [out.syn.ids[j] for j in full.nearest]
    bad = [i for i in range(len(out.ref.ids)) if nearest[i] != out.nearest_synthetic[i]
           or bool(full.covered[i]) != bool(out.covered[i]) or shown[i, 0] != full.nearest[i]]
    if bad:
        raise EvalError(f"{run_dir}: the saved vectors do not reproduce the run's decision for {len(bad)} photos "
                        f"(first {out.ref.ids[bad[0]]}); measure the run again")

    syn_images = _synthetic_images(rep, out.syn.ids, out.syn.sources)
    ref_images = [_resolve(src, rep["reference"]) for src in out.ref.sources]
    missing = [p for p in ref_images + [p for row in syn_images for p in row] if not p.exists()]
    if missing:
        raise EvalError(f"{len(missing)} images of the run are missing (first {missing[0]})")
    with np.errstate(divide="ignore", invalid="ignore"):
        margin = np.where(full.radius > 0, full.nearest_distance / full.radius, np.inf)
    return EvalSet(run_dir=run_dir, report=rep, ref_ids=out.ref.ids, ref_labels=out.ref.labels,
                   ref_categories=out.ref.categories, ref_images=ref_images, syn_ids=out.syn.ids,
                   syn_images=syn_images, shown=shown, covered=np.asarray(full.covered, dtype=bool),
                   margin=margin, order=sorted(range(len(out.ref.ids)), key=lambda i: order_key(out.ref.ids[i])),
                   fingerprint=_fingerprint(run_dir), records=records)
