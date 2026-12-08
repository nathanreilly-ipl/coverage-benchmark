"""coverage-iterate: rounds of human eval on Places365 photos alone, each round fitting directions to
remove from a run's space.

One sample of pool photos stands in for the synthetic set and another for the reference, so a pair
the person rates covered differs only by what they don't count against coverage, never by how an
image was made. Each round's space is the run's (its reference side, recovered by space.py) with
every direction learned so far removed.

    RUN_DIR/iterations/<name>/
      settings.yaml        what the iteration was started with (config/iterate.yaml, --set)
      space.npz            the run's reference-side transform, recovered and checked
      photos.npz           the pool photos used, raw vectors (reference set and synthetic candidates)
      sets.json            reference set split into training and test photos (asking order), candidates
      test_batches.jsonl   test batches: the same in every round
      state.json           the round and mode the page is in
      round_00/            round r: the run's space less round r's learned directions
        directions.npz     learned directions removed (none in round 0)
        train_batches.jsonl, train_answers.jsonl
        test_answers.jsonl answers given on the test batches while this round was current
        trained.json       what training found; written when it made round r+1
        run/               --export: the run measured again in this round's space

A batch draws `synthetic.size` candidates (like the run's synthetic set by category, or uniformly)
and asks about `batch` photos, nearest synthetic photos shown as coverage-eval shows them. Each
reference photo's covered decision is the run's k-NN decision against the batch's draw, with radii
from the whole reference set, in the round's space; the page never shows it. Training batches take
photos never asked before (then photos not asked this round) and, with train.balance, mix them
for both kinds of answer. The share from the stand-ins' categories (photos something can match)
follows the person's training answers so far: it is set so that about half should come out covered,
between 20% and 80%. Within each part, photos the round's space calls covered and photos it calls
uncovered alternate, since pairs the space calls covered but the person does not teach it most.
Test batches are fixed photos and draws, so rounds differ only by their space. A test answer
counts for every round that shows the same images for that photo, whichever round it was given in,
so testing one round scores the others too wherever their spaces agree.

synthetic.size can change while an iteration runs (--set synthetic.size=N, kept in settings.yaml
from then on): new batches draw that many, in the same mix of categories, from the candidates kept.
The settings in FIXED stay as the iteration started.

Training (the page's button, or --train): this round's answers rated 1-2 or 4-5 become pairs (photo
and picked match, else the nearest image shown, for 4-5; photo and nearest image for 1-2); the
directions (directions.py) go into round r+1. Nothing happens below train.min_answers or with fewer
than train.min_each on a side, or when no direction is stable.
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

from coverage_benchmark import config as configlib
from coverage_benchmark.adapt import orthonormal, remove, unit

from . import directions as dirs
from . import score
from .evalset import EvalError, EvalSet, _distance, _fingerprint, _resolve, nearest_rows, order_key, rating, \
    read_answers, side
from .space import RunSpace, recover, reference_format

ITER_DIR = "iterations"
DEFAULTS: dict = {
    "reference": {"size": 1000, "draw": "like_run", "test_share": 0.3},
    "synthetic": {"size": 100, "draw": "like_run", "candidates": 20},
    "batch": 10,
    "show": 8,
    "seed": 0,
    "photos": {"pool": None, "where": None},
    "train": {"min_answers": 30, "min_each": 10, "weight_of_4": 0.5, "balance": True, "max_directions": 3,
              "min_ratio": 1.0, "resamples": 200, "min_stability": 0.5, "significance": 0.05},
    "score_every": 10,
}
# set when an iteration starts; synthetic.size may change (new batches only)
FIXED = (("reference",), ("synthetic", "draw"), ("synthetic", "candidates"), ("batch",), ("show",), ("seed",),
         ("photos",))
SIZE = ("synthetic", "size")      # may change mid-iteration with --set: new batches only
INSIDE_SHARE = (0.2, 0.8)        # bounds on a training batch's share from the stand-ins' categories
DRAWS = ("like_run", "uniform")
MODES = ("train", "prompt", "test")


def settings(sets=(), config_dir: Path | None = None, check: bool = True) -> dict:
    """DEFAULTS < config/iterate.yaml < --set KEY.PATH=VALUE; `check`: validate them."""
    s = copy.deepcopy(DEFAULTS)
    f = Path(config_dir or configlib.CONFIG_DIR) / "iterate.yaml"
    if f.exists():
        try:
            s = configlib.merge(s, configlib._read(f), ("iterate",))
        except configlib.ConfigError as e:
            raise configlib.ConfigError(f"{f}: {e}") from None
    for item in sets:
        s = configlib.merge(s, configlib.parse_set(item), ("iterate",))
    return _validate(s) if check else s


def _validate(s: dict) -> dict:
    def check(cond, msg):
        if not cond:
            raise configlib.ConfigError(f"iterate: {msg}")
    pos = lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 1  # noqa: E731
    r, y, t = s["reference"], s["synthetic"], s["train"]
    check(pos(r["size"]) and pos(y["size"]) and pos(y["candidates"]), "reference.size, synthetic.size and "
          "synthetic.candidates must be integers >= 1")
    check(r["draw"] in DRAWS and y["draw"] in DRAWS, f"reference.draw and synthetic.draw: one of {', '.join(DRAWS)}")
    check(isinstance(r["test_share"], (int, float)) and 0 < r["test_share"] < 1, "reference.test_share: between 0 and 1")
    check(pos(s["batch"]) and pos(s["show"]) and pos(s["score_every"]), "batch, show and score_every: integers >= 1")
    check(s["show"] <= y["size"], "show: at most synthetic.size")
    check(isinstance(s["seed"], int), "seed: an integer")
    check(pos(t["min_each"]) and t["min_each"] >= 2 and pos(t["min_answers"]), "train.min_answers and min_each: "
          "integers, min_each at least 2")
    check(isinstance(t["weight_of_4"], (int, float)) and 0 <= t["weight_of_4"] <= 1, "train.weight_of_4: 0 to 1")
    check(isinstance(t["balance"], bool), "train.balance: true or false")
    check(pos(t["max_directions"]) and pos(t["resamples"]), "train.max_directions and resamples: integers >= 1")
    check(isinstance(t["min_ratio"], (int, float)) and t["min_ratio"] > 0, "train.min_ratio: above 0")
    check(isinstance(t["min_stability"], (int, float)) and 0 < t["min_stability"] <= 1, "train.min_stability: 0 to 1")
    check(isinstance(t["significance"], (int, float)) and 0 < t["significance"] < 1, "train.significance: 0 to 1")
    return s


def _allot(counts: dict, total: int) -> dict:
    """`total` split in proportion to `counts`, by largest remainder."""
    n = sum(counts.values())
    raw = {k: total * v / n for k, v in counts.items()}
    out = {k: int(np.floor(x)) for k, x in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), str(k)))[:total - sum(out.values())]:
        out[k] += 1
    return {k: v for k, v in out.items() if v}


_overlay = configlib.overlay      # `base` with every value `over` holds for a key `base` has


def _paths(d: dict, pre: tuple = ()):
    for k, v in d.items():
        if isinstance(v, dict) and v:
            yield from _paths(v, pre + (k,))
        else:
            yield pre + (k,)


def _get(d: dict, path: tuple):
    for k in path:
        d = d[k]
    return d


def _set(d: dict, path: tuple, v) -> None:
    for k in path[:-1]:
        d = d[k]
    d[path[-1]] = v


def _deal(groups, n: int) -> list:
    """Up to n items, taken in turn from each of `groups` (in their order) until they run out."""
    its, out = [iter(g) for g in groups], []
    while len(out) < n and its:
        for it in list(its):
            x = next(it, None)
            if x is None:
                its.remove(it)
            elif len(out) < n:
                out.append(x)
    return out


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def _append(path: Path, rec: dict) -> None:
    with open(path, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


class Iteration:
    """One iteration of a run: its photos, rounds and the page's current EvalSet (`es`)."""

    def __init__(self, run_dir: Path, name: str = "places365", sets=(), log: Callable = print,
                 config_dir: Path | None = None):
        self.run_dir, self.name, self.log = Path(run_dir), name, log
        if not (self.run_dir / "report.json").exists():
            raise EvalError(f"{self.run_dir}: no report.json; --run takes a finished coverage-bench run directory")
        self.report = json.loads((self.run_dir / "report.json").read_text())
        self.dir = self.run_dir / ITER_DIR / name
        exists = (self.dir / "settings.yaml").exists()
        current = settings(sets, config_dir, check=not exists)      # an existing one: checked once merged
        if exists:
            stored = yaml.safe_load((self.dir / "settings.yaml").read_text())
            given = {q for item in sets for q in _paths(configlib.parse_set(item))}
            clash = sorted(".".join(f) for f in FIXED for q in given if q[:len(f)] == f or f[:len(q)] == q)
            if clash:
                raise EvalError(f"{self.dir} was started with its own {', '.join(clash)}; "
                                "those stay as they were (start another with --name)")
            merged = copy.deepcopy(current)
            for f in FIXED:
                if _get(stored, f) != _get(current, f):
                    log(f"  {name}: keeping {'.'.join(f)} as the iteration started ({_get(stored, f)})")
                _set(merged, f, copy.deepcopy(_get(stored, f)))
            size = SIZE in given or ("synthetic",) in given
            if not size:                                   # the size it runs with, unless --set changes it
                merged["synthetic"]["size"] = stored["synthetic"]["size"]
            self.settings = _validate(merged)
            if size and stored["synthetic"]["size"] != merged["synthetic"]["size"]:
                log(f"  {name}: new batches draw {merged['synthetic']['size']} stand-ins "
                    f"(was {stored['synthetic']['size']})")
                stored["synthetic"]["size"] = merged["synthetic"]["size"]
                self._size_changed = stored
        else:
            self.settings = current
            self._create()
        sets_ = json.loads((self.dir / "sets.json").read_text())
        if sets_["run"] != _fingerprint(self.run_dir):
            raise EvalError(f"{self.run_dir} was measured again since {self.dir} started; start another with --name")
        self.space = RunSpace.load(self.dir / "space.npz")
        z = np.load(self.dir / "photos.npz")
        self.ids, self.labels, self.cats = z["ids"].tolist(), z["labels"].tolist(), z["categories"].tolist()
        self.images = [Path(p) for p in z["sources"].tolist()]
        self.raw = z["X"]
        self.row = {i: n for n, i in enumerate(self.ids)}
        self.train_ids, self.test_ids = sets_["train"], sets_["test"]
        self.ref_ids = sets_["reference"]
        self.ref_rows = np.array([self.row[i] for i in self.ref_ids])
        self.ref_pos = {i: n for n, i in enumerate(self.ref_ids)}
        self.candidates = sets_["candidates"]
        size, kept = self.settings["synthetic"]["size"], sets_["quota"]
        self.quota = kept if sum(kept.values()) == size else _allot(kept, size)   # the same mix, at this size
        short = [c for c, q in self.quota.items() if len(self.candidates.get(c, [])) < q]
        if short:
            raise EvalError(f"synthetic.size {size}: more stand-ins of {', '.join(short)} than the iteration "
                            f"kept candidates for (started at {sum(kept.values())})")
        if getattr(self, "_size_changed", None):         # checked: keep it for the next start
            (self.dir / "settings.yaml").write_text(yaml.safe_dump(self._size_changed, sort_keys=False))
        self.distance = _distance(self.report)
        self.k, self.chunk = self.report["k"], self.report["config"]["run"]["metrics"]["chunk"]
        from coverage_benchmark import run as runlib
        self.rule = runlib.decision_rule(self.report)    # the run's per-photo decision, on the stand-ins' sizes
        self._vectors: dict[int, np.ndarray] = {}
        self._decisions: dict[tuple, tuple] = {}
        st = json.loads((self.dir / "state.json").read_text())
        self.round, self.mode = st["round"], st["mode"]
        self.es = self._evalset(self.round, self._es_mode())

    # ---- creation ----

    def _create(self) -> None:
        s, rep, log = self.settings, self.report, self.log
        log(f"{self.run_dir.name}: starting iteration {self.name}")
        space = recover(self.run_dir, rep, log)
        log(f"  the run's space: {len(space.D)} direction(s) removed{', centred' if space.mu is not None else ''}; "
            f"its reference vectors reproduced to {space.error:.1g}")
        a = rep["config"]["run"]["adapt"]
        pool_dir = s["photos"]["pool"] or ((rep.get("adaptation") or {}).get("pool") or {}).get("dir") or a["pool"]
        if not pool_dir:
            raise EvalError("the run has no adaptation pool; set photos.pool to a prepared photo directory")
        fmt = reference_format(rep, configlib.resolve_path(pool_dir), s["photos"]["where"] or a["pool_where"], log)
        items = fmt.reference_items()
        run_ref = set(np.load(self.run_dir / "embeddings" / "reference.npz")["sources"].tolist())
        run_ref = {str(_resolve(p, rep["reference"])) for p in run_ref}
        items = [it for it in items if str(it.path) not in run_ref]
        table = None
        if rep["config"]["run"]["categories"]:
            from coverage_benchmark import categories
            table = categories.load(configlib.resolve_path(rep["config"]["run"]["categories"]))
        cats = table.map(fmt.label_source, [it.label for it in items]) if table else ["n/a"] * len(items)
        log(f"  pool {fmt.root}: {len(items)} photos")
        rng = np.random.default_rng(s["seed"])

        # the reference set
        size = s["reference"]["size"]
        if size + s["synthetic"]["size"] > len(items):
            raise EvalError(f"the pool has {len(items)} photos, fewer than reference.size + synthetic.size")
        by_label: dict = {}
        for n, it in enumerate(items):
            by_label.setdefault(it.label, []).append(n)
        chosen: list[int] = []
        if s["reference"]["draw"] == "like_run":
            run_labels = Counter(np.load(self.run_dir / "embeddings" / "reference.npz")["labels"].tolist())
            short = {}
            for lab, q in _allot(run_labels, size).items():
                have = by_label.get(lab, [])
                chosen += rng.choice(have, min(q, len(have)), replace=False).tolist() if have else []
                if len(have) < q:
                    short[lab] = q - len(have)
            if short:
                log(f"  the pool lacks {sum(short.values())} photos the run's reference mix asks for "
                    f"({', '.join(f'{k} {v}' for k, v in sorted(short.items()))}); drawn uniformly instead")
        left = np.setdiff1d(np.arange(len(items)), chosen)
        chosen += rng.choice(left, size - len(chosen), replace=False).tolist()
        ref = set(chosen)

        # the synthetic candidates
        rest = [n for n in range(len(items)) if n not in ref]
        syn_cats = np.load(self.run_dir / "embeddings" / "synthetic.npz")
        syn_cats = syn_cats["categories"].tolist() if "categories" in syn_cats.files else None
        per = s["synthetic"]["candidates"]
        if s["synthetic"]["draw"] == "like_run" and syn_cats:
            quota = _allot(Counter(syn_cats), s["synthetic"]["size"])
            groups = {c: [n for n in rest if cats[n] == c] for c in quota}
            short = {c: q - len(groups[c]) for c, q in quota.items() if len(groups[c]) < q}
            if short:                    # such as the run's unmapped (n/a) rows, when every pool label maps
                log(f"  too few pool photos of {', '.join(f'{c} ({len(groups[c])} for {quota[c]})' for c in short)}; "
                    "the rest of those draws are photos of other categories")
                quota = {c: q - short.get(c, 0) for c, q in quota.items() if q - short.get(c, 0)}
                quota["*"] = sum(short.values())
                groups["*"] = [n for n in rest if cats[n] not in quota]
        else:
            if s["synthetic"]["draw"] == "like_run":
                log("  the run's synthetic rows have no categories (run.categories); synthetic photos drawn uniformly")
            quota, groups = {"all": s["synthetic"]["size"]}, {"all": rest}
        candidates = {}
        for c, q in quota.items():
            if len(groups[c]) < q:
                raise EvalError(f"the pool has {len(groups[c])} photos of category {c}, fewer than the {q} a draw needs")
            candidates[c] = rng.choice(groups[c], min(per * q, len(groups[c])), replace=False).tolist()

        # split, asking order, vectors
        ref_list = sorted(ref, key=lambda n: order_key(items[n].id))
        test = set(rng.choice(ref_list, round(s["reference"]["test_share"] * size), replace=False).tolist())
        used = ref_list + sorted({n for v in candidates.values() for n in v})
        log(f"  {len(ref_list)} reference photos ({len(test)} held out for testing), "
            f"{sum(map(len, candidates.values()))} synthetic candidates "
            f"({', '.join(f'{c} {q}' for c, q in quota.items())} per draw)")
        e = fmt.embed_reference(ids={items[n].id for n in used})
        at = {i: n for n, i in enumerate(e.ids)}
        rows = [at[items[n].id] for n in used]

        tmp = self.dir.with_name(f"{self.dir.name}.tmp{os.getpid()}")
        shutil.rmtree(tmp, ignore_errors=True)
        (tmp / "round_00").mkdir(parents=True)
        space.save(tmp / "space.npz")
        np.savez(tmp / "photos.npz", X=e.X[rows], ids=np.array([items[n].id for n in used]),
                 labels=np.array([items[n].label or "" for n in used]), categories=np.array([cats[n] for n in used]),
                 sources=np.array([str(items[n].path) for n in used]))
        (tmp / "sets.json").write_text(json.dumps({
            "created_at": _now(), "run": _fingerprint(self.run_dir), "pool": str(fmt.root),
            "reference": [items[n].id for n in ref_list],
            "train": [items[n].id for n in ref_list if n not in test], "test": [items[n].id for n in ref_list if n in test],
            "quota": quota, "candidates": {c: [items[n].id for n in v] for c, v in candidates.items()}}) + "\n")
        np.savez(tmp / "round_00" / "directions.npz", L=np.zeros((0, e.X.shape[1])))
        (tmp / "state.json").write_text(json.dumps({"round": 0, "mode": "train"}) + "\n")
        (tmp / "settings.yaml").write_text(yaml.safe_dump(self.settings, sort_keys=False))
        self.dir.parent.mkdir(parents=True, exist_ok=True)
        os.rename(tmp, self.dir)
        log(f"  written to {self.dir}")

    # ---- rounds and spaces ----

    def round_dir(self, r: int) -> Path:
        return self.dir / f"round_{r:02d}"

    def learned(self, r: int) -> np.ndarray:
        return np.load(self.round_dir(r) / "directions.npz")["L"]

    def vectors(self, r: int) -> np.ndarray:
        """Every photo in round r's space."""
        if r not in self._vectors:
            if len(self._vectors) >= 3:
                self._vectors.pop(next(iter(self._vectors)))
            self._vectors[r] = self.space.apply(self.raw, self.learned(r))
        return self._vectors[r]

    def _decision(self, r: int, kind: str, b: dict):
        """(covered, nearest row of the draw, its distance, radius) per reference photo, for batch b."""
        key = (r, kind, b["batch"])
        if key not in self._decisions:
            from coverage_benchmark.metrics import knn
            X = self.vectors(r)
            d = knn.decide(X[self.ref_rows], X[[self.row[i] for i in b["synthetic"]]], self.distance, self.k,
                           self.rule, None, self.chunk)
            self._decisions[key] = (d.covered, d.nearest, d.nearest_distance, d.radius)
        return self._decisions[key]

    def _batches(self, r: int, kind: str) -> list[dict]:
        return _jsonl(self.round_dir(r) / "train_batches.jsonl" if kind == "train" else self.dir / "test_batches.jsonl")

    def _answers_path(self, r: int, kind: str) -> Path:
        return self.round_dir(r) / f"{kind}_answers.jsonl"

    def _es_mode(self) -> str:
        return "test" if self.mode == "test" else "train"

    def _evalset(self, r: int, kind: str) -> EvalSet:
        """Every batch of round r's training (kind train) or of the test, one row per photo asked."""
        X, show = self.vectors(r), self.settings["show"]
        ref_ids, shown, covered, margin, tags, syn = [], [], [], [], [], {}
        for b in self._batches(r, kind):
            cov, _, dist, rad = self._decision(r, kind, b)
            srows = [self.row[i] for i in b["synthetic"]]
            sh = nearest_rows(X[[self.row[p] for p in b["photos"]]], X[srows], self.distance, show, self.chunk)
            for q, p in enumerate(b["photos"]):
                k = self.ref_pos[p]
                ref_ids.append(p)
                shown.append([syn.setdefault(b["synthetic"][j], len(syn)) for j in sh[q]])
                covered.append(bool(cov[k]))
                margin.append(dist[k] / rad[k] if rad[k] > 0 else np.inf)
                tags.append({"batch": b["batch"]})
        if kind == "train":
            records = read_answers(self._answers_path(r, "train"))
        else:
            # every round's test answers, in the order given (round by round): each counts wherever its images match
            records = [rec for q in range(self.round + 1) for rec in read_answers(self._answers_path(q, "test"))]
        syn_ids = list(syn)
        return EvalSet(run_dir=self.dir, report=self.report, ref_ids=ref_ids,
                       ref_labels=[self.labels[self.row[i]] for i in ref_ids],
                       ref_categories=[self.cats[self.row[i]] for i in ref_ids],
                       ref_images=[self.images[self.row[i]] for i in ref_ids], syn_ids=syn_ids,
                       syn_images=[[self.images[self.row[i]]] for i in syn_ids],
                       shown=np.array(shown, dtype=np.int64).reshape(len(ref_ids), show),
                       covered=np.array(covered, dtype=bool), margin=np.array(margin), order=list(range(len(ref_ids))),
                       fingerprint=hashlib.sha256(f"{self.dir}|{r}|{kind}".encode()).hexdigest()[:16],
                       records=records, answers_path=self._answers_path(r, kind), row_tags=tags)

    def _draw(self, rng: np.random.Generator) -> list[str]:
        return [i for c, q in self.quota.items() for i in rng.choice(self.candidates[c], q, replace=False).tolist()]

    def _new_batch(self) -> bool:
        """Add a batch to the current round's training, or to the test; False when no photo is left."""
        s, r, B = self.settings, self.round, self.settings["batch"]
        if self.mode == "test":
            done = self._batches(r, "test")
            photos = self.test_ids[len(done) * B:(len(done) + 1) * B]
            if not photos:
                return False
            _append(self.dir / "test_batches.jsonl", {"batch": len(done), "synthetic": self._draw(
                np.random.default_rng([s["seed"], 1, len(done)])), "photos": photos})
            return True
        done = self._batches(r, "train")
        here = {p for b in done for p in b["photos"]}
        before = {p for q in range(r) for b in self._batches(q, "train") for p in b["photos"]}
        fresh = [p for p in self.train_ids if p not in here and p not in before]
        left = fresh if len(fresh) >= B else [p for p in self.train_ids if p not in here]
        if not left:
            return False
        b = {"batch": len(done), "synthetic": self._draw(np.random.default_rng([s["seed"], 2, r, len(done)]))}
        photos, extra = left[:B], {}
        if s["train"]["balance"]:
            cov = self._decision(r, "train", b)[0]
            split = lambda g: ([p for p in g if cov[self.ref_pos[p]]], [p for p in g if not cov[self.ref_pos[p]]])  # noqa: E731
            ins = [p for p in left if self._inside(p)]
            outs = [p for p in left if not self._inside(p)]
            share = self._inside_share()
            photos = _deal(split(ins), round(B * share))
            photos += _deal(split(outs), B - len(photos))
            photos += _deal(split([p for p in ins if p not in photos]), B - len(photos))
            photos.sort(key=self.train_ids.index)
            extra = {"inside_share": round(share, 3)}
        _append(self.round_dir(r) / "train_batches.jsonl",
                {**b, "photos": photos, "balanced": s["train"]["balance"], **extra})
        return True

    def _inside(self, p: str) -> bool:
        """Whether photo p is of one of the categories the stand-ins are drawn from."""
        return self.cats[self.row[p]] in set(self.quota) - {"*", "all"}

    def _inside_share(self) -> float:
        """A training batch's share from the stand-ins' categories: by the person's training answers so
        far (every round; a 1-in-2 prior per part), the share at which about half come out covered."""
        if not set(self.quota) - {"*", "all"}:
            return 0.0
        n = {True: [1, 2], False: [1, 2]}             # per part: covered, answered with a side (prior 1 of 2)
        for q in range(self.round + 1):
            last = {rec["ref"]: rec for rec in read_answers(self._answers_path(q, "train"))}
            for ref, rec in last.items():
                if ref in self.row and side(rec) is not None:
                    n[self._inside(ref)][0] += side(rec) == "covered"
                    n[self._inside(ref)][1] += 1
        p_in, p_out = n[True][0] / n[True][1], n[False][0] / n[False][1]
        f = 0.5 if abs(p_in - p_out) < 1e-9 else (0.5 - p_out) / (p_in - p_out)
        return float(np.clip(f, *INSIDE_SHARE))

    # ---- what the page asks ----

    def queue(self, n: int) -> list[int]:
        if self.mode == "prompt":
            return []
        q = self.es.queue(n)
        if not q and self._new_batch():
            self.es = self._evalset(self.round, self._es_mode())
            q = self.es.queue(n)
        return q

    def _sides(self, answers: dict) -> Counter:
        return Counter(side(rec) for rec in answers.values())

    def trained(self, r: int) -> dict | None:
        p = self.round_dir(r) / "trained.json"
        return json.loads(p.read_text()) if p.exists() else None

    def state(self) -> dict:
        t, a = self.settings["train"], self.es.answers()
        n = self._sides(a)
        it = {"name": self.name, "run": self.run_dir.name, "round": self.round, "mode": self.mode,
              "directions": len(self.learned(self.round)), "made_by": self.trained(self.round - 1) if self.round else None,
              "batch_size": self.settings["batch"], "synthetic_size": self.settings["synthetic"]["size"]}
        batches = self._batches(self.round, self._es_mode()) if self.mode != "prompt" else []
        if batches:
            last = batches[-1]["photos"]
            it["batch"] = {"number": batches[-1]["batch"] + 1, "size": len(last), "answered": sum(p in a for p in last),
                           "synthetic": len(batches[-1]["synthetic"])}
        if self.mode == "train":
            it["train"] = {"covered": n["covered"], "uncovered": n["uncovered"], "min_answers": t["min_answers"],
                           "min_each": t["min_each"], "ready": self._ready(n)}
        if self.mode == "test":
            it["test"] = {"photos": len(self.test_ids), "answered": len(a)}
        return {"iteration": it}

    def _ready(self, n: Counter) -> bool:
        t = self.settings["train"]
        return n["covered"] + n["uncovered"] >= t["min_answers"] and min(n["covered"], n["uncovered"]) >= t["min_each"]

    def scores(self, every: int) -> dict:
        """Recall and precision on the test photos, as of the last multiple of `every` answers: this
        round's, and every earlier round's on the answers that count for it (same images shown)."""
        if self.mode != "test":
            return {"every": every, "at": 0, "answered": 0, "next": every, "target": score.TARGET,
                    "recall": None, "precision": None, "target_met": None, "rounds": [],
                    "note": "scores are taken on the test photos"}
        out = score.snapshot(self.es, every)
        out["round"] = self.round
        out["rounds"] = []
        for q in range(self.round):
            snap = score.snapshot(self._evalset(q, "test"), every)
            if snap["answered"]:
                out["rounds"].append({"round": q, **{k: snap[k] for k in ("at", "answered", "recall", "precision",
                                                                           "target_met")}})
        return out

    def post(self, name: str, body: dict) -> dict:
        if name == "train":
            return self.train()
        if name == "mode":
            return self.set_mode(str(body.get("mode", "")))
        raise KeyError(name)

    def set_mode(self, mode: str) -> dict:
        if mode not in ("train", "test"):
            raise EvalError(f"mode {mode!r}: train or test")
        self.mode = mode
        (self.dir / "state.json").write_text(json.dumps({"round": self.round, "mode": mode}) + "\n")
        self.es = self._evalset(self.round, self._es_mode())
        return {"ok": True}

    # ---- training ----

    def pairs(self) -> tuple[list, list, list, int]:
        """This round's training answers as pair differences: covered, uncovered, covered weights, picks used."""
        es, X, w4 = self.es, self.vectors(self.round), self.settings["train"]["weight_of_4"]
        cov, unc, w, picked = [], [], [], 0
        for ref, rec in es.answers().items():
            sd = side(rec)
            if sd is None:
                continue
            i = es.row(ref)
            syn = rec.get("match") if sd == "covered" and rec.get("match") else es.shown_ids(i)[0]
            d = X[self.row[ref]].astype(np.float64) - X[self.row[syn]]
            if sd == "covered":
                cov.append(d)
                w.append(1.0 if rating(rec) == 5 else w4)
                picked += rec.get("match") is not None
            else:
                unc.append(d)
        return cov, unc, w, picked

    def train(self) -> dict:
        if self.mode != "train":
            return {"ok": False, "message": "Training uses a round's training answers: go to the next round first."}
        t, r = self.settings["train"], self.round
        n = self._sides(self.es.answers())
        if not self._ready(n):
            more = max(t["min_answers"] - n["covered"] - n["uncovered"], 0)
            return {"ok": False, "message": (
                f"Not enough answers yet: training needs {t['min_answers']} answers rated 1-2 or 4-5, at least "
                f"{t['min_each']} on each side. This round has {n['covered']} rated 4-5 and {n['uncovered']} rated 1-2"
                + (f" ({more} more needed)." if more else "."))}
        cov, unc, w, picked = self.pairs()
        L = self.learned(r)
        removed = np.vstack([self.space.D, L]) if len(L) else self.space.D
        f = dirs.fit(np.array(cov), np.array(unc), np.array(w), self.raw.shape[1] - len(removed), t["max_directions"],
                     t["min_ratio"], t["resamples"], t["min_stability"], t["significance"], seed=self.settings["seed"] + r)
        result = {"round": r, "pairs": {"covered": len(cov), "covered_with_pick": picked, "uncovered": len(unc)},
                  "candidates": f.candidates, "fit": f.info, "settings": t}
        if not len(f.directions):
            return {"ok": False, "fit": result, "message": (
                "No direction passed: each must carry more of the covered pairs' differences than of the uncovered "
                f"pairs' by more than shuffled labels do ({1 - t['significance']:.0%} of shuffles), and be found "
                f"again when the pairs are resampled (stability {t['min_stability']}). Label more and train again.")}
        new = orthonormal(remove(f.directions, removed) if len(removed) else f.directions)
        L_next = orthonormal(np.vstack([L, new])) if len(L) else new
        X = self.vectors(r)
        X_next = self.space.apply(self.raw, L_next)
        changed, asked = 0, 0
        batches = {b["batch"]: b for b in self._batches(r, "train")}
        for ref, rec in self.es.answers().items():
            i = self.es.row(ref)
            srows = [self.row[s] for s in batches[self.es.row_tags[i]["batch"]]["synthetic"]]
            j = int(np.argmin(self.distance(X_next[[self.row[ref]]], X_next[srows])[0]))
            changed += self.ids[srows[j]] != self.es.shown_ids(i)[0]
            asked += 1
        result.update(
            at=_now(), next_round=r + 1, kept=len(new), directions_total=len(L_next),
            removed={"covered_pairs": dirs.share_along(np.array(cov), new, np.array(w)),
                     "uncovered_pairs": dirs.share_along(np.array(unc), new)},
            category=dirs.category_shares(X[self.ref_rows].astype(np.float64), [self.labels[n] for n in self.ref_rows], new),
            nearest_changed={"answers": asked, "changed": changed})
        nxt = self.round_dir(r + 1)
        if nxt.exists():
            raise EvalError(f"{nxt} already exists")
        nxt.mkdir()
        np.savez(nxt / "directions.npz", L=L_next)
        (self.round_dir(r) / "trained.json").write_text(json.dumps(result, indent=1) + "\n")
        self.round, self.mode = r + 1, "prompt"
        (self.dir / "state.json").write_text(json.dumps({"round": self.round, "mode": self.mode}) + "\n")
        self._vectors[r + 1] = X_next
        self.es = self._evalset(self.round, "train")
        self.log(f"  round {r} trained: {len(new)} direction(s) kept of {len(f.candidates)}; round {r + 1} ready")
        return {"ok": True, "trained": result}

    # ---- outside the page ----

    def status(self) -> str:
        lines = [(f"{self.dir}: round {self.round} ({self.mode}), {len(self.learned(self.round))} learned "
                  f"direction(s) removed on top of the run's {len(self.space.D)}"),
                 (f"  {len(self.ref_ids)} reference photos ({len(self.test_ids)} for testing); synthetic draws of "
                  f"{self.settings['synthetic']['size']} ({', '.join(f'{c} {q}' for c, q in self.quota.items())})")]

        def rate(r: dict | None) -> str:
            return "-" if not r or r["value"] is None else f"{r['value']:.3f}"
        every = self.settings["score_every"]
        for q in range(self.round + 1):
            tr = self._evalset(q, "train").answers()
            n = self._sides(tr)
            line = f"  round {q}: {len(self.learned(q))} direction(s); {len(tr)} training answers " \
                   f"({n['covered']} rated 4-5, {n['uncovered']} rated 1-2)"
            snap = score.snapshot(self._evalset(q, "test"), every)
            if snap["answered"]:
                line += (f"; {snap['answered']} test answers count, scores as of answer {snap['at']}: "
                         f"recall {rate(snap['recall'])}, precision {rate(snap['precision'])}")
            made = self.trained(q)
            if made:
                line += f"; trained: {made['kept']} kept, removing {made['removed']['covered_pairs']:.0%} of covered " \
                        f"and {made['removed']['uncovered_pairs']:.0%} of uncovered pair differences"
            lines.append(line)
        return "\n".join(lines)

    def export(self, r: int | None = None) -> Path:
        """The run measured again with round r's learned directions removed as well, into round_r/run/,
        with the previews the run drew.
        Its answers file starts as a copy of the run's, so answers count where the images shown are unchanged."""
        from coverage_benchmark import run as runlib
        from coverage_benchmark.formats.base import EmbeddingSet

        r = self.round if r is None else r
        if not self.round_dir(r).exists():
            raise EvalError(f"{self.dir} has no round {r}")
        out = self.round_dir(r) / "run"
        if out.exists():
            raise EvalError(f"{out} exists; remove it to export again")
        rep, L = self.report, self.learned(r)
        cfg = runlib.saved_config(rep)     # the run's settings and decision rule; ones added since keep their defaults
        cfg["run"]["outputs"]["unadapted"]["enabled"] = False
        configlib.validate(cfg)
        e = runlib.from_report(rep, cfg, self.log)
        fmt = e.r
        note = {"iteration": self.name, "round": r, "learned_directions": len(L)}

        def moved(side: str) -> EmbeddingSet:
            z = runlib.load_saved(self.run_dir, rep, side)
            X = unit(remove(z.X.astype(np.float64), L)).astype(np.float32) if len(L) else z.X
            return EmbeddingSet(X, z.ids, z.labels, {**z.provenance, "iteration": note}, z.sources, z.categories)

        syn, ref = moved("synthetic"), moved("reference")
        m = cfg["run"]["metrics"]
        null = None
        if m["random_floor"]:
            null = fmt.null_samples(len(syn), syn.X.shape[1], np.random.default_rng(m["seed"]))
            null = unit(remove(remove(null.astype(np.float64), self.space.D), L))
        pv = cfg["run"]["outputs"]["previews"]                # the previews the run drew
        previews = configlib.PREVIEWS if pv is True else tuple(pv or ())
        variant = f"{rep.get('variant') or 'unadapted'}; iteration {self.name} round {r}: {len(L)} learned direction(s) removed"
        self.log(f"exporting round {r} to {out}")
        runlib._measure_and_write(out, e, syn, ref, cfg, Path(rep["synthetic"]["dir"]), Path(rep["reference"]["dir"]),
                                  previews, self.log, extra={"variant": variant, "adaptation": rep.get("adaptation"),
                                                       "iteration": note},
                                  null=None if null is None else null.astype(np.float32))
        src = self.run_dir / "human_eval" / "answers.jsonl"
        if src.exists():
            (out / "human_eval").mkdir()
            shutil.copy(src, out / "human_eval" / "answers.jsonl")
        return out
