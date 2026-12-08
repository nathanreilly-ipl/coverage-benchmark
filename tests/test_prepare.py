import json

import numpy as np
import pytest
from conftest import write_png

from coverage_benchmark.prepare import filter as filt
from coverage_benchmark.prepare import layout
from coverage_benchmark.prepare.adapters.agentic_renders import AgenticRendersAdapter
from coverage_benchmark.prepare.adapters.places365 import Places365
from coverage_benchmark.prepare.base import Annotator
from coverage_benchmark.prepare.stages import AnnotateError, adapt, annotate


def _manifest(tmp_path, rows, columns=("src.io", "src.score")):
    m = layout.create(tmp_path / "prep", tmp_path, rows, list(columns))
    layout.write(m)
    return layout.read(tmp_path / "prep")


ROWS = [
    {"id": "a", "path": "a.png", "label": "bedroom", "src.io": "indoor", "src.score": "0.1"},
    {"id": "b", "path": "b.png", "label": "kitchen", "src.io": "indoor", "src.score": "0.9"},
    {"id": "c", "path": "c.png", "label": "beach", "src.io": "outdoor", "src.score": "0.2"},
    {"id": "d", "path": "d.png", "label": "bedroom", "src.io": "indoor", "src.score": ""},
]


def test_layout_round_trip_and_validation(tmp_path):
    m = _manifest(tmp_path, ROWS)
    assert m.columns == ["id", "path", "label", "kept", "reason", "src.io", "src.score"]
    assert [r["kept"] for r in m.rows] == ["1"] * 4
    assert layout.validate(tmp_path / "prep").ok
    assert not layout.validate(tmp_path).ok
    assert m.image_path(m.rows[0]) == tmp_path.resolve() / "a.png"


def test_layout_rejects_bad_rows_and_overwrites(tmp_path):
    with pytest.raises(layout.LayoutError, match="duplicate id"):
        layout.create(tmp_path / "x", tmp_path, [ROWS[0], ROWS[0]], ["src.io", "src.score"])
    with pytest.raises(layout.LayoutError, match="undeclared columns"):
        layout.create(tmp_path / "x", tmp_path, [{**ROWS[0], "other.col": "1"}], ["src.io", "src.score"])
    _manifest(tmp_path, ROWS)
    with pytest.raises(layout.LayoutError, match="--force"):
        layout.create(tmp_path / "prep", tmp_path, ROWS, ["src.io", "src.score"])


@pytest.mark.parametrize("text,col,op,val", [
    ("src.io == indoor", "src.io", "==", "indoor"),
    ("person.max_score<0.5", "person.max_score", "<", "0.5"),
    ("label in bedroom, kitchen", "label", "in", "bedroom, kitchen"),
    ("label != 'living room'", "label", "!=", "living room"),
])
def test_parse(text, col, op, val):
    p = filt.parse(text)
    assert (p.column, p.op, p.value) == (col, op, val)


@pytest.mark.parametrize("text", ["src.io", "src.io ~ x", "score < high", "x =="])
def test_parse_errors(text):
    with pytest.raises(filt.FilterError):
        filt.parse(text)


def test_filter_recomputes_and_lists_every_failure(tmp_path):
    m = _manifest(tmp_path, ROWS)
    counts = filt.apply(m, ["src.io == indoor", "src.score < 0.5"])
    kept = {r["id"]: (r["kept"], r["reason"]) for r in m.rows}
    assert kept == {"a": ("1", ""), "b": ("0", "fails src.score < 0.5"), "c": ("0", "fails src.io == indoor"),
                    "d": ("0", "missing src.score")}
    assert counts["kept"] == 1 and counts["rejected_by"]["fails src.io == indoor"] == 1
    filt.apply(m, ["src.score < 0.95"])                 # a rerun replaces the earlier decision
    assert {r["id"] for r in m.kept()} == {"a", "b", "c"}
    assert [s["stage"] for s in m.meta["stages"]] == ["filter", "filter"]


def test_filter_string_numeric_and_in(tmp_path):
    m = _manifest(tmp_path, ROWS)
    filt.apply(m, ["label in bedroom,beach", "src.score != 0.10"])
    assert {r["id"] for r in m.kept()} == {"c"}          # 0.1 == 0.10 numerically; d is missing a score


def test_filter_fails_loudly_on_an_unknown_column(tmp_path):
    m = _manifest(tmp_path, ROWS)
    with pytest.raises(filt.FilterError, match="no column.*person.max_score"):
        filt.apply(m, ["person.max_score < 0.5"])


class _Brightness(Annotator):
    name = "bright"
    columns = ("mean",)

    def __init__(self, version="1"):
        self.version = version
        self.seen = []

    def identity(self):
        return {"model_id": "test", "revision": self.version}

    def annotate(self, paths):
        self.seen += list(paths)
        return [{"mean": 0.5} for _ in paths]


def _image_manifest(tmp_path):
    for r in ROWS:
        write_png(tmp_path / r["path"], 0)
    return _manifest(tmp_path, ROWS)


def test_annotate_kept_rows_only_then_incrementally(tmp_path):
    m = _image_manifest(tmp_path)
    filt.apply(m, ["src.io == indoor"])
    a = _Brightness()
    annotate(m, a, log=lambda *_: None)
    assert sorted(p.name for p in a.seen) == ["a.png", "b.png", "d.png"]
    assert {r["id"]: r["bright.mean"] for r in m.rows} == {"a": "0.5", "b": "0.5", "c": "", "d": "0.5"}
    b = _Brightness()
    annotate(layout.read(m.root), b, all_rows=True, log=lambda *_: None)
    assert [p.name for p in b.seen] == ["c.png"]           # only the row still lacking a value


def test_annotate_refuses_another_revision_without_force(tmp_path):
    m = _image_manifest(tmp_path)
    annotate(m, _Brightness("1"), log=lambda *_: None)
    with pytest.raises(AnnotateError, match="--force"):
        annotate(m, _Brightness("2"), log=lambda *_: None)
    again = _Brightness("2")
    annotate(m, again, force=True, log=lambda *_: None)
    assert len(again.seen) == 4
    assert json.loads((m.root / "dataset.json").read_text())["stages"][-1]["identity"]["revision"] == "2"


def _places_raw(tmp_path):
    raw = tmp_path / "raw"
    cats = ["/b/bedroom", "/b/beach", "/c/church/indoor"]
    (raw / "val_large").mkdir(parents=True)
    (raw / "categories_places365.txt").write_text("".join(f"{c} {i}\n" for i, c in enumerate(cats)))
    (raw / "IO_places365.txt").write_text("/b/bedroom 1\n/b/beach 2\n/c/church/indoor 1\n")
    lines = []
    for i in range(12):
        name = f"Places365_val_{i + 1:08d}.jpg"
        write_png(raw / "val_large" / name, i)
        lines.append(f"{name} {i % 3}\n")
    (raw / "places365_val.txt").write_text("".join(lines))
    return raw


def test_places365_adapter(tmp_path):
    raw = _places_raw(tmp_path)
    m = adapt(Places365(raw), tmp_path / "prep")
    assert len(m.rows) == 12
    r = next(r for r in m.rows if r["places365.category"] == "/c/church/indoor")
    assert r["label"] == "church/indoor" and r["places365.io"] == "indoor"
    assert r["path"].startswith("val_large/Places365_val_") and r["id"].startswith("Places365_val_")
    sub = adapt(Places365(raw, per_category=2, seed=1), tmp_path / "sub")
    assert len(sub.rows) == 6
    assert sub.meta["stages"][0]["options"]["per_category"] == 2
    filt.apply(sub, ["places365.io == indoor"])
    assert {r["label"] for r in sub.kept()} == {"bedroom", "church/indoor"}


def test_places365_training_split_and_categories(tmp_path):
    raw = _places_raw(tmp_path)
    lines = []
    for i in range(6):                                       # training names repeat across categories
        cat = ["/b/bedroom", "/c/church/indoor"][i % 2]
        name = f"{cat}/{i // 2 + 1:08d}.jpg"
        write_png(raw / "data_large" / name.lstrip("/"), i)
        lines.append(f"{name} {0 if cat == '/b/bedroom' else 2}\n")
    lines.append("/b/beach/00000001.jpg 1\n")              # listed, not on disk: left out by --categories
    (raw / "places365_train_standard.txt").write_text("".join(lines))
    m = adapt(Places365(raw, split="train", categories="bedroom, church/indoor"), tmp_path / "train")
    assert len(m.rows) == 6
    assert len({r["id"] for r in m.rows}) == 6
    r = next(r for r in m.rows if r["label"] == "church/indoor")
    assert r["id"].startswith("Places365_train_c_church_indoor_") and r["path"].startswith("data_large/c/church/indoor/")
    assert m.meta["stages"][0]["options"]["categories"] == "bedroom, church/indoor"
    val = adapt(Places365(raw, categories="beach"), tmp_path / "val")
    assert {r["label"] for r in val.rows} == {"beach"} and len(val.rows) == 4
    with pytest.raises(FileNotFoundError, match="beach"):
        adapt(Places365(raw, split="train"), tmp_path / "all")
    with pytest.raises(ValueError, match="unknown Places365 categories"):
        adapt(Places365(raw, categories="ballroom"), tmp_path / "bad")


def test_agentic_renders_adapter(render_tree, tmp_path):
    m = adapt(AgenticRendersAdapter(render_tree), tmp_path / "prep")
    assert len(m.rows) == 16
    r = m.rows[0]
    assert m.image_path(r).exists()
    assert r["agentic-renders.protocol"] == "aaaa1111" and r["agentic-renders.row_id"] == "scene_0:room_0"


def test_room_view_scores_labelled_images_out_of_fold(tmp_path):
    from conftest import write_render

    from coverage_benchmark import config
    from coverage_benchmark.prepare.annotators.room_view import RoomViewAnnotator
    from coverage_benchmark.prepare.registry import ANNOTATORS
    src = tmp_path / "renders"
    for i in range(54):
        write_render(src / f"house_{i}", "room_0", seed=300 + i)
    m = adapt(AgenticRendersAdapter(src), tmp_path / "prep")
    rows = sorted(m.rows, key=lambda r: r["id"])[:48]                     # 48 labelled, 6 not
    labels = tmp_path / "labels.csv"
    labels.write_text("id,path,view,animal\n" + "".join(f"{r['id']},{r['path']},{'RCOV'[i % 4]},{i % 2}\n"
                                                         for i, r in enumerate(rows)))
    embed = config.load(sets=[f"embed.cache.dir={tmp_path / 'cache'}"])["embed"]
    said = []
    a = RoomViewAnnotator(labels=str(labels), labels_root=str(src), folds=3, embed=embed, log=said.append)
    counts = annotate(m, a, log=lambda *_: None)
    assert counts["annotated"] == 54 and "room_view" in ANNOTATORS
    assert any("48 labelled images out-of-fold" in s for s in said)
    for r in layout.read(m.root).rows:
        v = {c: float(r[f"room_view.{c}"]) for c in a.columns}
        assert all(0 <= x <= 1 for x in v.values())
        assert abs(v["score"] + v["close_up"] + v["outdoor"] + v["vehicle"] - 1) < 1e-4
        assert abs(v["score"] - (v["score_dinov2"] + v["score_clip"] + v["score_siglip"]) / 3) < 1e-4
    with pytest.raises(ValueError, match="labels_root"):
        RoomViewAnnotator(labels=str(labels), embed=embed)


def test_holdout_parts_are_fixed_and_split_a_directory(tmp_path):
    from coverage_benchmark.prepare.annotators.holdout import HoldoutAnnotator
    h = HoldoutAnnotator(parts=10)
    root = tmp_path / "prep"
    root.mkdir()
    (root / "dataset.json").write_text(json.dumps({"source_root": str(tmp_path / "src")}))
    h.bind(root)
    paths = [tmp_path / "src" / f"cat_{i % 3}" / f"{i:05d}.jpg" for i in range(3000)]
    parts = [v["part"] for v in h.annotate(paths)]
    assert parts == [v["part"] for v in h.annotate(paths)], "the same images get the same parts"
    assert parts[:50] == [v["part"] for v in h.annotate(list(reversed(paths)))][::-1][:50], "order does not matter"
    other = tmp_path / "moved"
    (root / "dataset.json").write_text(json.dumps({"source_root": str(other)}))
    h.bind(root)
    assert parts == [v["part"] for v in h.annotate([other / p.relative_to(tmp_path / "src") for p in paths])], \
        "parts follow the path within the download, not where it lives"
    counts = np.bincount(parts, minlength=10)
    assert set(parts) == set(range(10)) and counts.min() > 240, counts
    assert HoldoutAnnotator(parts=10, salt="other").annotate(paths[:200]) != h.annotate(paths[:200])
