import numpy as np
import pytest
from conftest import write_render

from coverage_benchmark import categories, config
from coverage_benchmark.formats.synthetic.agentic_renders import room_label
from coverage_benchmark.metrics.categories import per_category
from coverage_benchmark.prepare.adapters.agentic_renders import AgenticRendersAdapter
from coverage_benchmark.prepare.stages import adapt
from coverage_benchmark.preview import RunOutputs
from coverage_benchmark.run import compare


def test_repository_table_loads_and_maps_both_sources():
    t = categories.load(config.resolve_path(config.load()["run"]["categories"]))
    assert {"agentic-renders", "places365", "scene-corpus"} <= set(t.maps)
    assert t.map("scene-corpus", ["bedroom", "dining-room", "home-office", "living-room", "game-room"]) == \
        ["bedroom", "dining_room", "office", "living_room", "n/a"]
    assert t.map("agentic-renders", ["craft_room", "Home-Office", "guest room", "balcony"]) == ["studio", "office", "bedroom", "n/a"]
    assert t.map("places365", ["library/indoor", "childs_room", "airport_terminal"]) == ["library", "bedroom", "n/a"]
    assert t.map("no-such-source", ["bedroom"]) == ["n/a"]


@pytest.mark.parametrize("doc,match", [
    ("vocabulary: {a: x}\nmaps: {s: {lab: b}}\n", "outside the vocabulary"),
    ("vocabulary: {}\n", "non-empty"),
    ("vocabulary: {a: x}\ntables: {}\n", "unknown keys"),
])
def test_table_validation(tmp_path, doc, match):
    (tmp_path / "c.yaml").write_text(doc)
    with pytest.raises(categories.CategoryError, match=match):
        categories.load(tmp_path / "c.yaml")


@pytest.mark.parametrize("rec,want", [
    ({"room_type": "bedroom", "room_id": "bedroom_0/0"}, "bedroom"),
    ({"room_type": "other", "room_id": "craft-room_0/0"}, "craft_room"),
    ({"room_type": "other", "room_id": "Balcony-3322"}, "balcony"),
    ({"room_type": "other"}, "other"),
])
def test_agentic_labels_use_the_declared_type_for_other(rec, want):
    assert room_label(rec) == want


def test_per_category_agreement_and_coverage():
    rng = np.random.default_rng(0)
    centres = {"bedroom": np.eye(8)[0] * 5, "kitchen": np.eye(8)[1] * 5}

    def block(cat, n):
        X = centres[cat] + rng.normal(size=(n, 8))
        return X / np.linalg.norm(X, axis=1, keepdims=True)
    ref = np.vstack([block("bedroom", 40), block("kitchen", 40), rng.normal(size=(20, 8))])
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    ref_cat = ["bedroom"] * 40 + ["kitchen"] * 40 + ["n/a"] * 20
    syn = np.vstack([block("bedroom", 10), block("kitchen", 3)])
    syn_cat = ["bedroom"] * 10 + ["kitchen"] * 3
    dist = lambda A, B: np.clip(1 - A @ B.T, 0, 2)
    out = per_category(ref, syn, ref_cat, syn_cat, dist, {"k": 5, "repeats": 3, "seed": 0, "chunk": 4})
    assert out["agreement"] == 1.0 and out["n_reference_na"] == 20
    bed, kit = out["per_category"]["bedroom"], out["per_category"]["kitchen"]
    assert bed["base_rate"] == 0.5 and bed["coverage"]["mean"] > 0.5 and bed["ceiling"] is not None
    assert kit["coverage"] is None and "more than k=5" in kit["note"]        # 3 synthetic kitchens


def test_run_reports_categories_and_draws_the_panels(render_tree, tmp_path):
    src = tmp_path / "ref_renders"
    for i in range(36):
        write_render(src / f"house_{i}", "room_0", room_type=("bedroom", "kitchen", "office")[i % 3], seed=3000 + i)
    adapt(AgenticRendersAdapter(src), tmp_path / "ref")
    cfg = config.load(sets=["run.metrics.k=3", "run.metrics.repeats=2", "preview.projection.method=pca",
                            "run.outputs.previews=[categories]", "run.adapt.pool=null"])
    rep = compare(render_tree, tmp_path / "ref", tmp_path / "out", cfg, log=lambda *_: None)
    c = rep["categories"]
    assert set(c["per_category"]) == {"bedroom", "kitchen", "office"}
    assert c["per_category"]["office"]["n_synthetic"] == 0 and c["per_category"]["bedroom"]["n_synthetic"] == 8
    assert c["per_category"]["bedroom"]["floor"] is not None and c["per_category"]["office"]["floor"] is None
    assert set(rep["matched"]["by_category"]) == {"bedroom", "kitchen", "office"}
    assert rep["outputs"]["previews"] == ["categories.png"] and (tmp_path / "out" / "categories.png").exists()
    loaded = RunOutputs.load(tmp_path / "out")
    assert set(loaded.syn.categories) == {"bedroom", "kitchen"}
    off = config.load(sets=["run.metrics.k=3", "run.metrics.repeats=2", "run.categories=null", "run.outputs.previews=false",
                            "run.adapt.pool=null"])
    assert "categories" not in compare(render_tree, tmp_path / "ref", tmp_path / "out2", off, log=lambda *_: None)


def test_coverage_sheet_gives_each_focus_category_a_section(render_tree, tmp_path):
    from PIL import Image

    from coverage_benchmark.preview.coverage_sheet import coverage_sheet
    src = tmp_path / "ref_renders"
    for i in range(36):
        write_render(src / f"house_{i}", "room_0", room_type=("bedroom", "kitchen", "office")[i % 3], seed=3000 + i)
    adapt(AgenticRendersAdapter(src), tmp_path / "ref")
    cfg = config.load(sets=["run.metrics.k=3", "run.metrics.repeats=2", "run.outputs.previews=false", "run.adapt.pool=null"])
    compare(render_tree, tmp_path / "ref", tmp_path / "out", cfg, log=lambda *_: None)
    out = RunOutputs.load(tmp_path / "out")
    plain = config.load(sets=["preview.projection.method=pca"])["preview"]
    focus = config.load(sets=["preview.projection.method=pca", "preview.sheet.coverage.focus=[office, attic]"])["preview"]
    a, b = coverage_sheet(out, plain, tmp_path / "a.jpg"), coverage_sheet(out, focus, tmp_path / "b.jpg")
    assert Image.open(b).size[1] > Image.open(a).size[1], "office has reference images but no synthetic ones; attic none"
