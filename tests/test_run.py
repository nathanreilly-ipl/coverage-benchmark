import csv
import json

import pytest
from conftest import write_render

from coverage_benchmark import cli, config
from coverage_benchmark.prepare.adapters.agentic_renders import AgenticRendersAdapter
from coverage_benchmark.prepare.stages import adapt
from coverage_benchmark.preview import RunOutputs, make_all
from coverage_benchmark.run import compare, summary

PREVIEWS = ("projection.png", "decision.png", "coverage_sheet.jpg", "categories.png")


def _reference(tmp_path, n=40):
    src = tmp_path / "ref_renders"
    for i in range(n):
        write_render(src / f"house_{i // 4}", f"room_{i % 4}", room_type=("bedroom", "kitchen", "office")[i % 3], seed=5000 + i)
    adapt(AgenticRendersAdapter(src), tmp_path / "ref")
    return tmp_path / "ref"


def _cfg(tmp_path, *sets, ropt=None):
    cfg = config.load(sets=["run.metrics.k=3", "run.metrics.repeats=3", f"embed.cache.dir={tmp_path / 'cache'}",
                            "preview.projection.method=pca", "run.adapt.pool=null", *sets])
    cfg["run"]["formats"]["ropt"].update(ropt or {})
    return cfg


def test_compare_end_to_end(render_tree, tmp_path, fake_embedder):
    ref = _reference(tmp_path)
    out = tmp_path / "out"
    report = compare(render_tree, ref, out, _cfg(tmp_path), log=lambda *_: None)
    assert report["synthetic"]["format"] == "agentic-renders" and report["reference"]["format"] == "image-manifest-dinov2"
    assert report["synthetic"]["n"] == 16 and report["reference"]["n"] == 40
    m = report["matched"]
    assert m["ref_sample"] == 16 and m["repeats"] == 3 and m["ceiling"] is not None
    assert set(m["by_label"]) == {"bedroom", "kitchen", "office"}
    assert 0 <= m["metrics"]["coverage"]["mean"] <= 1
    for f in ("report.json", "config.yaml", "reference_coverage.csv", "closest_pairs.csv", "embeddings/synthetic.npz",
              "embeddings/reference.npz", *PREVIEWS):
        assert (out / f).exists(), f
    assert report["outputs"]["previews"] == list(PREVIEWS)
    rows = list(csv.DictReader(open(out / "reference_coverage.csv")))
    assert len(rows) == 40 and set(rows[0]) == {"id", "label", "category", "radius", "nearest_synthetic", "distance", "margin", "covered",
                                           "floor_distance", "floor_covered", "closer", "chance"}
    assert all((float(r["margin"]) < 1) == (r["covered"] == "1") for r in rows)
    pairs = list(csv.DictReader(open(out / "closest_pairs.csv")))
    assert len(pairs) == 16                                # every synthetic item used once at most
    assert len({p["reference_id"] for p in pairs}) == 16
    saved = json.loads((out / "report.json").read_text())
    assert saved["k"] == 3 and saved["config"]["run"]["metrics"]["k"] == 3
    assert "coverage" in summary(report)

    calls = fake_embedder.calls
    compare(render_tree, ref, tmp_path / "out2", _cfg(tmp_path, "run.outputs.previews=false"), log=lambda *_: None)
    assert fake_embedder.calls == calls                    # every image came from the cache
    assert not (tmp_path / "out2" / "decision.png").exists()


def test_previews_redraw_from_run_outputs(render_tree, tmp_path):
    ref = _reference(tmp_path)
    out = tmp_path / "out"
    compare(render_tree, ref, out, _cfg(tmp_path, "run.outputs.previews=false"), log=lambda *_: None)
    loaded = RunOutputs.load(out)
    assert len(loaded.margin) == 40 and ((loaded.margin < 1) == loaded.covered).all()
    for sets in (["preview.colour.by=covered", "preview.decision.scale=log", "preview.projection.style=margin"],
                 ["preview.colour.margin_range=[0.5, 2]", "preview.projection.style=density"],
                 ["preview.projection.max_reference_points=20", "preview.sheet.mode=pairs", "preview.sheet.n_pairs=3"],
                 ["preview.projection.pca.fit_on=reference", "preview.projection.pca.components=[1, 3]",
                  "preview.sheet.coverage.areas=2", "preview.sheet.coverage.examples=3"],
                 ["preview.sheet.coverage.covered_areas=3", "preview.sheet.coverage.covered_examples=3"]):
        cfg = config.load(sets=["preview.projection.method=pca", *sets])["preview"]
        sheet = "comparison_sheet.jpg" if "preview.sheet.mode=pairs" in sets else "coverage_sheet.jpg"
        want = [sheet if n == "coverage_sheet.jpg" else n for n in PREVIEWS]
        assert [p.name for p in make_all(out, cfg, log=lambda *_: None)] == want


def test_blob_previews_without_categories(render_tree, tmp_path):
    from PIL import Image
    ref = _reference(tmp_path)
    out = tmp_path / "out"
    compare(render_tree, ref, out, _cfg(tmp_path, "run.categories=null"), log=lambda *_: None)
    names = {p.name for p in out.iterdir()}
    assert {"projection.png", "coverage_sheet.jpg"} <= names and "categories.png" not in names
    assert Image.open(out / "coverage_sheet.jpg").size[0] > 1000


def test_blob_wash_follows_density():
    import numpy as np

    from coverage_benchmark.preview import blobs
    rng = np.random.default_rng(0)
    yr = np.vstack([rng.normal(0, 0.3, (200, 2)), rng.normal(5, 0.3, (200, 2))])
    cats = ["a"] * 200 + ["b"] * 200
    sty = blobs.styles(["b", "a", "n/a"], ["a", "b"])
    assert list(sty) == ["a", "b"] and sty["a"] == blobs.SLOTS[0], "vocabulary order, n/a left out"
    img, lines = blobs.wash(yr, cats, sty, ((-2, 7), (-2, 7)), (90, 90), 0.6)
    assert {c for c, _ in lines} == {blobs.SLOTS[0][0], blobs.SLOTS[1][0]}, "a half-peak line per category"
    at = lambda x, y: img[int((y + 2) / 9 * 89), int((x + 2) / 9 * 89)]  # noqa: E731
    assert at(0, 0)[3] > 0.5 and at(5, 5)[3] > 0.5 and at(2.5, 2.5)[3] < 0.05, "opaque where the rows are dense"
    assert at(0, 0)[3] <= 0.6 + 1e-9
    assert np.allclose(at(0, 0)[:3], blobs._rgb(blobs.SLOTS[0][0]), atol=0.05)


def test_coverage_sheet_groups_the_uncovered_and_pairs_the_covered():
    import numpy as np

    from coverage_benchmark.preview.coverage_sheet import covered_pairs, uncovered_areas
    rng = np.random.default_rng(0)
    centres = np.eye(4)[:3] * 5
    X = np.vstack([c + rng.normal(scale=0.1, size=(n, 4)) for c, n in zip(centres, (12, 6, 3))])
    covered = np.zeros(len(X), dtype=bool)
    covered[[0, 1, 12]] = True
    areas = uncovered_areas(X, covered, 3, 2, seed=0)
    assert [len(a["rows"]) for a in areas] == [10, 5, 3], "one area per cluster, largest first, covered rows left out"
    assert all(len(a["examples"]) == 2 and set(a["examples"]) <= set(a["rows"]) for a in areas)
    assert uncovered_areas(X, np.ones(len(X), dtype=bool), 3, 2, seed=0) == []
    nearest = np.array([5, 5, 7] + [0] * (len(X) - 3))
    nearest[12] = 7
    margin = np.full(len(X), 2.0)
    margin[[0, 1, 12]] = [0.5, 0.2, 0.9]
    assert covered_pairs(covered, nearest, margin, 8) == [(1, 5), (12, 7)], "lowest margin first, each synthetic row once"
    from coverage_benchmark.preview.coverage_sheet import covered_areas
    nearest[13] = 7
    covered[[13, 2]] = True
    cov = covered_areas(X, covered, nearest, 2, 1, seed=0)
    assert [sorted(a["rows"].tolist()) for a in cov] == [[0, 1, 2], [12, 13]], "covered rows only, largest first"
    assert cov[0]["renders"] == [(5, 2), (7, 1)] and cov[0]["synthetic"] == [5], "the most used nearest synthetic row first"
    assert cov[1]["renders"] == [(7, 2)]


def test_umap_projection(render_tree, tmp_path):
    ref = _reference(tmp_path)
    out = tmp_path / "out"
    compare(render_tree, ref, out, _cfg(tmp_path, "run.outputs.previews=false"), log=lambda *_: None)
    cfg = config.load(sets=["preview.projection.method=umap", "preview.projection.umap.n_neighbors=5"])["preview"]
    assert cfg["projection"]["method"] == "umap"
    assert (out / "projection.png") in make_all(out, cfg, log=lambda *_: None)


def test_reference_where_option_narrows_without_touching_the_manifest(render_tree, tmp_path):
    ref = _reference(tmp_path)
    report = compare(render_tree, ref, tmp_path / "out", _cfg(tmp_path, "run.outputs.previews=false",
                                                              ropt={"where": "label in bedroom,kitchen"}),
                     log=lambda *_: None)
    assert report["reference"]["n"] == 27
    assert len(list(csv.DictReader(open(ref / "manifest.csv")))) == 40


def test_cli_prepare_filter_run_preview(render_tree, tmp_path, capsys):
    src = tmp_path / "ref_renders"
    for i in range(30):
        write_render(src / f"house_{i}", "room_0", room_type=("bedroom", "kitchen")[i % 2], seed=7000 + i)
    prep = tmp_path / "prep"
    assert cli.main(["prepare", "agentic-renders", "--src", str(src), "--out", str(prep)]) == 0
    assert json.loads((prep / "dataset.json").read_text())["stages"][0]["options"] == {"view": "corner_eye", "protocol": None}
    assert cli.main(["filter", str(prep), "--where", "label == bedroom", "--sheets", "--set", "prepare.sheets.n=4"]) == 0
    assert (prep / "sheets" / "kept.jpg").exists()
    out = tmp_path / "o"
    assert cli.main(["run", str(render_tree), str(prep), "-o", str(out),
                     "-k", "3", "--repeats", "2", "--no-cache", "--set", "preview.projection.method=pca",
                     "--set", "run.adapt.pool=null"]) == 0
    printed = capsys.readouterr().out
    assert "agentic-renders (16) -> image-manifest-dinov2 (15)" in printed and "decision.png" in printed
    assert cli.main(["run", str(render_tree), str(prep), "-o", str(tmp_path / "clip"), "--rformat", "image-manifest-clip",
                     "-k", "3", "--repeats", "2", "--no-cache", "--no-preview", "--set", "run.adapt.pool=null"]) == 0
    assert "agentic-renders (16) -> image-manifest-clip (15)" in capsys.readouterr().out
    assert cli.main(["preview", str(out), "--set", "preview.projection.method=pca", "--set", "preview.colour.by=covered"]) == 0
    assert cli.main(["config", "preview", "--set", "preview.projection.method=pca"]) == 0
    assert "method: pca" in capsys.readouterr().out


def test_cli_formats_and_errors(capsys, tmp_path):
    assert cli.main(["formats"]) == 0
    out = capsys.readouterr().out
    assert "agentic-renders -> image-manifest-dinov2" in out and "places365" in out
    assert cli.main(["run", str(tmp_path), str(tmp_path), "-o", str(tmp_path / "o")]) == 2
    assert "no synthetic format accepts" in capsys.readouterr().err
    assert cli.main(["config", "--set", "preview.projection.method=tsne"]) == 2
    assert "must be one of" in capsys.readouterr().err


def test_random_floor_is_scored_like_the_synthetic_set(render_tree, tmp_path):
    ref = _reference(tmp_path)
    rep = compare(render_tree, ref, tmp_path / "out", _cfg(tmp_path, "run.outputs.previews=[decision]"), log=lambda *_: None)
    f = rep["floor"]
    assert f["kind"] == "random_directions" and f["n"] == rep["synthetic"]["n"]
    assert set(f["matched"]) == {"coverage", "density", "precision", "recall"}
    rows = list(csv.DictReader(open(tmp_path / "out" / "reference_coverage.csv")))
    assert all(r["floor_distance"] != "" for r in rows)
    assert sum(r["floor_covered"] == "1" for r in rows) == round(f["full_reference"]["coverage"] * len(rows))
    loaded = RunOutputs.load(tmp_path / "out")
    assert loaded.floor_distance is not None and len(loaded.floor_distance) == 40
    assert (tmp_path / "out" / "decision.png").exists()
    assert "random floor" in summary(rep)

    off = compare(render_tree, ref, tmp_path / "off", _cfg(tmp_path, "run.metrics.random_floor=false",
                                                         "run.outputs.previews=[decision]"), log=lambda *_: None)
    assert "floor" not in off and off["matched"] == rep["matched"]               # the floor never changes the metrics
    assert RunOutputs.load(tmp_path / "off").floor_distance is None


def test_null_and_mean_samples(tmp_path):
    import numpy as np
    from coverage_benchmark.formats.reference.image_manifest import ImageManifestDinov2
    ref = _reference(tmp_path, n=10)
    r = ImageManifestDinov2(ref)
    X = r.null_samples(200, 48, np.random.default_rng(0))
    assert X.shape == (200, 48) and np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-5)
    assert abs(float((X @ X.T)[~np.eye(200, dtype=bool)].mean())) < 0.02
    R = np.random.default_rng(1).normal(size=(30, 48)) + 3.0
    M = r.mean_samples(R, 20, np.random.default_rng(0))
    m = R.mean(0) / np.linalg.norm(R.mean(0))
    assert M.shape == (20, 48) and np.allclose(np.linalg.norm(M, axis=1), 1, atol=1e-5) and (M @ m > 0.999).all()
